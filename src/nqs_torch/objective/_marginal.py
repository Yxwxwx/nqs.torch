"""Leverage-score integration of physical rows drawn in Born tuples."""

from functools import partial

import torch

from nqs_torch._dispatch import (
    use_column_gram,
    use_gram_products,
    use_nvidia_triton,
    use_triton_gram_mix,
)
from nqs_torch._module_guards import has_plain_tree
from nqs_torch._precision.failure import NumericalValueError, before_collective, optional_collective
from nqs_torch._wavefunction import scale_amplitude
from nqs_torch._wavefunction_factors import (
    _factor_gram_kernel,
    _parameter_layout,
    _write_factor_adjoint,
)
from nqs_torch.gradient._amplitude import ColumnGram, ReplicatedGram
from nqs_torch.memory import _inference_workspace
from nqs_torch.wavefunction import amplitude_derivative_factors, packed_spatial_order, state_columns


def _check_row_span(f, volumes, parallel):
    """Reject a common d-dimensional subspace containing d rows of every tuple."""
    k = f.shape[-1]
    if k == 1:
        return
    # Such a subspace is spanned by a subset of any observed basis.
    # Use the largest scaled volume to limit coordinate solve error.
    scores = f.real.new_full((parallel.size,), -torch.inf)
    basis = f.new_zeros((k, k))
    if len(f):
        scores[parallel.rank], best = volumes.max(0)
        basis = f.reshape(-1, k, k).index_select(0, best.view(1))[0]
    owner = parallel.max_(scores).argmax()
    parallel.sum_(basis.mul_(owner == parallel.rank))

    def edges():
        if not len(f):
            return basis.real.new_zeros((k, k))

        def support(a):
            v = a.abs().reshape(-1, k)
            return v > (64 * k * torch.finfo(v.dtype).eps) * v.amax(1, keepdim=True)

        rows = support(torch.linalg.solve_ex(basis.T, f.T).result.T)
        if rows.view(-1, k, k).all((1, 2)).any():
            return basis.real.new_ones((k, k))
        # A saturated span is invariant under every tuple's coordinate projectors.
        # Each projector is an outer product of a dual vector and its primal row.
        frames = f.view(-1, k, k).mT
        dual = support(torch.linalg.solve_ex(frames, basis.T.expand_as(frames)).result)
        return dual.T.to(f.real.dtype) @ rows.to(f.real.dtype)

    graph = parallel.sum_(before_collective(edges)) > 0
    for _ in range((k - 1).bit_length()):
        step = graph.to(f.real.dtype)
        graph = step @ step > 0
    if not graph.all():
        raise NumericalValueError(
            "marginal NES cannot resolve relative scales of a saturated row span"
        )


def _newton_fit(f, mass, parallel, stats):
    """Solve the Tyler moment equation in a moving whitened basis."""
    k = f.shape[1]
    eye = torch.eye(k, device=f.device, dtype=f.dtype)
    basis = eye

    # For unit rows z the score is T-I, T=sum w A, A=z* z.
    # The Hessian along Hermitian directions X is
    # (T X + X T)/2 - sum w A tr(A X). A ridge fixes the scale nullspace.
    def moment():
        y = f @ basis
        p = y.abs().square().sum(1)
        a = (y.conj()[:, :, None] * y[:, None, :]).flatten(1) / p[:, None]
        return mass / p, a.T @ (mass[:, None] * a.conj())

    for i in range(64):
        weight, local = before_collective(moment)
        c = parallel.sum_(local)
        t = (c @ eye.flatten()).reshape(k, k)
        t = (t + t.mH) * 0.5
        score = t - eye
        error = float(score.norm())
        if error <= 1e-11 and stats is None:
            return weight, i + 1, error
        if not error < float("inf"):
            raise NumericalValueError("singular marginal NES overlap")
        h = (torch.kron(t, eye) + torch.kron(eye, t.T.contiguous())) * 0.5 - c
        if error <= 1e-11:
            from ._tyler import newton_statistics

            stats.update(before_collective(newton_statistics, h, k))
            return weight, i + 1, error
        h.diagonal().add_(1e-10)
        x = torch.linalg.solve_ex(h, score.flatten()).result.reshape(k, k)
        x = (x + x.mH) * 0.5
        # Bounded quadratic approximation of exp(-X/2), always positive.
        x = x * (-0.5 / x.norm().clamp_min(1))
        basis = basis @ (eye + x + 0.5 * (x @ x))
        basis = basis * (k**0.5 / basis.norm())
    raise NumericalValueError("marginal NES overlap did not converge")


def _fixed_point(f, mass, parallel, stats):
    k = f.shape[1]
    gram = torch.eye(k, device=f.device, dtype=f.dtype)
    for i in range(1024):
        inv = torch.linalg.inv_ex(gram).inverse

        def moment():
            leverage = ((f @ inv) * f.conj()).sum(-1).real
            weight = mass / leverage
            return weight, f.mH @ (weight[:, None] * f)

        weight, local = before_collective(moment)
        moment_matrix = parallel.sum_(local)
        updated = (moment_matrix + moment_matrix.mH) * (0.5 * k / moment_matrix.trace().real)
        if i % 8 == 7:
            error = float(((updated - gram) @ inv).norm())
            if error <= 1e-11:
                if stats is not None:
                    from ._tyler import iterative_statistics

                    stats.update(iterative_statistics(f, mass, gram, parallel))
                return weight, i + 1, error
            if not error < float("inf"):
                raise NumericalValueError("singular marginal NES overlap")
        gram = updated
    else:
        raise NumericalValueError("marginal NES overlap did not converge")


@torch.no_grad()
def marginal_rows(phi, action, scales, offsets, weights, parallel, *, diagnostic_rows=None):
    """Return scaled physical rows and their frozen log scales.

    For S = F* F the inclusion probability of x in a volume sample is
    F[x] S^-1 F[x]*. Estimate S up to a common factor by Tyler iteration.
    The sample contains K rows per tuple, so each row inherits its tuple
    weight. Row-normalization cancels in both sides of the moment equation.
    """
    k = phi.shape[-1]

    def normalize():
        # Only a common row gauge and global column gauges cancel. Undo
        # tuple-dependent column gauges before estimating the marginal.
        shift = 0.0 if offsets is None else offsets[:, None, :]
        peak = (phi.abs().log() + shift).amax(-1, keepdim=True)
        if not peak.isfinite().all():
            raise NumericalValueError("zero or nonfinite Born marginal row")
        log_scale = scales - shift + peak
        f = scale_amplitude(phi, shift - peak)
        h = scale_amplitude(action, shift - peak)
        volumes = torch.linalg.slogdet(f).logabsdet
        if not (f.isfinite().all() & h.isfinite().all() & volumes.isfinite().all()):
            raise NumericalValueError("invalid positive-mass Born tuple or Hamiltonian action")
        return f.reshape(-1, k), h.reshape(-1, k), log_scale.reshape(-1, k), volumes

    f, h, gauge, volumes = before_collective(normalize)
    _check_row_span(f, volumes, parallel)
    mass = weights.repeat_interleave(k)
    stats = None
    if diagnostic_rows is not None:
        from ._tyler import row_statistics

        stats = row_statistics(diagnostic_rows, mass, parallel)
    # Keep the fourth-order collective below 1 MiB and use the quadratic
    # fixed-point implementation for larger state families.
    if k**4 <= (1 << 16):
        weight, iterations, error = _newton_fit(f, mass, parallel, stats)
    else:
        weight, iterations, error = _fixed_point(f, mass, parallel, stats)

    def scale():
        root = weight.sqrt()[:, None]
        if not (root.isfinite() & (root > 0)).all():
            raise NumericalValueError("invalid marginal NES integration weights")
        return f * root, h * root, gauge - root.log()

    return (
        *before_collective(scale),
        dict(marginal_iterations=iterations, marginal_residual=error, **(stats or {})),
    )


def coalesce_subspace_rows(x, scales, phi, action, parallel, family):
    """Balance distinct physical rows across ranks when the pooled fields are small."""
    fields = (x, scales, phi, action)
    if parallel.size > 1:
        counts = parallel.row_counts(len(x), x.device)
        row_bytes = sum(t.element_size() * t.shape[1] for t in fields)
        # Bound the padded gather. Large batches keep the local compression path.
        if parallel.size * max(counts) * row_bytes <= 8 << 20:
            pooled = (parallel.gather_rows(t, counts, prepare=before_collective) for t in fields)
            reduced = before_collective(_project_rows, family, *pooled)
            first, size = parallel.partition(len(reduced[0]))
            return tuple(t.narrow(0, first, size) for t in reduced)
    return before_collective(_project_rows, family, *fields)


def _project_rows(family, x, scales, phi, action):
    """Compress repeated physical rows *after* drawing each stochastic action.

    For equal configurations the scaled amplitudes and every derivative
    differ only by a scalar. Project the actions onto that same direction.
    The discarded part is orthogonal to both the states and their tangents.
    """
    layout = packed_spatial_order(family)
    if layout is not None and layout.flip_parity is not None and has_plain_tree(family):
        # Choose alpha on the first single. Apply the same sign to the independently
        # drawn actions before projecting them onto the span of the derivatives.
        single = (x == 1) | (x == 2)
        first = single.int().argmax(1, keepdim=True)
        reverse = x.gather(1, first) == 2
        parity = (x == 3).sum(1, keepdim=True) & 1
        sign = 1 - 2 * (reverse & (parity != layout.flip_parity)).to(torch.int8)
        x = torch.where(reverse & single, 3 - x, x)
        phi, action = sign * phi, sign * action
    rows, group = x.unique(dim=0, return_inverse=True)
    if len(rows) == len(x):
        return x, scales, phi, action
    # Column offsets are global. Shift by each group's largest log amplitude.
    offset = scales[:, 0]
    base = offset.new_empty(len(rows))
    base.scatter_reduce_(0, group, offset, "amin", include_self=False)
    weight = (base[group] - offset).exp()
    size = base.new_zeros(len(rows)).index_add_(0, group, weight.square()).sqrt_()
    unit = (weight / size[group])[:, None]
    gauge = (base - size.log())[:, None] + (scales[:1] - offset[:1, None])

    def project(values):
        return values.new_zeros(gauge.shape).index_add_(0, group, unit * values)

    return rows, gauge, project(phi), project(action)


def _mix_gram(grams, whitening, reduction, fused):
    # Whitening mixes head derivatives even for independent heads.
    k, n, _ = grams.shape
    outer = whitening[:, :, None] * whitening[:, None, :]
    if fused:
        from nqs_torch._kernels.triton.linalg.gram import mix_gram

        return mix_gram(grams, outer, reduction)
    mixed = grams.flatten(1).T @ outer.flatten(1)
    return mixed.view(n, n, k, k).transpose(1, 2).contiguous().view(n * k, n * k).mul_(reduction)


def subspace_gram(family, layout, x, scales, psi, whitening, reduction, parallel, chunk):
    """Optional exact XX^T via affine layer factors, without a [B,K,P] Jacobian."""
    k = psi.shape[1]
    cached = None

    def panel_bytes(available):
        if available > 0 and use_gram_products(x.device) and use_nvidia_triton(x.device):
            return available
        return 0

    def plan():
        states = state_columns(family)
        if states is None or len(states) != k:
            return None
        heads = []
        for state in states:
            head = amplitude_derivative_factors(state)
            if head is None or head.components != 1:
                return None
            heads.append(head)
        blocks = [pair for h in heads for pair in h.parameters]
        widths = [width for h in heads for width in h.widths]
        slices = _parameter_layout(layout.parameters, blocks, widths)
        if slices is None:
            return None  # shared parameters have cross-column terms
        width = k + sum(a + b for head in heads for a, b, _ in head.widths)
        return heads, slices, width

    def pack(heads, width, workspace):
        rows = psi.new_empty((len(x), width))
        for lo in range(0, len(x), chunk):
            sl = slice(lo, lo + chunk)
            start = 0
            for i, head in enumerate(heads):
                with _inference_workspace(workspace):
                    result = head.evaluate(x[sl], log_scale=scales[sl, i])
                if result is None:
                    return None
                factors, _ = result
                for (a, delta), (left, right, _) in zip(factors, head.widths, strict=True):
                    count = len(x[sl])
                    if a.shape != (count, left) or delta.shape != (count, 1, right):
                        raise ValueError("amplitude derivative factors disagree with their layout")
                    if a.is_complex() or delta.is_complex():
                        return None
                    for part in (a, delta[:, 0]):
                        stop = start + part.shape[1]
                        rows[sl, start:stop].copy_(part)
                        start = stop
            rows[sl, start:].copy_(psi[sl])
        return rows

    def blocks(data, heads, slices):
        params = iter(slices)
        start = 0
        for head in heads:
            column = []
            for left, right, _ in head.widths:
                end = start + left + right
                column.append(
                    (
                        data[:, start : start + left],
                        data[:, None, start + left : end],
                        *next(params),
                    )
                )
                start = end
            yield column

    @torch.no_grad()
    def local_force(cotangent, budget):
        # Only retain the compact, private row buffer for the next Gram query.
        nonlocal cached
        if not 0 < len(x) <= chunk or torch.are_deterministic_algorithms_enabled():
            return None
        planned = plan()
        if planned is None:
            return None
        heads, slices, width = planned
        peak = 8 * (3 * len(x) * width + 4 * layout.n_parameters)
        if peak > budget:
            return None
        rows = pack(heads, width, budget - peak)
        if rows is None:
            return None
        result = psi.new_empty(layout.n_parameters)
        panel = panel_bytes(budget - peak)
        for i, column in enumerate(blocks(rows, heads, slices)):
            _write_factor_adjoint(result, column, cotangent[:, i : i + 1], panel_bytes=panel)
        cached = rows
        return result

    @torch.no_grad()
    def compute(counts, budget):
        nonlocal cached
        saved, cached = cached, None
        n = sum(counts) // k
        # Include padded exchange buffers, per-head Grams, mixing and layout
        # conversion. Cholesky reuses the allocation after these buffers die.
        solve_bytes = 24 * (n * k) ** 2
        if budget < solve_bytes:
            return None
        # A declined structured solve retains its blocks during the dense retry.
        blocks_bytes = 8 * k * n * n
        planned, flags = optional_collective(
            plan,
            parallel,
            x.device,
            metadata=(
                int(torch.are_deterministic_algorithms_enabled()),
                int(use_triton_gram_mix(psi, n, k)),
                int(solve_bytes + blocks_bytes <= budget and use_column_gram(psi, n, k)),
            ),
        )
        if planned is None:
            return None
        heads, slices, width = planned
        fused = all(eligible for _, eligible, _ in flags)
        structured = all(eligible for _, _, eligible in flags)
        if structured:
            solve_bytes += blocks_bytes
        padded = max(counts) // k * parallel.size
        copies = 1 if fused else 2
        peak = 8 * (6 * padded * width + n * n * (copies * k * k + k + 3) + 2 * k**3)
        retained = solve_bytes + 8 * n * (width + 4 * k)

        def local_rows():
            if budget < peak:
                return None
            if saved is not None and saved.shape[1] == width:
                return saved
            return pack(heads, width, budget - peak)

        rows, sizes = optional_collective(
            local_rows,
            parallel,
            x.device,
            metadata=(width, panel_bytes(budget - max(peak, retained))),
        )
        saved = None
        if rows is None or any(size != width for size, _ in sizes):
            return None
        # Replicas lift the coefficients independently and must choose the same arithmetic.
        panel = min(available for _, available in sizes)
        data = parallel.gather_vector(
            rows.flatten(), [c // k * width for c in counts], prepare=before_collective
        ).view(n, width)
        del rows
        # Two feature products coexist. The third matrix allowance can hold a panel.
        add_factor = (
            _factor_gram_kernel(n, x.device, parallel, panel_bytes=8 * n * n + budget - peak)
            if fused
            else None
        )

        def assemble():
            q = data[:, -k:] @ whitening
            grams = data.new_zeros((k, n, n))
            # The same factors implement the transpose after the dual solve.
            # Only keep their backing storage if it fits alongside Cholesky.
            keep = retained <= budget and not any(flag for flag, _, _ in flags)
            columns = list(blocks(data, heads, slices))
            for column, head, gram in zip(columns, heads, grams, strict=True):
                for (a, delta, _, _), (_, _, bias) in zip(column, head.widths, strict=True):
                    d = delta[:, 0]
                    if add_factor is not None and add_factor(gram, a, d, bias):
                        continue
                    if a.shape[1]:
                        gram.addcmul_((a @ a.T).add_(bias), d @ d.T)
                    else:
                        gram.addmm_(d, d.T, alpha=bias)
                # Project on both sides with I - QQ^T, including cross-rank rows.
                gram.addmm_(q, q.T @ gram, alpha=-1)
                gram.addmm_(gram @ q, q.T, alpha=-1)
            if structured:
                dense = partial(_mix_gram, grams, whitening, reduction, fused)
                matrix = ColumnGram(grams, whitening, reduction, dense)
            else:
                matrix = _mix_gram(grams, whitening, reduction, fused)

            @torch.no_grad()
            def lift(coefficients):
                # Every worker owns all rows in rank order. Apply X^T once
                # without a second determinant backward or parameter reduction.
                c = coefficients.view(n, k)
                cot = ((c - q @ (q.T @ c)) @ whitening.T) * reduction**0.5
                result = c.new_empty(layout.n_parameters)
                for i, column in enumerate(columns):
                    _write_factor_adjoint(result, column, cot[:, i : i + 1], panel_bytes=panel)
                return result

            return matrix, lift if keep else None

        return before_collective(assemble)

    return ReplicatedGram(compute), local_force
