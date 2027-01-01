"""Leverage-score integration of physical rows drawn in Born tuples."""

import torch

from nqs_torch._dispatch import use_gram_reductions
from nqs_torch._module_guards import has_plain_tree
from nqs_torch._precision.failure import NumericalValueError, before_collective, optional_collective
from nqs_torch._wavefunction import scale_amplitude
from nqs_torch.wavefunction import packed_spatial_order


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


def _dense_frame(f, volumes):
    """A dense change of basis rules out every common proper coordinate span."""
    k = f.shape[1]
    volume, best = volumes.max(0)
    basis = f.view(-1, k, k).index_select(0, best.view(1))[0]
    coords = torch.linalg.solve_ex(basis.T, f.T).result.T.abs()
    # Conservative margins for normalized real frames of order at most four.
    dense = coords > 1e-7 * coords.amax(1, keepdim=True)
    return (volume > -4) & dense.view(-1, k, k).all((1, 2)).any()


def _scale_rows(f, h, gauge, weight):
    root = weight.sqrt()[:, None]
    if not (root.isfinite() & (root > 0)).all():
        raise NumericalValueError("invalid marginal NES integration weights")
    return f * root, h * root, gauge - root.log()


def _replicated_fit(phi, parallel, normalize):
    """Exchange short rows once, coordinating preparation and scaling with the fit."""
    from nqs_torch._native import native_operator

    n = len(phi) * phi.shape[-1]

    def pack():
        if not 0 < n <= 4096 or not use_gram_reductions(phi.device):
            return None
        op = native_operator(phi.device, "tyler_fit")
        if op is None:
            return None
        f, h, gauge, mass, volumes = normalize()
        if not _dense_frame(f, volumes):
            return None
        return op, torch.cat((f, mass[:, None]), 1), f, h, gauge, mass

    data, meta = optional_collective(pack, parallel, phi.device, metadata=(n,))
    if data is None:
        return None
    counts = [count for (count,) in meta]
    # Keep the padded exchange within the existing local fourth-moment workspace.
    if sum(counts) > 4096 or max(counts) > 2 * min(counts) or not min(counts):
        return None
    kernel, packed, f, h, gauge, mass = data
    shape = [count * packed.shape[1] for count in counts]
    rows = parallel.gather_vector(packed.flatten(), shape, prepare=before_collective)

    def run():
        weights, status = kernel(rows.view(-1, packed.shape[1]))
        iterations, error = status.tolist()
        if not iterations:
            return None
        weight = weights.narrow(0, sum(counts[: parallel.rank]), n)
        return _scale_rows(f, h, gauge, weight), int(iterations), error, f, mass, weight

    return optional_collective(run, parallel, phi.device)[0]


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

    def refined_score():
        # Each tuple contributes D = Z*Z-I. Use D = Z*(ZZ*-I)Z-D² to avoid
        # subtracting near-unit diagonal entries of nearly orthogonal frames.
        z = (f @ basis).view(-1, k, k)
        z = z / z.norm(dim=2, keepdim=True)
        off = z @ z.mH
        off.diagonal(dim1=1, dim2=2).zero_()
        d = z.mH @ z - eye
        return (mass[::k, None, None] * (z.mH @ (off @ z) - d @ d)).sum(0)

    for i in range(64):
        weight, local = before_collective(moment)
        c = parallel.sum_(local)
        t = (c @ eye.flatten()).reshape(k, k)
        t = (t + t.mH) * 0.5
        score = t - eye
        error = float(score.norm())
        if not error < float("inf"):
            raise NumericalValueError("singular marginal NES overlap")
        h = (torch.kron(t, eye) + torch.kron(eye, t.T.contiguous())) * 0.5 - c
        if error <= 1e-11:
            # Lift only the scale null mode. A fixed ridge can dominate a soft shape mode.
            system = h + torch.outer(eye.flatten(), eye.flatten()) / k
            score = parallel.sum_(before_collective(refined_score))
        else:
            system = h
            system.diagonal().add_(1e-10)
        x = torch.linalg.solve_ex(system, score.flatten()).result.reshape(k, k)
        x = (x + x.mH) * 0.5
        # A small residual may still leave a large change in relative row weights.
        if error <= 1e-11 and x.norm() <= 1e-8:
            if stats is not None:
                from ._tyler import newton_statistics

                stats.update(before_collective(newton_statistics, h, k))
            return weight, i + 1, error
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


def _fit_directions(f, mass, volumes, parallel, stats):
    _check_row_span(f, volumes, parallel)
    # Keep the fourth-order collective below 1 MiB for large state families.
    fit = _newton_fit if f.shape[-1] ** 4 <= (1 << 16) else _fixed_point
    return fit(f, mass, parallel, stats)


@torch.no_grad()
def marginal_rows(phi, action, scales, offsets, weights, parallel, *, diagnostic_rows=None):
    """Return scaled physical rows and their frozen log scales.

    For S = F* F the inclusion probability of x in a volume sample is
    F[x] S^-1 F[x]*. Estimate S up to a common factor by Tyler iteration.
    The sample contains K rows per tuple, so each row inherits its tuple
    weight. Row-normalization cancels in both sides of the moment equation.
    """
    k = phi.shape[-1]

    compact = phi.is_cuda and phi.dtype == torch.float64 and 2 <= k <= 4 and parallel.size <= 2

    def normalize():
        # Undo tuple-dependent column gauges. Common row scales cancel in the fit.
        if compact and offsets is None and use_gram_reductions(phi.device):
            magnitude = phi.abs().amax(-1, keepdim=True)
            peak = magnitude.log()
            f, h = phi / magnitude, action / magnitude
            log_scale = scales + peak
        else:
            shift = 0.0 if offsets is None else offsets[:, None, :]
            peak = (phi.abs().log() + shift).amax(-1, keepdim=True)
            f, h = scale_amplitude(torch.stack((phi, action)), shift - peak).unbind()
            log_scale = scales - shift + peak
        volumes = torch.linalg.slogdet(f).logabsdet
        if not (f.isfinite().all() & h.isfinite().all() & volumes.isfinite().all()):
            if not peak.isfinite().all():
                raise NumericalValueError("zero or nonfinite Born marginal row")
            raise NumericalValueError("invalid positive-mass Born tuple or Hamiltonian action")
        return (
            f.reshape(-1, k),
            h.reshape(-1, k),
            log_scale.reshape(-1, k),
            weights.repeat_interleave(k),
            volumes,
        )

    result = _replicated_fit(phi, parallel, normalize) if compact else None
    stats = {} if diagnostic_rows is not None else None
    if result is not None:
        scaled, iterations, error, f, mass, weight = result
        if stats is not None:
            from ._tyler import fitted_statistics

            stats.update(fitted_statistics(f, mass, weight, parallel))
    else:
        f, h, gauge, mass, volumes = before_collective(normalize)
        weight, iterations, error = _fit_directions(f, mass, volumes, parallel, stats)
        scaled = before_collective(_scale_rows, f, h, gauge, weight)

    if stats is not None:
        from ._tyler import row_statistics

        stats.update(row_statistics(diagnostic_rows, mass, parallel))
    return *scaled, dict(marginal_iterations=iterations, marginal_residual=error, **(stats or {}))


def coalesce_subspace_rows(x, scales, phi, action, parallel, family):
    """Balance distinct physical rows across ranks when the pooled fields are small."""
    fields = (x, scales, phi, action)
    if parallel.size > 1:
        counts = parallel.row_counts(len(x), x.device)
        row_bytes = sum(t.element_size() * t.shape[1] for t in fields)
        # Bound the padded gather. Large batches keep the local compression path.
        if parallel.size * max(counts) * row_bytes <= 8 << 20:
            if x.is_cuda and all(t.dtype in (torch.int64, torch.float64) for t in fields):
                # Preserve every bit of both integer IDs and FP64 data in one exchange.
                packet = before_collective(
                    lambda: torch.cat([t.resolve_neg().view(torch.int64) for t in fields], dim=1)
                )
                data = parallel.gather_rows(packet, counts, prepare=before_collective)
                parts = data.split([t.shape[1] for t in fields], dim=1)
                pooled = (part.view(t.dtype) for part, t in zip(parts, fields, strict=True))
            else:
                pooled = (
                    parallel.gather_rows(t, counts, prepare=before_collective) for t in fields
                )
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
    if x.is_cuda and layout is not None and 0 < x.shape[1] <= 31:
        from nqs_torch.hilbert._configuration import pack_ids, unique_word_indices

        # Keep lexicographic row order, with the sign bit clear.
        indices, group = unique_word_indices(pack_ids(x.flip(1), 2).T)
        rows = x[indices]
    else:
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
