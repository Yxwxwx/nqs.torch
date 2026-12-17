"""Spin-pure radial readouts for fitting missing neural response directions."""

from __future__ import annotations

import math
from importlib.util import find_spec

import torch
from torch import nn


def occupations(x):
    """Spatial occupancies in the interleaved 0, alpha, beta, pair representation."""
    return (x & 1) + (x >> 1)


def response_decay(n_sites, n_electrons, tail_size):
    """Bound a bare spin-radial unit's mass outside its center charge pattern.

    Each charge pattern has at most D donor/acceptor pairs, so at most
    D**r patterns occur at substitution distance r. The normalized spin
    template has unit squared norm per allowed pattern. Summing the
    geometric bound over r >= 1 gives at most 1/tail_size. This is a width
    heuristic, not an error bound on a fitted or rescaled superposition.
    """
    if n_sites < 1 or not 0 <= n_electrons <= 2 * n_sites or tail_size < 1:
        raise ValueError("invalid sector or tail size")
    degree = min(n_sites, n_electrons) * min(n_sites, 2 * n_sites - n_electrons)
    return 1 / math.sqrt(max(1, degree) * (tail_size + 1))


def _slots(x):
    single = (x == 1) | (x == 2)
    beta = x == 2
    index = single.long().cumsum(1) - single.long()
    # The order of the singly occupied orbitals fixes a common spin coordinate.
    return torch.zeros_like(x).scatter_add_(1, index.clamp_max(x.shape[1] - 1), beta.long())


class SpinRadial(nn.Module):
    """RBF hidden features on charge patterns with a highest-weight spin projector.

    For n beta and n+M alpha singles, the S=Ms projector between spin strings
    differing by d exchanges has element
    (M+1)/(n+M+1) * (-1)**d / binom(n+M,d). It follows from the S+ null
    condition and the diagonal of the projector. Every prototype supplies
    a reference string for each possible number of singles. We normalize each
    spin column by dividing by the square root of its diagonal, so features
    extend beyond the center's occupation class. Only readouts need fitting.
    """

    powers: torch.Tensor
    template: torch.Tensor
    projector: torch.Tensor
    pop: torch.Tensor
    levels: torch.Tensor
    electrons: torch.Tensor
    radial: torch.Tensor
    packed: torch.Tensor
    decay: torch.Tensor

    def __init__(self, centers, ms2, *, rho=0.02):
        super().__init__()
        if not 0 <= rho < 1 or centers.ndim != 2 or not centers.numel() or ms2 < 0:
            raise ValueError("invalid spin radial centers")
        x = centers.cpu()
        if (
            x.dtype != torch.long
            or not ((x >= 0) & (x <= 3)).all()
            or not (((x == 1).sum(1) - (x == 2).sum(1)) == ms2).all()
        ):
            raise ValueError("requires highest weight electron configurations")
        length = x.shape[1]
        nb = (length - ms2) // 2
        if length > 62:
            raise ValueError("spin masks exceed the int64 range")
        # Priority is deterministic and reproduces the spin string at the center.
        priority = _slots(x).argsort(dim=1, descending=True, stable=True)
        template = torch.zeros((nb + 1, len(x)), dtype=torch.long)
        proj = torch.zeros((nb + 1, nb + 1), dtype=torch.float64)
        for n in range(nb + 1):
            valid = priority < n * 2 + ms2
            chosen = valid & (valid.long().cumsum(1) <= n)
            template[n] = ((1 << priority) * chosen).sum(1)
            for d in range(n + 1):
                proj[n, d] = (
                    (-1) ** d * math.sqrt((ms2 + 1) / (n + ms2 + 1)) / math.comb(n + ms2, d)
                )
        occ = occupations(x)
        # L1 distance / 2 counts spatial substitutions for fixed charge.
        code = (occ[:, :, None] > torch.arange(2)).flatten(1).double()
        pop = torch.tensor([n.bit_count() for n in range(256)])
        self.length = length
        self.log_rho = math.log(rho) if rho else None
        self.register_buffer("radial", code.mT.contiguous())
        self.register_buffer("electrons", code.sum(1))
        self.register_buffer("template", template)
        self.register_buffer("projector", proj)
        self.register_buffer("pop", pop)
        self.register_buffer("levels", torch.arange(2))
        self.register_buffer("powers", 1 << torch.arange(length))
        self.register_buffer(
            "packed",
            torch.stack([((occ > k) * self.powers).sum(1) for k in range(2)]).int(),
        )
        self.register_buffer(
            "decay",
            (torch.arange(2 * length + 1, dtype=torch.float64) * self.log_rho).exp()
            if self.log_rho is not None
            else (torch.arange(2 * length + 1) == 0).double(),
        )
        self.to(centers.device)

    def forward(self, x):
        return self._evaluate(x, width_tangent=False)

    def log_decay_tangent(self, x):
        """Differentiate all units along a common change in log(rho).

        At spatial substitution distance d the radial factor becomes
        d * rho**d. The tangent vanishes on each prototype's own charge
        pattern, and is a spin-pure amplitude function on arbitrary kets.
        """
        return self._evaluate(x, width_tangent=True)

    def _evaluate(self, x, *, width_tangent):
        if (
            x.ndim != 2
            or x.shape[1] != self.length
            or x.dtype != torch.long
            or x.device != self.radial.device
        ):
            raise ValueError("expected int64 configurations in the prototype sector")
        if (
            x.is_cuda
            and torch.version.cuda is not None
            and not torch._C._are_functorch_transforms_active()
            and not torch.compiler.is_compiling()
            and self.length <= 32
            and len(x)
            and find_spec("triton") is not None
        ):
            from _st_packed import evaluate

            with torch.cuda.device(x.device):
                decay = self.decay
                if width_tangent:
                    decay = decay * torch.arange(len(decay), device=x.device)
                return evaluate(x, self.packed, self.template, self.projector, decay)
        return self._dense(x, width_tangent=width_tangent)

    def _dense(self, x, *, width_tangent=False):
        codes = (occupations(x)[:, :, None] > self.levels).flatten(1).double()
        distance = self.electrons - codes @ self.radial
        radial = (
            (distance * self.log_rho).exp()
            if self.log_rho is not None
            else (distance == 0).double()
        )
        if width_tangent:
            radial = distance * radial
        slots = _slots(x)
        n = slots.sum(1)
        mask = (slots * self.powers).sum(1)
        different = mask[:, None] & ~self.template[n]
        d = self.pop[different & 255]
        for b in range(8, self.length, 8):
            d = d + self.pop[(different >> b) & 255]
        return radial * self.projector[n[:, None], d]


class FrozenSpinReadout(nn.Module):
    """Replay several fitted radial heads with one shared charge scale per row.

    Each pair consists of prototype rows and the corresponding final readout
    matrix after all active-space rotations. The common scale must be a
    function of the physical ket alone, never a quadrature weight.
    """

    weight: torch.Tensor

    def __init__(self, parts, ms2, *, rho=0.02):
        super().__init__()
        centers, matrices = zip(*parts, strict=True)
        if any(w.ndim != 2 or len(x) != len(w) for x, w in zip(centers, matrices, strict=True)):
            raise ValueError("one readout row per spin prototype required")
        weight = torch.cat(matrices).detach()
        if weight.dtype not in (torch.float64, torch.complex128):
            raise ValueError("expected FP64 or complex128 neural coefficients")
        rows = torch.cat(centers)
        if rows.device != weight.device:
            raise ValueError("prototypes and readouts must share a device")
        # Repeated prototypes have exactly the same spin template and radial
        # function. Combine their rotated weights once, before any ket replay.
        unique, inv = torch.unique(rows.cpu(), dim=0, return_inverse=True)
        if len(unique) < len(rows):
            merged = torch.zeros(len(unique), weight.shape[1], dtype=weight.dtype, device="cpu")
            weight = merged.index_add_(0, inv, weight.cpu()).to(rows.device)
            rows = unique.to(rows.device)
        self.features = SpinRadial(rows, ms2, rho=rho)
        self.register_buffer("weight", weight)

    def forward(self, x, scale=None):
        hidden = self.features(x)
        if scale is not None:
            if scale.shape != (len(x),):
                raise ValueError("expected one scale per row")
            hidden = hidden * scale[:, None]
        return hidden.to(self.weight.dtype) @ self.weight


def _supported_fit(q_tail, tail, beta):
    """Constrain new directions before compressing them into residual heads.

    For orthonormal [q, tangent], row leverage is the maximum squared
    amplitude of any normalized readout at that row. If a single IID draw
    can carry more than one of the 16 deletion blocks' shares, constrain
    the extension to vanish there. Existing amplitudes and quadrature
    weights never change. Unsupported initial directions still need an
    independent check. This heuristic does not certify root identity.
    """
    leverage = tail.abs().square().sum(1) + q_tail.abs().square().sum(1)
    critical = tail[leverage > 1 / 16]
    if not len(critical):
        return beta
    _, s, vh = torch.linalg.svd(critical, full_matrices=False)
    bad = vh[s > 1.0e-10]
    if len(bad) == len(beta):
        raise ArithmeticError("no supported extension")
    return beta - bad.mH @ (bad @ beta)


def _ridge_readout(feature, rhs, norms, q, core, ridge):
    """Whiten an augmented design [B; sqrt(ridge) I] without materializing it.

    Normalize before regularization so units with different physical
    scales can participate. In the whitened coordinates the tail
    constraints are orthogonal projections, just as for an SVD fit.
    """
    scale = norms.clamp_min(norms.max() * math.sqrt(ridge))
    b = feature / scale
    gram = b.mH @ b
    gram.diagonal().add_(ridge)
    lower, info = torch.linalg.cholesky_ex(gram)
    if int(info):
        raise ArithmeticError("unresolved regularized features")
    solve = torch.linalg.solve_triangular
    beta = solve(lower, b.mH @ rhs, upper=False)
    if core is not None and core < len(q):
        tail = solve(lower, b[core:].mH, upper=False).mH
        beta = _supported_fit(q[core:], tail, beta)
    out = solve(lower.mH, beta, upper=True) / scale[:, None]
    if not torch.isfinite(out).all():
        raise ArithmeticError("nonfinite regularized readout")
    return out


def response_labels(residual, energy, diagonal, damping, *, include_raw=False):
    """Keep a raw channel at resonance where the real damped inverse vanishes."""
    if not 0 < damping < math.inf:
        raise ValueError("expected positive damping")
    if diagonal is None:
        return residual
    gap = energy - diagonal[:, None]
    scaled = residual * (gap / (gap.square() + damping**2))
    if include_raw:
        return torch.cat((scaled, residual), dim=1)
    # One resonant root must not lose its only response just because
    # another root in the same block has an ordinary diagonal gap.
    return torch.where((scaled == 0).all(dim=0), residual, scaled)


def fit_readout(
    x, hx, radial, coeff, e, *, diagonal=None, damping=0.02, rtol=1.0e-8, core=None, ridge=0.0
):
    """Signed residual supervision only on sampled rows. Return replayable coefficients.

    x, hx and radial carry the same square-root weights. The fitted response
    is x @ against + radial @ readout. No application of H to the labels.
    """
    rhs = response_labels(hx @ coeff - (x @ coeff) * e, e, diagonal, damping)
    return fit_targets(x, radial, rhs, rtol=rtol, core=core, ridge=ridge)


def fit_targets(x, radial, rhs, *, rtol, core, ridge):
    """Fit several signed labels in the same projected feature coordinates."""
    from _st_block import whiten

    if not 0 < rtol < 1 or not 0 <= ridge < 1:
        raise ValueError("invalid fit resolution or ridge")
    if core is not None and not 0 <= core <= len(x):
        raise ValueError("invalid deterministic core size")
    if not radial.shape[1]:
        raise ArithmeticError("no hidden features")
    z, _ = whiten(x, truncate=True)
    q = x @ z
    dual = z @ q.mH
    proj = dual @ radial
    feature = radial - x @ proj
    rhs = rhs - x @ (dual @ rhs)
    norms = torch.linalg.vector_norm(radial, dim=0)
    if ridge:
        if not torch.linalg.vector_norm(feature, dim=0).max() > norms.max() * rtol:
            raise ArithmeticError("no independent readout")
        out = _ridge_readout(feature, rhs, norms, q, core, ridge)
        return -proj @ out, out, torch.linalg.vector_norm(feature @ out - rhs, dim=0)
    left, s, right = torch.linalg.svd(feature, full_matrices=False)
    # A bank entirely in the active span leaves only roundoff after projection.
    # Scale the cutoff against the original features as well. Otherwise the
    # largest singular value of the remainder can itself be numerical noise.
    scale = norms.max()
    rank = int((s > torch.maximum(s[:1], scale) * rtol).sum())
    if not rank:
        raise ArithmeticError("no independent readout")
    basis = left[:, :rank]
    beta = basis.mH @ rhs
    if core is not None:
        beta = _supported_fit(q[core:], basis[core:], beta)
    out = (right[:rank].mH / s[:rank]) @ beta
    return -proj @ out, out, torch.linalg.vector_norm(feature @ out - rhs, dim=0)


def spin_pivots(rows, priority, used, count, *, max_group=256):
    """Select spin-radial prototypes on a fixed highest-weight training core.

    Within a spatial occupation, normalized projected spin strings have
    inner product (-1)^d / binom(n_alpha, d). Pivot their Gram by residual
    priority, skipping linear dependencies in this local spin space. Reserve
    half the budget for directions independent of all previous centers, then
    allow revisits independent of the current selection. A dependent string
    can still differ on other charges. Use ordinary priority on exhaustion
    or in oversized groups. This is a selection rule, never a truncation
    of the physical measure or an identity for merging trained neurons.
    """
    import numpy as np

    if (
        rows.ndim != 2
        or not rows.size(1)
        or rows.dtype != torch.long
        or not 0 < count <= len(rows)
        or max_group < 1
        or priority.shape != (len(rows),)
        or not priority.is_floating_point()
        or used.shape != (len(rows),)
        or used.dtype != torch.bool
        or used.device != rows.device
        or priority.device != rows.device
    ):
        raise ValueError("expected spatial rows, residual priorities and a history mask")
    x = rows.cpu().numpy()
    weights = priority.detach().double().cpu().numpy()
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("expected finite nonnegative residual priorities")
    up = (x == 1).sum(1)
    beta = x == 2
    down = beta.sum(1)
    pairs = (x == 3).sum(1)
    if np.any((x < 0) | (x > 3)) or up[0] < down[0] or np.ptp(up + pairs) or np.ptp(down + pairs):
        raise ValueError("expected one highest-weight electron sector")

    _, groups, sizes = np.unique(
        (x & 1) + (x >> 1), return_inverse=True, return_counts=True, axis=0
    )
    order = weights.argsort(kind="stable")[::-1]
    ordered = order[groups.ravel()[order].argsort(kind="stable")]
    blocks = []
    for ids in np.split(ordered, sizes.cumsum()[:-1]):
        if not 1 < len(ids) <= max_group:
            continue
        a, b = int(up[ids[0]]), int(down[ids[0]])
        table = np.array([(-1) ** k / math.comb(a, k) for k in range(b + 1)])
        masks = beta[ids].astype(np.int64)
        blocks.append((ids, table[b - masks @ masks.T]))

    def independent(prior):
        # Order-preserving Cholesky on each small charge block. Process the
        # history first so a fresh row cannot displace a previous direction.
        eligible = ~prior
        for ids, gram in blocks:
            active = prior[ids]
            perm = (~active).argsort(kind="stable")
            factor = np.empty_like(gram)
            rank = 0
            for j in perm:
                coeff = factor[j, :rank]
                mass = 1 - coeff @ coeff
                if mass <= 1.0e-9:
                    eligible[ids[j]] = False
                    continue
                factor[:, rank] = (gram[:, j] - factor[:, :rank] @ coeff) / math.sqrt(mass)
                rank += 1
        return order[eligible[order]]

    chosen = np.zeros(len(rows), dtype=bool)
    fresh = independent(used.cpu().numpy())[: count // 2]
    chosen[fresh] = True
    more = independent(chosen)[: count - len(fresh)]
    chosen[more] = True
    fallback = order[~chosen[order]][: count - len(fresh) - len(more)]
    return torch.as_tensor(np.concatenate((fresh, more, fallback)), device=rows.device)
