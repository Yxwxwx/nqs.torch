"""Real-coordinate column screening on a separate weighted physical pilot."""

import torch


def residual_order(psi, image, columns, actions, limit, *, existing=0, rtol=1e-10):
    """Greedily score the unregularized, interior linear residual.

    Rows have already been multiplied by sqrt(weight). The resulting order is
    a proposal only. Re-solve the physical problem with its own radius and
    regularization on fresh data. The first existing columns are removed
    by an SVD before scoring. Return indices relative to the full input.
    """
    if (
        psi.ndim != 1
        or psi.shape != image.shape
        or columns.ndim != 2
        or actions.shape != columns.shape
        or columns.shape[0] != len(psi)
        or not 0 <= existing <= columns.shape[1]
        or limit < 0
        or not 0 <= rtol < 1
    ):
        raise ValueError("invalid residual pilot")
    n = psi.norm()
    if not (
        n > 0
        and n.isfinite()
        and image.isfinite().all()
        and columns.isfinite().all()
        and actions.isfinite().all()
    ):
        raise ValueError("zero or nonfinite physical pilot")
    p, h = psi / n, image / n

    def project(z):
        return z - p[:, None] * (p.conj() @ z)

    energy = (p.conj() @ h).real
    res = h - energy * p
    gauge = (p.conj() @ columns) / n
    a = project((actions - energy * columns) / n - res[:, None] * gauge)
    if a.is_complex():
        a = torch.cat([a.real, a.imag], 0)
        res = torch.cat([res.real, res.imag])
    if not a.shape[1] or limit == 0:
        return [], []
    threshold = rtol * a.norm(dim=0).max()
    if existing:
        u, sv, _ = torch.linalg.svd(a[:, :existing], full_matrices=False)
        basis = u[:, sv > rtol * sv[0]]
        rest = a[:, existing:]
        a = rest - basis @ (basis.T @ rest)
        res = res - basis @ (basis.T @ res)
    order = []
    scores = []
    for _ in range(min(limit, a.shape[1])):
        norms = a.norm(dim=0)
        valid = norms > threshold
        direction = a / torch.where(valid, norms, 1.0)
        gain = torch.where(valid, (res @ direction).square(), 0.0)
        value, idx = gain.max(0)
        if not value > 0:
            break
        i = int(idx)
        order.append(i + existing)
        scores.append(float(value))
        q = direction[:, i]
        res = res - q * (q @ res)
        for _ in range(2):
            a = a - q[:, None] * (q @ a)
        a[:, i] = 0
    return order, scores
