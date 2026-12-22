"""Independent fixed-energy and identity checks. Statistical cutoffs are empirical."""

import numpy as np
import torch

from .step import measure


def jackknife(parts):
    """Paired delete-one-batch ratios, with no IID assumption within a batch."""
    a = np.asarray(parts)
    leave = a.sum(axis=0) - a
    estim = leave[:, 0] / leave[:, 1]
    return float(a[:, 0].sum() / a[:, 1].sum()), float(np.sqrt((len(a) - 1) * np.var(estim)))


def witness(panel, q, hq, e):
    """Partial inertia in a decoupled, symmetry-compatible test space."""
    path = panel.path
    i, j = divmod(panel.union, path.n)
    support = path.u[i, None] * path.witness[j]
    cols = torch.as_tensor(support, device=q.device)
    sw = panel.weight.sqrt()[:, None]
    x = cols[panel.index] * sw
    y = panel.action(cols) * sw
    # Remove the target anchor. Keep at least the next higher phonon level.
    use = [m for m in range(cols.size(1)) if m != path.k]
    overlap = q @ x
    a = x[:, use] - torch.outer(q, overlap[use])
    b = y[:, use] - torch.outer(hq, overlap[use])
    vals, v = torch.linalg.eigh(a.T @ a)
    if vals[0] <= 1e-9 * vals[-1] or vals[0] < 1e-10:
        return dict(ok=False, reason="witness rank", rank=int((vals > 1e-10).sum()))
    transform = v / vals.sqrt()
    small = (a @ transform).T @ ((b - e * a) @ transform)
    spectrum = torch.linalg.eigvalsh((small + small.T) * 0.5)
    negative = int((spectrum < 0).sum())
    gap = float(spectrum.abs().min())
    return dict(
        ok=negative == path.k and gap > 1e-5,
        rank=len(vals),
        negative=negative,
        margin=gap,
        skew=float((small - small.T).norm()),
        anchor_overlap=float(overlap[path.k].square()),
    )


@torch.no_grad()
def confirm(net, old, new, screen_energy, panels, limit) -> dict:
    """Each confirmation stream is consumed once. Compare old/new on the same rows."""
    records = []
    for panel in panels:
        net.install(old)
        x, _, _, before = measure(net, panel)
        net.install(new)
        q, hq, e, after = measure(net, panel)
        signed = net.evaluate(panel.ids)[0]
        mass = float(panel.weight @ signed.square())
        test = witness(panel, q, hq, e)
        records.append(
            dict(
                mass=mass,
                rho2=float((hq - screen_energy * q).square().sum()),
                before=before,
                after=after,
                energy=e,
                overlap=float((q @ x).square()),
                witness=test,
                **panel.stats,
            )
        )
    if len(records) == 1:
        mean, se = records[0]["rho2"], 0.0
    else:
        mean, se = jackknife([(r["mass"] * r["rho2"], r["mass"]) for r in records])
    overlap = min(r["overlap"] for r in records)
    upper = mean + 3 * se
    reasons = []
    if not np.isfinite(upper) or upper > limit**2:
        reasons.append("residual")
    if not overlap >= 0.90:
        reasons.append("overlap")
    if not all(r["witness"]["ok"] for r in records):
        reasons.append("identity")
    return dict(
        ok=not reasons,
        reasons=reasons,
        mean=mean,
        se=se,
        upper=upper,
        overlap=overlap,
        panels=records,
    )
