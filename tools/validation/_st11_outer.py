"""Conditional block inverse iteration. Separate inner and outer counters.

A held check is a development heuristic. It never certifies a target identity.
The same z is used within a run, so this filter favours *nearest* eigenvalues.
"""

import torch
from torch import nn


class RHS(nn.Module):
    def __init__(self, response, heads, device):
        super().__init__()
        self.network = response
        self.register_buffer("mix", torch.eye(heads, device=device, dtype=torch.complex128))

    def forward(self, x):
        return self.network(x) @ self.mix


@torch.no_grad()
def check_outer(b, z, panels, limit=0.1):
    """Measure the unprojected residual twice, whiten on panel 1, check on panel 2."""
    records = []
    mix = None
    scale = None
    ok = True
    if len(panels) != 2 or b.response is b.rhs.network:
        raise ValueError("two independent panels and a frozen copy required")
    for rows, w in panels:
        x, r, relative, kets, edges = b._residual(rows, w, 0.0, 0, None)
        rhs = b.rhs(rows) * w.sqrt()[:, None]
        hx = z * x - r - rhs
        u, s, vh = torch.linalg.svd(x, full_matrices=False)
        info = {
            "max_relative": float(relative.max()),
            "relative": relative.tolist(),
            "kets": kets,
            "edges": edges,
            "singular": s.tolist(),
        }
        records.append(info)
        if len(s) != x.shape[1] or s[-1] <= 1e-10 * s[0]:
            ok = False
            continue
        white = vh.mH / s
        projected = u.mH @ (hx @ white)
        values, c = torch.linalg.eigh((projected + projected.mH) * 0.5)
        info.update(
            ritz=values.tolist(),
            physical_residual=((hx @ white) @ c - (u @ c) * values).norm(dim=0).tolist(),
        )
        ok = ok and info["max_relative"] <= limit
        if mix is None:
            mix = white @ c
            scale = float(rhs.norm() / x.shape[1] ** 0.5)
        else:
            y = x @ mix
            g = y.mH @ y
            info["whitening_defect"] = float(
                torch.linalg.matrix_norm(g - torch.eye(len(s), device=x.device), ord=2)
            )
            ok = ok and info["whitening_defect"] <= 0.25
    if ok and mix is not None:
        assert scale is not None
        b.rhs.network.load_state_dict(b.response.state_dict())
        b.rhs.mix.copy_(scale * mix)
    return {"promoted": bool(ok and mix is not None), "panels": records}
