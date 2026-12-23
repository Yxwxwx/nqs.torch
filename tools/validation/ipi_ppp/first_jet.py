"""Conditional projected-action potentials and frozen signed steps. No state promotion."""

import json
from pathlib import Path
from typing import Any

import torch

from nqs_torch.optimizer import IPISolver
from tools.validation.ipi_phase6.seal import digest

ROOT = Path("logs/ipi_ppp_repair5")


def physical(q, h, x):
    n = q.norm()
    e = q @ h / n.square()
    a = (h - e * q) / n
    mass = a.square()
    return dict(
        energy=float(e),
        rho=float(a.norm()),
        shell=[float(mass[x[:, -30:].sum(1).clamp_max(3) == i].sum()) for i in range(4)],
    )


def residual(q, h):
    n = q[:, 0].norm()
    u = q[:, 0] / n
    h0 = h[:, 0] / n
    e = u @ h0
    r = h0 - e * u
    d = q[:, 1:] / n
    a = h[:, 1:] / n - e * d - r[:, None] * (u @ d)
    return r, a - u[:, None] * (u @ a)


def project(a, r):
    u, s, vh = torch.linalg.svd(a, full_matrices=False)
    keep = s > 1e-9 * s[0]
    c = vh[keep].T @ ((u[:, keep].T @ r) / s[keep])
    return c, int(keep.sum())


def main():
    folder = ROOT / "sai/3874878/out"
    data = {}
    for row in json.loads((folder / "log.json").read_bytes())["events"]:
        path = folder / (row["key"] + ".pt")
        assert digest(path) == row["sha"]
        data[row["key"]] = torch.load(path, map_location="cpu", weights_only=True)
    train = data["train"]
    r, a = residual(train["q"], train["h"])
    start = len(train["theta"]) - 32
    record = {}
    for arm in ["O00", "O01", "O10", "O11"]:
        idx = list(range(start))
        if arm[2] == "1":
            idx.extend([start, start + 1])
        if arm[1] == "1":
            idx.extend(range(start + 2, start + 32))
        cols = [0] + [i + 1 for i in idx]
        q, h = train["q"][:, cols], train["h"][:, cols]
        step = IPISolver(rcond=train["rtol"]).solve_moments(q.T @ q, q.T @ h)
        c = step.target()
        delta, rank = project(a[:, idx], -r)
        mr = (r + a[:, idx] @ delta).norm()
        item: dict[str, Any] = dict(
            rank=rank,
            gram_rank=len(step.coefficients),
            skew=float(step.skew),
            length=float(step.coefficients.norm()),
            signed=step.spectrum.tolist(),
            mr=float(mr),
            potential=float(1 - (mr / r.norm()) ** 2),
            mr_length=float(
                (
                    q[:, 1:] @ delta
                    - q[:, 0] * ((q[:, 0] @ q[:, 1:]) @ delta) / (q[:, 0] @ q[:, 0])
                ).norm()
                / q[:, 0].norm()
            ),
        )
        for key, d in data.items():
            u, v = d["q"][:, cols], d["h"][:, cols]
            rr, aa = residual(u, v)
            item[key] = physical(u @ c, v @ c, d["x"])
            item[key].update(
                linear=float((rr + aa @ (c[1:] / c[0])).norm()), mr=float((rr + aa @ delta).norm())
            )
        item.update(indices=idx, coeff=c.tolist())
        record[arm] = item
        print(
            arm,
            rank,
            item["gram_rank"],
            item["length"],
            item["mr_length"],
            item["held"],
            flush=True,
        )
    (ROOT / "frozen.json").write_text(json.dumps(record, allow_nan=False))


if __name__ == "__main__":
    main()
