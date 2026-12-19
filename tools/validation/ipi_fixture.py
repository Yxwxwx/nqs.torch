"""Use isolated upstream fixtures to check both inverse-update domains."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from ipi_spin import TransportRBM, author_system, linearize

from nqs_torch.optimizer import IPISolver

path = Path(os.environ["IPI_RUN"])
torch.set_default_dtype(torch.float64)
device = torch.device(sys.argv[1])


def t(x):
    return torch.as_tensor(x, device=device)


def compare(s, row):
    p = IPISolver(method="author", rcond=1e-5).solve(s)
    errors = [
        float((v - t(row[name])).abs().max())
        for v, name in zip([s.t, s.b, s.r], "XYe" if "e" in row else "XY")
    ]
    d = t(row["dx"])
    delta = float((p.direction + d).norm() / max(1.0, d.norm()))
    print(p.diagnostics["domain"], errors, delta, p.residual)
    assert max(errors) <= 1e-10 and delta <= 1e-8


def verify():
    for row in json.loads((path / "author_fixture.json").read_text()):
        x = t(row["spin_rows"])
        n = len(x)
        states = torch.cat(
            (x[:, None], x[:, None] * (1 - 2 * torch.eye(4, device=device))), 1
        ).reshape(-1, 4)
        w = torch.cat((states, states * states.roll(1, 1), states * states.roll(2, 1)), 1)
        if row["phase"]:
            w = w + 0.2j * w.roll(2, 1)
        log = (w @ t(row["theta"]).to(w.dtype)).reshape(n, 5)
        ratio = -(log[:, 1:] - log[:, :1]).exp()
        w = w.reshape(n, 5, -1)
        h = torch.cat(((-row["lambda_tfim"] * (x * x.roll(1, 1)).sum(1))[:, None], ratio), 1)
        compare(
            author_system(
                w[:, 0],
                torch.arange(n, device=device),
                h.sum(1),
                (h[:, :, None] * w).sum(1),
                row["omega"],
            ),
            row,
        )
    model = TransportRBM(path / "R1-init.npz", "chain").to(device)
    with np.load(path / "real_rbm.npz") as a:
        x = t(a["x"])
        print("log", float((model(x).detach() - t(a["log"])).abs().max()))
        s, _, _ = linearize(model, x, float(a["lam"]), float(a["omega"]))
        compare(s, a)

    if (path / "square_rbm.npz").exists():
        with np.load(path / "square_rbm.npz") as data:
            x = t(data["x"]).reshape(-1, 16)
            for i, tag in enumerate(("gs", "k00", "k10", "k11", "k21", "k22")):
                net = TransportRBM(path / f"R2-{i + 1:02d}-init.npz", tag).to(device)
                delta = net(x).detach() - net.initial(x) - t(data["logs"][i])
                print(tag, float(delta.abs().max()))
                assert delta.abs().max() < 1e-10


if __name__ == "__main__":
    verify()
