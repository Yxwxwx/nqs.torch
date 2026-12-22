"""Post-trial full residual checks in small spaces, separate from online approval."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from ..ipi_phase4.common import reference
from .banks import prepare
from .systems import operator


@torch.no_grad()
def check(folder, seed=104101):
    record = json.loads((folder / "result.json").read_text())
    family, n, levels, target = record["case"]
    if n > 4:
        return
    tau = record["tau_trial"]
    if family == "bedt":
        x = np.indices((levels, levels)).reshape(2, -1).T
        d, p, v = reference("bedt").basis("39", levels)
        sign = 1 if target == "gs" else -1
        h = np.diag(d - sign * (0.37 - 0.07 * tau) * p) + tau * v
    else:
        x, d, v = reference("pyra4").operators(levels - 1)
        h = d + tau * v
    op = operator(family, n, levels, target, "cpu")
    model, _, _ = prepare(op, target, record["m"], seed)
    model.load_state_dict(
        torch.load(folder / "candidate.pt", map_location="cpu", weights_only=True)["state"]
    )
    q = model.amplitude(torch.as_tensor(x)).numpy()
    q /= np.linalg.norm(q)
    hq = h @ q
    rho = np.linalg.norm(hq - (hq @ q) * q)
    print(
        json.dumps(
            dict(
                folder=str(folder),
                case=record["case"],
                online_meV=record["candidate"]["upper"] * 1.0e3,
                exact_meV=1.0e3 * rho,
                online_pass=record["approval_test"],
            )
        )
    )


if __name__ == "__main__":
    for root in sys.argv[1:]:
        for f in sorted(Path(root).rglob("result.json")):
            check(f.parent)
