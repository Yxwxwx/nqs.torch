"""Blind resampling of frozen first-step candidates. No updates or new selection."""

import argparse
import json
from pathlib import Path

import torch

from nqs_torch.estimator._product_guard import observe
from nqs_torch.sampler.vibronic import ProductPanels, stencil_guide

from .banks import prepare
from .systems import operator


def test(folder, device, reps):
    meta = json.loads((folder / "result.json").read_text())
    family, n, levels, target = meta["case"]
    op = operator(family, n, levels, target, device)
    model, eguide, old = prepare(op, target, meta["m"], 104101)
    model.load_state_dict(
        torch.load(folder / "candidate.pt", map_location=device, weights_only=True)["state"]
    )
    guide = stencil_guide(model.vibration.products, total=getattr(op, "total", None))
    for count in [512, 2048, 8192]:
        for method, law in [("old", old), ("stencil", guide)]:
            panels = ProductPanels(eguide, law, count, 102171)
            for rep in range(reps):
                info = observe(op, model, meta["tau_trial"], panels, chunk=512)
                print(
                    json.dumps(
                        dict(case=meta["case"], method=method, count=count, rep=rep, **info)
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--reps", type=int, default=16)
    a = parser.parse_args()
    test(a.folder, a.device, a.reps)
