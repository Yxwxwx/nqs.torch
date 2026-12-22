"""Read sealed development states that carry a pilot-conditioned response bank."""

import json

import numpy as np
import torch

from .banks import prepare
from .ledger import read, require, trajectory
from .oscillator_frame import OscillatorFrame
from .seal import verify
from .surface_judge import replay
from .systems import operator


@torch.no_grad()
def restore(folder):
    cfg = read(folder / "config.json")
    if (
        "frame" not in cfg
        and not cfg.get("cross")
        and not cfg.get("coulomb")
        and not cfg.get("linked")
        and not cfg.get("dressed")
    ):
        return replay(folder)
    seal = verify(folder)
    summary = read(folder / "summary.json")
    times, _, _ = trajectory(folder, cfg, summary)
    op = operator(cfg["family"], cfg["n"], cfg["levels"], cfg["target"], "cpu")
    model, guide, _ = prepare(
        op,
        cfg["target"],
        cfg.get("capacity") or cfg["m"],
        cfg["seed"],
        linear=cfg["linear"],
        response=cfg["response"],
        conditioned=cfg["conditioned"],
    )
    branch = torch.load(folder / "branch.pt", map_location="cpu", weights_only=True)
    data = branch["model"]
    if cfg.get("coulomb"):
        from .coulomb import with_coulomb

        with_coulomb(model, op)
    if cfg.get("charge_products"):
        from .coulomb import add_charge_products

        add_charge_products(model, op)
    if cfg.get("linked"):
        from .linked import add_linked

        add_linked(model, op)
    if cfg.get("dressed"):
        from .dressed import add_dressing

        add_dressing(model, op)
    if cfg.get("mixed_response"):
        from .mixed_response import attach

        attach(model, op, data["electronic.transform"])
    if cfg.get("cross"):
        from .cross import CrossState

        model = CrossState(model, guide, cfg["count"], cfg["seed"] + 47111)
    if "frame" in cfg:
        # Never regenerate the pilot on another device. A degenerate singular
        # subspace need not have the same basis and nonlinear features couple to it.
        bank = data["vibration.products"]
        transform = data["vibration.transform"]
        require(
            transform.shape == (len(bank), len(model.theta)) and transform.isfinite().all(),
            "bad pilot frame",
        )
        model.vibration = OscillatorFrame(model.vibration.features, bank, transform)
    model.load_state_dict(data)
    params = [torch.zeros_like(model.theta)]
    cursor = None
    for line in (folder / "segments.jsonl").read_text().splitlines():
        entry = json.loads(line)
        cursor = entry["next_cursor"]
        if entry["accepted"]:
            params.extend(model.theta.new_tensor(entry[name]) for name in ("midpoint", "params"))
    require(
        len(times) == len(params) and torch.equal(params[-1], model.theta),
        "parameter replay failed",
    )
    require(
        (cursor is None or cursor == branch["cursor"])
        and branch["progress"][0] == times[-1]
        and tuple(branch["progress"][2:4]) == (summary["attempts"], summary["accepted"]),
        "checkpoint drift",
    )
    return cfg, summary, seal, model, np.asarray(times), params
