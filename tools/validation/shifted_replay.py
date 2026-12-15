"""Verify and reload a sealed IID ST checkpoint without reading labels or enumerating states."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from _shifted_steps import ObservedShift, RefinedMinSR
from _spectral import digest, load, prepared
from _st_paired import compressed, draw, frozen_guide, proposal_record
from _st_training import ConfirmedSGD, fingerprint
from shifted_molecules import model

from nqs_torch.checkpoint import load_checkpoint
from nqs_torch.driver import ExcitedVMC
from nqs_torch.objective import ShiftedTarget
from nqs_torch.sampler import GuidedMixture
from nqs_torch.vqs import MultiState


def restore(manifest: Path, folder: Path, seal: Path, index: int):
    """Restore the last driver, its fixed batch and the controller counters for diagnosis.

    A driver step alone is not a continuation. New attempts must advance the external
    attempt index and replace the fixed batch. Do not resume a sealed benchmark.
    """
    frozen = json.loads(seal.read_text())
    cfg = load(manifest, frozen["manifest"])
    path = folder / str(index)
    r = load(path / "trained.json", frozen["runs"][str(index)])
    if r["manifest"] != frozen["manifest"] or r["arm"] not in {
        "D0",
        "D1",
        "D2",
        "D3",
        "D4",
        "D0_fit",
    }:
        raise ValueError("expected a sealed ST endpoint")
    ctrl = load(path / "controller.json", r["extra"]["controller.json"])
    chk = path / "last.chk"
    if digest(chk) != r["extra"]["last.chk"] or digest(path / "events.jsonl") != r["events"]:
        raise ValueError("changed checkpoint or trajectory")
    events = [json.loads(line) for line in (path / "events.jsonl").read_text().splitlines()]
    if not events or len(events) != ctrl["attempt"] or events[-1]["attempt"] != len(events):
        raise ValueError("missing attempts")
    last = events[-1]
    _, h, info = prepared(Path(cfg["inputs"]) / r["case"], cfg["manifest"], (1 << 63) - 1)
    guide = frozen_guide(path, h.space, cfg, r["extra"], stream="T")
    if info["integrals"] != r["integrals"] or guide.fingerprint() != r["guide"]:
        raise ValueError("integrals or sampling protocol changed")
    cfg.update(integrals=r["integrals"], root=r["k"])
    seed = r["seed"]
    omega = ctrl["omega"]
    identity = hashlib.sha256(
        json.dumps([cfg, seed, r["arm"], guide.fingerprint(), omega], sort_keys=True).encode()
    ).hexdigest()
    if (
        identity != ctrl["identity"]
        or any(ctrl[k] != r[k] for k in ("epoch", "seed", "shifts", "recovered"))
        or r["final_omega"] != omega
    ):
        raise ValueError("incompatible controller")
    head = model(h, seed, cfg["width"])
    state = MultiState(
        h.space,
        model=head,
        sampling=GuidedMixture(mode="importance", guide=guide),
        n_samples=last["T"],
        seed=seed,
        memory=None,
    )
    batch = draw(guide, last["T"], seed, last["epoch"], last["attempt"], "T")
    if (
        "draw" in last
        and last["draw"]["draw_sha"]
        != proposal_record(batch, seed, last["epoch"], last["attempt"], "T")["draw_sha"]
    ):
        raise ValueError("changed training measure")
    state.set_fixed_batch(compressed(batch)[0])
    obj = ObservedShift(ShiftedTarget(omega))
    opt = ConfirmedSGD(h, state, obj, ctrl["base"], guide, seed, cfg, ("adaptive", cfg["T"], 1, 2))
    if cfg.get("proposals"):
        opt.confirmations = [
            frozen_guide(path, h.space, cfg, r["extra"], stream=b) for b in ("B1", "B2")
        ]
    driver = ExcitedVMC(
        h, state=state, objective=obj, optimizer=opt, preconditioner=RefinedMinSR(cfg["ridge"])
    )
    load_checkpoint(driver, chk, fingerprint=identity)
    opt.epoch = ctrl["epoch"]
    opt.cap = ctrl["cap"]
    if driver.iteration != r["accepted"] or fingerprint(head) != last.get(
        "restored", last["after"]
    ):
        raise ValueError("inconsistent replay")
    return driver, ctrl
