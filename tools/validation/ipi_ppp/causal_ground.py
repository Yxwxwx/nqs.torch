"""Predeclared direct energy-SR controls with the same panel streams and radius."""

import json
import sys

import torch

from nqs_torch.models._vibronic_layers import MirrorCharge
from tools.validation.ipi_phase6.seal import digest
from tools.validation.ipi_ppp.causal import (
    OUT,
    ROOT,
    draws,
    evaluate,
    ground,
    initial,
    panels,
    protocol,
    save,
    shared_state,
    snapshot,
)
from tools.validation.ipi_ppp.causal_forms import centered, moments, whiten
from tools.validation.ipi_ppp.recheck import symmetry
from tools.validation.ipi_ppp.trial import clock


@torch.no_grad()
def run(case, arm, start="0", which="train", stop="6"):
    assert case == "gs"
    cfg = protocol()
    p = cfg["ground"]
    log, t = initial(cfg, arm)
    op, base, core, old, cp = ground(cfg)
    m = shared_state(base, cp)
    if start == "0":
        m.weight.zero_()

    idx = torch.arange(len(base.theta), device=base.theta.device)
    n = len(idx)
    seed = p[which]
    sampler = panels(old, seed)
    if start == "6" and which == "train":
        sampler.cursor = cp["cursor"]
    if start.isdecimal() and len(start) > 2:
        folder = ROOT / start
        prior = json.loads((folder / "log.json").read_bytes())
        path = folder / f"step{len(prior['events'])}.pt"
        assert digest(path) == prior["events"][-1]["sha"] and seed == prior["seed"]
        cp = torch.load(path, map_location="cuda", weights_only=True)
        base.theta.copy_(cp["theta"])
        m.weight.copy_(cp["weight"])
        sampler.cursor = cp["cursor"]
        log.update(parent_job=start, input=digest(path))
    initial_step = sampler.cursor // 2
    parent = base.theta.detach().clone(), m.weight.clone()
    log.update(seed=seed, start=start, initial_step=initial_step)
    proj = torch.eye(n + op.n, device=idx.device, dtype=base.theta.dtype)
    feature = None
    if arm == "G0":
        proj = proj[:, :n]
    elif arm == "G1":
        raw = moments(op, m, idx, panels(old, p["pilot"]).pools(), core=core)
        s, _, _ = centered(raw["gram"], raw["h"])
        _, u = torch.linalg.eigh(s[:n, :n])
        proj = proj[:, :n] @ u[:, -29:]
    elif arm == "placebo":
        mirror = MirrorCharge(op.n, device=idx.device)
        draw = torch.randn(
            (len(mirror.weight), 29),
            generator=torch.Generator(device=idx.device).manual_seed(p["random_basis"]),
            dtype=base.theta.dtype,
            device=idx.device,
        )
        z = mirror.features(panels(old, p["pilot"]).pools()[0][0]) @ draw
        basis = draw / z.std(0)

        def random_features(d):
            return torch.nn.functional.pad(mirror.features(d) @ basis, (0, 1))

        m.features = random_features
        proj = proj[:, n:-1]
    elif arm == "G2":
        proj = proj[:, n:]
    elif arm != "G3":
        raise ValueError(arm)
    log["proj"] = snapshot("projection.pt", proj=proj)
    log["prepare"] = clock() - t
    for i in range(int(stop) - initial_step if start.isdigit() and len(start) > 2 else 6):
        tick = clock()
        raw = moments(op, m, idx, sampler.pools(), core=core, feature=feature)
        s, g, e = centered(raw["gram"], raw["h"])
        frame, eig = whiten(proj.T @ s @ proj)
        frame = proj @ frame
        v = frame.T @ g / 2
        delta = -(frame @ v) * 0.15 / v.norm().clamp_min(0.15 * 4 * op.t)
        if not (raw["ess"] >= 32 and torch.isfinite(delta).all() and v.norm() > 0):
            log.update(reason="unresolved", rejected=i + 1)
            break
        base.theta.add_(delta[:n])
        m.weight.add_(delta[n:])
        key = snapshot(
            f"step{i + 1}.pt",
            theta=base.theta,
            weight=m.weight,
            cursor=sampler.cursor,
            gradient=g,
            metric=s,
            delta=delta,
            eig=eig,
        )
        rec = dict(
            sha=key,
            step=i + 1,
            rank=len(v),
            energy=float(e),
            ess=float(raw["ess"]),
            radius=float((delta @ s @ delta).sqrt()),
            base=float(delta[:n].norm()),
            charge=float(delta[n:].norm()),
            seconds=clock() - tick,
        )
        print(rec, flush=True)
        log["events"].append(rec)
        save(log, t)
    log["train_seconds"] = clock() - t
    log["symmetry"] = symmetry(op, m, panels(old, seed + 30000), 1.0, 1)
    final = base.theta.clone(), m.weight.clone()
    streams = [draws(old, seed + k) for k in (10000, 20000)]
    baseline = None
    checkpoints = [(0, parent)]
    for step in (12, 24, 48, 96, 192):
        k = step - initial_step
        if 0 < k < len(log["events"]):
            path = OUT / f"step{k}.pt"
            assert digest(path) == log["events"][k - 1]["sha"]
            state = torch.load(path, map_location="cuda", weights_only=True)
            checkpoints.append((k, (state["theta"], state["weight"])))
    checkpoints.append((len(log["events"]), final))
    for step, weights in checkpoints:
        base.theta.copy_(weights[0])
        m.weight.copy_(weights[1])
        rec, pair = evaluate(op, m, core, streams, step, baseline)
        if baseline is None:
            baseline = pair
        rec["absolute"] = initial_step + step
        print(rec, flush=True)
        log["held"].append(rec)
        print(rec, flush=True)
        save(log, t)


if __name__ == "__main__":
    run(*sys.argv[1:])
