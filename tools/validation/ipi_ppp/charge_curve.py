"""Continue the archived energy-only trajectory. Never pick a training minimum."""

import json
import sys

import torch

from nqs_torch.estimator._product_guard import _core_moments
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
from tools.validation.ipi_ppp.ground_charge import direction
from tools.validation.ipi_ppp.recheck import symmetry
from tools.validation.ipi_ppp.trial import clock


@torch.no_grad()
def run(case):
    assert case == "gs"
    cfg = protocol()
    log, t = initial(cfg, "G2")
    op, base, core, old, cp = ground(cfg)
    m = shared_state(base, cp)
    p = panels(old, cp["seed"])
    p.cursor = cp["cursor"]
    log.update(seed=p.seed, first_cursor=p.cursor)
    log["checkpoints"] = {}
    last = cp["weight"]
    for i in range(6, 97):
        if i > 6:
            start = clock()
            pools = p.pools()
            a, b = _core_moments(op, m, 1.0, pools, core, None, 512)
            try:
                delta, rec = direction(m.features(pools[0][0]), a, b, 4 * op.t)
                if not torch.isfinite(m.weight + delta).all() or delta.norm() == 0:
                    raise ArithmeticError("invalid step")
            except ArithmeticError as ex:
                log.update(reason=str(ex), failed=i)
                log["last_valid"] = snapshot(
                    "last.pt", weight=m.weight.detach(), cursor=p.cursor, seed=p.seed, step=i - 1
                )
                save(log, t)
                break
            m.weight.add_(delta)
            rec.update(step=i, cursor=p.cursor, seconds=clock() - start, weight=m.weight.tolist())
            log["events"].append(rec)
            save(log, t)
        if i in cfg["ground"]["checks"]:
            last = m.weight.detach().clone()
            key = f"c{i}.pt"
            sha = snapshot(key, weight=last, cursor=p.cursor, seed=p.seed, step=i)
            log["checkpoints"][i] = sha
            print(i, sha, clock() - t, flush=True)
            save(log, t)
    log["train_seconds"] = clock() - t
    save(log, t)
    streams = [draws(old, cp["seed"] + k) for k in (10000, 20000)]
    m.weight.zero_()
    obs, baseline = evaluate(op, m, core, streams, 0)
    log["held"].append(obs)
    ref = json.loads((ROOT / "inputs/3874532/log.json").read_bytes())
    for i in log["checkpoints"]:
        state = torch.load(OUT / f"c{i}.pt", map_location="cuda", weights_only=True)
        m.weight.copy_(state["weight"])
        obs, _ = evaluate(op, m, core, streams, i, baseline)
        if i == 6:
            for key in ["delta", "energy", "rho"]:
                torch.testing.assert_close(obs[key], ref["held"][1][key], rtol=1e-10, atol=1e-12)
        log["held"].append(obs)
        print(obs, flush=True)
        save(log, t)
    m.weight.copy_(last)
    log["symmetry"] = symmetry(op, m, panels(old, cp["seed"] + 90000), 1.0, 1)
    save(log, t)


if __name__ == "__main__":
    run(sys.argv[1])
