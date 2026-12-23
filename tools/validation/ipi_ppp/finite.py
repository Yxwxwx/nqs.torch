"""Single frozen rotation. Independent joint-row tests in fixed real coordinates."""

import sys

import torch

from nqs_torch.estimator._product_guard import physical_rows
from tools.validation.ipi_ppp.causal import (
    ROOT,
    ground,
    initial,
    panels,
    protocol,
    save,
    shared_state,
    snapshot,
)
from tools.validation.ipi_ppp.ground_probe import paired, stats


@torch.no_grad()
def run(case, stage):
    assert case == "gs"
    cfg = protocol()
    a = cfg["audit"]
    log, t = initial(cfg, "finite" + stage)
    op, base, _, old, cp = ground(cfg)
    m = shared_state(base, cp)
    if stage == "0":
        m.weight.zero_()
    theta, eta = base.theta.clone(), m.weight.clone()
    root = ROOT / "directions"

    def read(name):
        return torch.load(root / (name + ".pt"), weights_only=True, map_location="cuda")

    src = read("model" + stage)
    torch.testing.assert_close(src["theta"], theta)
    torch.testing.assert_close(src["weight"], eta)
    idx = src["idx"]
    n = len(idx)
    seed = a["test"] + 60000 + int(stage)
    log.update(seed=seed)
    x, lp = panels(old, seed).joint()
    w = (-lp / 2).exp()

    def values(delta):
        base.theta.copy_(theta)
        base.theta[idx] += delta[:n]
        m.weight.copy_(eta + delta[n:])
        q, h = physical_rows(op, m, x, 1.0, 512)
        return q * w, h * w

    def energy(q, h):
        return paired(q * h, q.square())

    zero = theta.new_zeros(n + len(eta))
    q, h = values(zero)
    e = energy(q, h)
    ratio = a["difference_radius"] / a["radius"]
    arrays = {}
    for block in ["old", "charge", "joint"]:
        sample = read(f"d{stage}-{block}")
        for j, key in enumerate(["force", "AA", "BA", "PA", "AP"]):
            direction = zero.clone()
            direction[sample["idx"]] = sample["calibrated"][j]
            q1, h1 = values(ratio * direction)
            q2, h2 = values(-ratio * direction)
            dq, dh = (q1 - q2) / (2 * ratio), (h1 - h2) / (2 * ratio)
            slope = 2 * paired(dq * (h - e[0] * q), q.square())
            raw = (energy(q1, h1) - energy(q2, h2)) / (2 * ratio)
            tangent = energy(q + dq, h + dh) - e
            z, v = values(direction)
            actual = energy(z, v) - e
            rec = dict(
                block=block,
                key=key,
                vmc=stats(slope),
                difference=stats(raw),
                linear_ray=stats(tangent),
                finite=stats(actual),
                fit=float((z / z.norm() - (q + dq) / (q + dq).norm()).norm()),
                radius=float((dq - q * (dq @ q / q.square().sum())).norm() / q.norm()),
            )
            arrays[block + key] = torch.stack([slope, raw, tangent, actual])
            log["events"].append(rec)
            print(rec, flush=True)
            save(log, t)
    log["hash"] = snapshot("groups.pt", arrays=arrays, x=x, lp=lp)
    save(log, t)


if __name__ == "__main__":
    run(*sys.argv[1:])
