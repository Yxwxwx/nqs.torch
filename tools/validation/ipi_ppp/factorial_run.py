"""Matched frozen and bounded optical corrections. Only separate continuation promotes."""

import json
import sys
from typing import Any

import torch

from nqs_torch.estimator._product_guard import _jk, _paired_action
from nqs_torch.gradient._product_fit import retract
from nqs_torch.optimizer import IPISolver
from tools.validation.ipi_ppp.causal import OUT, ROOT, initial, panels, protocol, save, snapshot
from tools.validation.ipi_ppp.factorial import actions, indices, load_parent
from tools.validation.ipi_ppp.recheck import symmetry
from tools.validation.ipi_ppp.trial import clock


def measure(op, m, tau, p, energy):
    (d, le), (y, lv) = p.pools()
    core = m.source.profiles.new.y
    tags = core.sum(1)
    assert (tags <= 2).all() and len(tags) == 1 + op.n + op.n * (op.n + 1) // 2
    labels = torch.nn.functional.one_hot(tags, 3).double()
    out = []
    for i in range(0, len(d), 512):
        sl = slice(i, i + 512)
        q, h = _paired_action(op, m, d[sl], y[sl], tau, core=core)
        value = h * q if energy is None else (h - energy * q).square()
        tail = torch.where(y[sl].sum(1) > 2, (-lv[sl]).exp(), 0)
        term = torch.cat((value[:, :-1] @ labels, (tail * value[:, -1])[:, None]), 1)
        norm = q[:, :-1].square().sum(1) + tail * q[:, -1].square()
        out.append(torch.cat((term, norm[:, None]), 1) * (-le[sl, None]).exp())
    return torch.cat(out)


def judge(op, m, tau, p, tag):
    a = measure(op, m, tau, p, None)
    e, se = _jk(a[:, :4].sum(1), a[:, 4], 8)
    b = measure(op, m, tau, p, e)
    r, err = _jk(b[:, :4].sum(1), b[:, 4], 8)
    share = b[:, :4].sum(0) / b[:, 4].sum()
    torch.testing.assert_close(share.sum(), r)

    def ess(x):
        return x.sum(0).square() / x.square().sum(0).clamp_min(1e-250)

    upper = float((r + 3 * err).sqrt())
    mass = b[:, :4].sum(1)
    sha = snapshot(tag + ".pt", a=a, b=b)
    return dict(
        energy=float(e),
        se=float(se),
        rho=float(r.sqrt()),
        upper=upper,
        sha=sha,
        shell=share.tolist(),
        shell_ess=ess(b[:, :4]).tolist(),
        max_share=(b[:, :4].amax(0) / b[:, :4].sum(0).clamp_min(1e-250)).tolist(),
        ess=[float(ess(mass)), float(ess(b[:, 4]))],
        ok=upper <= 0.004 and bool(ess(mass) >= 32 and ess(b[:, 4]) >= 32),
    )


@torch.no_grad()
def run(case, arm):
    assert case == "opt"
    cfg = protocol()
    log, t = initial(cfg, arm)
    config, op, m, old = load_parent(cfg)
    tau = cfg["physics"]["trial"]
    seed = cfg["optical"]["train"]
    start = m.theta.clone()
    ix = indices(m, arm)
    first = json.loads((ROOT / "frozen.json").read_bytes())[arm]
    assert first["indices"] == ix.tolist()
    solver = IPISolver(rcond=config["gram_rtol"])
    log.update(tau=tau, seed=seed, parent=cfg["physics"]["optical_start"], prepare=clock() - t)
    log["precheck"] = symmetry(op, m, panels(old, seed + 5000), tau, -1)
    approved = False
    for i in range(12):
        tick = clock()
        stream = panels(old, seed + 50000 + i * 100)
        jet = m.chart(ix)
        if i == 0:
            target = m.theta.new_tensor(first["coeff"])
            info: dict[str, Any] = dict(common=3874878, length=first["length"])
        else:
            x, lp = stream.joint()
            q, h = actions(op, jet, x, tau)
            w = (-lp).exp() / len(x)
            sol = solver.solve_moments(q.T @ (q * w[:, None]), q.T @ (h * w[:, None]))
            target = sol.target()
            info = dict(
                length=float(sol.coefficients.norm()),
                rank=len(sol.coefficients),
                skew=float(sol.skew),
                defect=float(sol.defect),
            )
        info["solve"] = clock() - tick
        fit, size = retract(m, jet, target, stream.joint(), stream.joint())
        info.update(fit=fit, distance=size, fit_seconds=clock() - tick - info["solve"], step=i + 1)
        log["events"].append(info)
        if not (fit <= 0.1 and torch.isfinite(m.theta).all()):
            log["reason"] = "retraction_limited"
            break
        path = f"candidate{i + 1}.pt"
        info["sha"] = snapshot(path, theta=m.theta, coeff=target, ix=ix, tau=tau)
        m.theta.copy_(torch.load(OUT / path, map_location="cuda", weights_only=True)["theta"])
        # Screen unmodified IID rows first. Conditional measurements never select an iterate.
        from nqs_torch.estimator._product_guard import observe

        obs = observe(op, m, tau, stream)
        info["screen"] = obs
        if obs["upper"] <= 0.004 and min(obs["norm_ess"], obs["residual_ess"]) >= 32:
            final = observe(op, m, tau, stream)
            info["approval"] = final
            from nqs_torch.estimator._product_guard import weighted_distance

            _, ov = weighted_distance(m, start, m.theta, stream)
            info["overlap"] = ov
            approved = (
                final["upper"] <= 0.004
                and min(final["norm_ess"], final["residual_ess"]) >= 32
                and ov >= 0.9
            )
        info["seconds"] = clock() - tick
        print(i + 1, fit, obs["rho"], obs["upper"], approved, flush=True)
        save(log, t)
        if approved:
            break
    log["coarse_only"] = approved
    log["train_seconds"] = clock() - t
    for i in sorted({1, 2, len(log["events"])}):
        if i > len(log["events"]) or "sha" not in log["events"][i - 1]:
            continue
        m.theta.copy_(
            torch.load(OUT / f"candidate{i}.pt", weights_only=True, map_location="cuda")["theta"]
        )
        rec = judge(op, m, tau, panels(old, cfg["optical"]["held"] + i * 100), f"eval{i}")
        rec.update(step=i)
        log["held"].append(rec)
        print("held", i, rec, flush=True)
        save(log, t)
    log["symmetry"] = symmetry(op, m, panels(old, seed + 6000), tau, -1)
    m.theta.copy_(start)
    log["restored"] = snapshot("restored.pt", theta=m.theta, tau=log["parent"])
    save(log, t)


if __name__ == "__main__":
    run(*sys.argv[1:])
