"""Bounded full-chart continuation of the last accepted synchronous branches."""

import json
import os
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import torch

from nqs_torch.driver import ProductPolicy, VibronicPath
from nqs_torch.driver._product_transport import Rejected, _advance
from nqs_torch.estimator._product_guard import observe, weighted_distance
from nqs_torch.optimizer import IPISolver
from nqs_torch.sampler.vibronic import ProductPanels
from tools.validation.ipi_phase6.seal import digest
from tools.validation.ipi_ppp.trial import clock


class Modulated:
    def __init__(self, ref):
        self.ref = ref
        self.frame = ref.frame
        self.pairs = self.frame.pairs
        self.sign = torch.cat([self.frame.sign, self.frame.sign.new_ones(len(ref.i))])

    def __call__(self, x):
        v = self.frame(x)
        z = (x.unflatten(1, (2, -1)).sum(1) - 1).double()
        i, j = self.ref.i, self.ref.j
        gain = z[:, i] * z[:, j] + z[:, -1 - i] * z[:, -1 - j]
        return torch.cat((v, self.ref.carrier(x, v)[:, None] * gain), 1)


def read(folder, name):
    seal = json.loads((folder / "seal.json").read_bytes())
    path = folder / name
    assert seal[name] == digest(path)
    if path.suffix == ".pt":
        return torch.load(path, weights_only=True, map_location="cuda")
    return json.loads(path.read_bytes())


def latest(case):
    root = Path("runs/ipi_ppp_repair")
    sys.path.insert(0, str((root / "legacy").resolve()))
    load = import_module("restart").load
    rebind = import_module("restart").rebind
    probes = import_module("restart").probes
    Extended = import_module("interval").Extended
    extend = import_module("interval").extend
    Profiles = import_module("profiles").Profiles
    Vacuum = import_module("vacuum").Vacuum

    parent = "3869142" if case == "gs" else "3869793"
    folder = root / "late" / parent
    log = read(folder, "log.json")
    cp = read(folder, "conditioned.pt")
    row = log["arms"]["conditioned"]
    assert row["approved"] and row["distance"] <= 0.01 and row["overlap"] >= 0.90
    cfg, _, op, m, guide, p = load(Path("snapshot"), log["source"], "cuda")
    ref = Vacuum(m, op.n)
    assert torch.equal(cp["i"], ref.i) and torch.equal(cp["j"], ref.j)
    ref.weights, ref.source_theta = cp["weights"], cp["source_theta"]
    bank = Modulated(ref)
    y = m.profiles.new.y
    a, b, c = cp["beta"].chunk(3, 1)
    m.profiles = Extended(Profiles(bank, y, a), Profiles(bank, y, b))
    m.theta.copy_(cp["base"][:-3])
    x = probes(m, guide, op.n, 750001001, "cuda")
    extend(m, Profiles(bank, y, c), x)
    m.theta.copy_(cp["theta"])
    before = m.amplitude(x)
    theta = m.theta.detach()
    w = theta[m.offset :].view(3, 3)
    scale = w.norm(dim=0)
    coeff = w / torch.where(scale > 0, scale, 1.0)
    combined = (cp["beta"].unflatten(1, (3, -1)) * coeff[:, y.sum(1)]).sum(1)
    m.profiles = m.profiles.p
    m.theta = torch.nn.Parameter(cp["base"][:-3].clone())
    rebind(
        m,
        torch.cat((combined, torch.zeros_like(combined)), 1),
        torch.cat((theta[: m.offset], scale, torch.zeros_like(scale))),
    )
    torch.testing.assert_close(m.amplitude(x), before, rtol=1e-9, atol=1e-15)
    tau, delta = log["end"], 2 * (log["end"] - log["start"])
    energy = row["steps"][-1]["approval"]["energy"]
    if case == "gs":
        cp = read(folder.parent, "state.pt")
        summary = read(folder.parent, "summary.json")
        assert summary["tau"] == cp["tau"] and summary["checkpoint"] == row["digest"]
        rebind(m, cp["beta"], cp["theta"])
        tau, delta, energy = cp["tau"], cp["delta"], cp["energy"]
        parent = "3869568"
    origin: dict[str, Any] = dict(tau=tau, delta=delta, energy=energy, parent=parent)

    return cfg, op, m, guide, p, bank, origin


def refresh(op, m, guide, bank, tau, energy, key):
    Profiles = import_module("profiles").Profiles
    build = import_module("selected").build
    sample = import_module("vacuum").sample

    def draw(n, seed):
        return guide.draw(n, torch.Generator(device="cuda").manual_seed(seed))

    proposed, diag = build(op, m, draw(16384, key), guide, tau, energy)
    d = draw(65536, key + 1)
    frame = bank.ref
    c, diag["vacuum"] = sample(op, m, frame, guide, d, tau, energy)
    coeff = c[:, 1]
    norm = coeff.new_zeros(())
    for z in d.split(512):
        norm += (-guide.log_prob(z)).exp() @ (frame(z) @ coeff).square()
    coeff /= (norm / len(d)).sqrt()
    v = coeff.new_zeros(len(frame.rev))
    cut = int(frame.take.sum())
    v[frame.take] = coeff[:cut]
    v = (v + frame.sign * v[frame.rev]) / 2
    alpha = torch.cat((v, coeff[cut : frame.width], coeff.new_zeros(op.n**2), coeff[frame.width :]))
    out = torch.nn.functional.pad(proposed.coef, (0, 0, 0, len(alpha) - len(proposed.coef)))
    out[:, 0] = alpha
    torch.testing.assert_close(bank(d[:128]) @ alpha, frame(d[:128]) @ coeff, atol=1e-14, rtol=1e-8)
    return Profiles(bank, proposed.y, out), diag


@torch.no_grad()
def main(case, seed="750300000"):
    t = clock()
    cfg, op, m, guide, old, bank, origin = latest(case)
    compress = import_module("restart").compress
    probes = import_module("restart").probes
    rebind = import_module("restart").rebind

    key = int(seed) + 10000 * int(case == "opt")
    p = ProductPanels(old.electronic, old.vibration, old.count, key)
    check = probes(m, guide, op.n, key + 20000, "cuda")
    drv = VibronicPath(op).driver(m, p, solver=IPISolver(rcond=cfg["gram_rtol"]))
    drv._validate_pair()
    policy = ProductPolicy(0.004, backend="pools", width=None)
    tau, delta, energy = origin["tau"], origin["delta"], origin["energy"]
    log: dict[str, Any] = dict(
        case=case, origin=origin, seed=key, job=os.environ["SLURM_JOB_ID"], events=[]
    )

    def seal():
        log.update(peak=torch.cuda.max_memory_allocated(), elapsed=clock() - t, end=tau)
        Path("out/log.json").write_text(json.dumps(log, allow_nan=False))

    def checkpoint(label):
        path = Path("out") / (label + ".pt")
        torch.save(
            dict(
                theta=m.theta.detach(),
                beta=m.profiles.beta,
                tau=tau,
                delta=delta,
                energy=energy,
                cursor=p.cursor,
                seed=key,
            ),
            path,
        )
        return digest(path)

    log["initial"] = checkpoint("start")
    log["initial_check"] = observe(op, m, tau, p, core=m.profiles.new.y)
    print(origin, log["initial_check"], flush=True)
    seal()
    for i in range(3):
        if clock() > t + 2080 or tau >= 1:
            break
        before, oldtheta, oldbeta = m.amplitude(check), m.theta.clone(), m.profiles.beta.clone()
        end = min(1.0, tau + delta)
        event: dict[str, Any] = dict(
            start=tau, trial=end, cursor=p.cursor, steps=[], accepted=False
        )
        log["events"].append(event)
        try:
            proposed, event["fit"] = refresh(op, m, guide, bank, tau, energy, key + 40000 + 10 * i)
            event["compression"] = compress(m, proposed, check)
            base = m.theta.clone()

            def leg(x):
                try:
                    return _advance(drv, x, policy, event["steps"], t + 2360)
                finally:
                    seal()

            leg(end)
            coarse = m.theta.clone()
            m.theta.copy_(base)
            leg((tau + end) / 2)
            final = leg(end)
            dist, _ = weighted_distance(m, coarse, m.theta, p)
            _, ov = weighted_distance(m, base, m.theta, p)
            event.update(distance=dist, overlap=ov)
            if not (dist <= 0.01 and ov >= 0.9):
                raise Rejected("transport_limited")
            tau, energy = end, final["energy"]
            delta = min(0.125, delta * 2)
            event.update(accepted=True)
        except (ArithmeticError, TimeoutError) as exc:
            event.update(reason=str(exc))
            rebind(m, oldbeta, oldtheta)
            torch.testing.assert_close(m.amplitude(check), before, rtol=1e-9, atol=1e-15)
            delta /= 2
        event.update(checkpoint=checkpoint(f"step{i}"), next_cursor=p.cursor, elapsed=clock() - t)
        print(tau, event["accepted"], event.get("reason"), len(event["steps"]), flush=True)
        seal()
    log["independent"] = observe(
        op,
        m,
        tau,
        ProductPanels(old.electronic, old.vibration, 16384, key + 80000),
        core=m.profiles.new.y,
    )
    seal()


if __name__ == "__main__":
    main(*sys.argv[1:])
