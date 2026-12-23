"""A bounded adaptive continuation. The companion charts represent one physical ket."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn

from nqs_torch.driver import ProductPolicy, VibronicPath
from nqs_torch.driver._product_transport import Rejected, _advance
from nqs_torch.estimator._product_guard import observe, weighted_distance
from nqs_torch.optimizer import IPISolver
from nqs_torch.sampler.vibronic import ProductPanels
from tools.validation.ipi_phase6.seal import digest
from tools.validation.ipi_ppp.continuation import latest
from tools.validation.ipi_ppp.retained import generate
from tools.validation.ipi_ppp.shared import evaluate
from tools.validation.ipi_ppp.trial import clock


class WithHeads(nn.Module):
    """Frozen residual factors with trainable coefficients alongside the full base model."""

    real_amplitudes = True
    amplitude_supports_row_scale = True
    anchor_tangent = True
    linear = False
    anchor: torch.Tensor
    left_map: torch.Tensor
    right_map: torch.Tensor
    share_features = False

    def __init__(self, model, left, right):
        super().__init__()
        self.model = model
        self.n_electronic = model.n_electronic
        self.register_buffer("anchor", model.theta.detach().clone())
        self.register_buffer("left_map", left)
        self.register_buffer("right_map", right)
        self.size = len(self.anchor)
        self.theta = nn.Parameter(torch.cat((self.anchor, self.anchor.new_zeros(left.shape[1]))))
        # Consume the private checkpoint. Only the joint readout is trainable.
        del model.theta
        model.register_buffer("theta", self.anchor.clone())

    def head(self, x, left):
        return self.model._columns(x, left, self.anchor) @ (
            self.left_map if left else self.right_map
        )

    @property
    def profiles(self):
        return self.model.profiles

    def _columns(self, x, left, t):
        if self.share_features:
            return evaluate(self, x, left, t)
        u = self.model._columns(x, left, t[: self.size])
        v = self.head(x, left)
        return torch.cat((u, v if left else v * t[self.size :]), 1)

    def factor_values(self, d, y):
        def el(x):
            return self._columns(x, True, self.theta)

        def vib(x):
            return self._columns(x, False, self.theta)

        return el(d), vib(y), el, vib

    def amplitude(self, x, theta=None, *, log_scale=0.0):
        t = self.theta if theta is None else theta
        i = self.n_electronic
        return (self._columns(x[:, :i], True, t) * self._columns(x[:, i:], False, t)).sum(
            1
        ) * torch.exp(-torch.as_tensor(log_scale, device=x.device, dtype=t.dtype))

    def forward(self, x):
        return self.amplitude(x).to(torch.complex128).log()

    def chart(self, indices=None):
        if indices is None:
            indices = torch.arange(len(self.theta), device=self.theta.device)
        # Base chart constructors snapshot the live readout. Restore the frozen template.
        held = self.model.theta.detach().clone()
        try:
            self.model.theta.copy_(self.theta[: self.size].detach())
            base = self.model.chart(indices[indices < self.size])
        finally:
            self.model.theta.copy_(held)
        return ExtendedChart(self, base, indices)


class ExtendedChart:
    def __init__(self, m, base, indices):
        self.m, self.base, self.indices = m, base, indices
        self.theta = m.theta.detach().clone()
        k = base.mix.shape[0]
        aux = self.theta[m.size :]
        self.mix = aux.new_zeros(k + len(aux), len(indices) + 1)
        self.mix[:k, 0] = base.mix[:, 0]
        self.mix[:k, 1:][:, indices < m.size] = base.mix[:, 1:]
        self.mix[k:, 0] = aux
        self.mix[k:, 1:] = (
            torch.arange(m.size, len(m.theta), device=indices.device)[:, None] == indices
        )

    def left(self, x):
        if self.m.share_features:
            return evaluate(self.m, x, True, self.theta, self)
        return torch.cat((self.base.left(x), self.m.head(x, True)), 1)

    def right(self, x):
        if self.m.share_features:
            return evaluate(self.m, x, False, self.theta, self)
        return torch.cat((self.base.right(x), self.m.head(x, False)), 1)

    def __call__(self, x):
        i = self.m.n_electronic
        return (self.left(x[:, :i]) * self.right(x[:, i:])) @ self.mix


def resume(base, origin, parent, seen=()):
    if parent in seen or not parent.isdecimal():
        raise ValueError("invalid checkpoint lineage")
    folder = Path("runs/ipi_ppp_repair/validation") / parent
    log = json.loads((folder / "log.json").read_bytes())
    generation = 1
    if "sha" in log["origin"]:
        base, prior, origin = resume(base, origin, log["origin"]["parent"], (*seen, parent))
        generation += prior["generation"]
    assert log["job"] == parent and log["origin"] == origin
    ev = log["events"][-1]
    path = folder / f"step{len(log['events']) - 1}.pt"
    before = folder / "before.pt"
    assert ev["checkpoint"] == digest(path) and log["initial"] == digest(before)
    accepted = [x["trial"] for x in log["events"] if x["accepted"]]
    if not accepted or log["end"] != accepted[-1]:
        raise ValueError("no accepted transport endpoint")
    state = torch.load(path, map_location=base.theta.device, weights_only=True)
    state["generation"] = generation
    init = torch.load(before, map_location=base.theta.device, weights_only=True)
    if log.get("arm") == "fixed":
        m = base
        torch.testing.assert_close(m.left_map, init["left"])
        torch.testing.assert_close(m.right_map, init["right"])
    else:
        m = WithHeads(base, init["left"], init["right"])
    torch.testing.assert_close(m.theta, init["theta"])
    m.theta.copy_(state["theta"])
    assert state["seed"] == log["seed"]
    assert state["cursor"] == ev["next_cursor"] and state["tau"] == log["end"]
    return (
        m,
        state,
        dict(parent=parent, tau=state["tau"], delta=state["delta"], sha=ev["checkpoint"]),
    )


@torch.no_grad()
def main(case, parent=None, arm="refresh", implementation="recursive"):
    if implementation not in ("recursive", "shared"):
        raise ValueError("unknown evaluation strategy")
    if implementation == "shared":
        torch.use_deterministic_algorithms(True)
    t = clock()
    cfg, op, base, _, old, _, origin = latest(case)
    key = 757300000 + 10000 * int(case == "opt")
    cursor = generation = 0
    if parent is not None:
        base, state, origin = resume(base, origin, parent)
        key, cursor = state["seed"], state["cursor"]
        generation = state["generation"]
    stream = key + 100000 * generation
    tau = origin["tau"]
    p = ProductPanels(old.electronic, old.vibration, old.count, key)
    p.cursor = cursor
    sign = -1 if base.profiles.new.feats.ref.frame.frame.optical else 1
    trial = min(1.0, tau + origin["delta"]) if parent else tau
    x = p.joint()[0][:256]
    old_amp = base.amplitude(x)
    record = {}
    if arm == "refresh":
        if isinstance(base, WithHeads) and isinstance(base.model, WithHeads):
            raise ValueError("two generations already retained, use the fixed chart")
        bank, _, record = generate(op, base, p, trial, stream + 80000, sign, width=2)
        m = WithHeads(base, bank.coef, bank.vib)
    elif arm == "fixed" and parent:
        m = base
    else:
        raise ValueError("invalid lift arm")
    m.share_features = implementation == "shared"
    torch.testing.assert_close(m.amplitude(x), old_amp)
    direction = torch.randn(
        m.theta.shape,
        device=x.device,
        dtype=m.theta.dtype,
        generator=torch.Generator(device=x.device).manual_seed(key + 80010),
    )
    jac = m.chart()(x)
    torch.testing.assert_close(jac[:, 0], m.amplitude(x))
    diff = (
        m.amplitude(x, m.theta + 1.0e-6 * direction) - m.amplitude(x, m.theta - 1.0e-6 * direction)
    ) / (2.0e-6)
    torch.testing.assert_close(jac[:, 1:] @ direction, diff, atol=1.0e-12, rtol=1.0e-5)
    path = Path("out/before.pt")
    torch.save(dict(theta=m.theta.detach(), left=m.left_map, right=m.right_map), path)
    drv = VibronicPath(op).driver(m, p, solver=IPISolver(rcond=cfg["gram_rtol"]))
    drv._validate_pair()
    policy = ProductPolicy(0.004, backend="pools", width=None)
    data: dict[str, Any] = dict(
        job=os.environ["SLURM_JOB_ID"],
        origin=origin,
        initial=digest(path),
        seed=key,
        pilot=record,
        arm=arm,
        implementation=implementation,
        stream=stream,
        events=[],
    )

    def save():
        data.update(elapsed=clock() - t, peak=torch.cuda.max_memory_allocated(), end=tau)
        Path("out/log.json").write_text(json.dumps(data, allow_nan=False))

    print("ready", origin, record, flush=True)
    save()
    delta = origin["delta"]
    for j in range(3 if parent else 2):
        begin = m.theta.clone()
        old_amp = m.amplitude(x)
        end = min(1.0, tau + delta)
        ev: dict[str, Any] = dict(start=tau, trial=end, cursor=p.cursor, accepted=False, steps=[])
        data["events"].append(ev)

        def leg(z):
            try:
                return _advance(drv, z, policy, ev["steps"], t + 2320)
            finally:
                print(
                    "leg",
                    z,
                    len(ev["steps"]),
                    ev["steps"][-1].get("screen") if ev["steps"] else None,
                    flush=True,
                )
                save()

        try:
            leg(end)
            coarse = m.theta.clone()
            m.theta.copy_(begin)
            leg((tau + end) / 2)
            leg(end)
            dist, _ = weighted_distance(m, coarse, m.theta, p)
            _, ov = weighted_distance(m, begin, m.theta, p)
            ev.update(overlap=ov, distance=dist)
            if not (ov >= 0.9 and dist <= 0.01):
                raise Rejected("coarse_fine_mismatch")
            tau = end
            delta *= 2
            ev["accepted"] = True
        except (ArithmeticError, TimeoutError) as exc:
            ev["reason"] = str(exc)
            m.theta.copy_(begin)
            torch.testing.assert_close(m.amplitude(x), old_amp)
            delta /= 2
        path = Path(f"out/step{j}.pt")
        torch.save(
            dict(theta=m.theta.detach(), tau=tau, cursor=p.cursor, delta=delta, seed=key), path
        )
        ev.update(next_cursor=p.cursor, checkpoint=digest(path), elapsed=clock() - t)
        save()
        if clock() - t > 2100:
            break
    data["independent"] = observe(
        op,
        m,
        tau,
        ProductPanels(old.electronic, old.vibration, 16384, stream + 90000),
        core=base.profiles.new.y,
    )
    save()


if __name__ == "__main__":
    main(*sys.argv[1:])
