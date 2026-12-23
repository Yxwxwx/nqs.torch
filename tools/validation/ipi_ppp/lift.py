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
from tools.validation.ipi_ppp.trial import clock


class WithHeads(nn.Module):
    """Frozen residual factors with trainable coefficients alongside the full base model."""

    real_amplitudes = True
    amplitude_supports_row_scale = True
    anchor_tangent = True
    linear = False
    anchor: torch.Tensor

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

    def factors(self, x, left, t):
        u = self.model._columns(x, left, t[: self.size])
        v = self.head(x, left)
        return torch.cat((u, v if left else v * t[self.size :]), 1)

    def factor_values(self, d, y):
        def el(x):
            return self.factors(x, True, self.theta)

        def vib(x):
            return self.factors(x, False, self.theta)

        return el(d), vib(y), el, vib

    def amplitude(self, x, theta=None, *, log_scale=0.0):
        t = self.theta if theta is None else theta
        i = self.n_electronic
        return (self.factors(x[:, :i], True, t) * self.factors(x[:, i:], False, t)).sum(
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
        return torch.cat((self.base.left(x), self.m.head(x, True)), 1)

    def right(self, x):
        return torch.cat((self.base.right(x), self.m.head(x, False)), 1)

    def __call__(self, x):
        i = self.m.n_electronic
        return (self.left(x[:, :i]) * self.right(x[:, i:])) @ self.mix


@torch.no_grad()
def main(case):
    t = clock()
    cfg, op, base, _, old, _, origin = latest(case)
    tau = origin["tau"]
    key = 757300000 + 10000 * int(case == "opt")
    p = ProductPanels(old.electronic, old.vibration, old.count, key)
    sign = -1 if base.profiles.new.feats.ref.frame.frame.optical else 1
    bank, _, record = generate(op, base, p, tau, key + 80000, sign, width=2)
    m = WithHeads(base, bank.coef, bank.vib)
    x = p.joint()[0][:256]
    torch.testing.assert_close(m.amplitude(x), base.amplitude(x))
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
    torch.save(dict(theta=m.theta.detach(), left=bank.coef, right=bank.vib), path)
    drv = VibronicPath(op).driver(m, p, solver=IPISolver(rcond=cfg["gram_rtol"]))
    drv._validate_pair()
    policy = ProductPolicy(0.004, backend="pools", width=None)
    data: dict[str, Any] = dict(
        job=os.environ["SLURM_JOB_ID"],
        origin=origin,
        initial=digest(path),
        seed=key,
        pilot=record,
        events=[],
    )

    def save():
        data.update(elapsed=clock() - t, peak=torch.cuda.max_memory_allocated(), end=tau)
        Path("out/log.json").write_text(json.dumps(data, allow_nan=False))

    print("ready", origin, record, flush=True)
    save()
    delta = origin["delta"]
    for j in range(2):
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
        ProductPanels(old.electronic, old.vibration, 16384, key + 90000),
        core=base.profiles.new.y,
    )
    save()


if __name__ == "__main__":
    main(sys.argv[1])
