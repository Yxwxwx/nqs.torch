"""Paired FP64 replay of one complete optical correction with and without shared features."""

import json
import os
import sys
from pathlib import Path
from typing import Any

import torch

from nqs_torch.driver import ProductPolicy, VibronicPath
from nqs_torch.driver._product_transport import Rejected, _advance
from nqs_torch.optimizer import IPISolver
from nqs_torch.sampler.vibronic import ProductPanels
from tools.validation.ipi_ppp.continuation import latest
from tools.validation.ipi_ppp.lift import WithHeads, resume
from tools.validation.ipi_ppp.retained import generate
from tools.validation.ipi_ppp.trial import clock


@torch.no_grad()
def main(case, parent):
    torch.use_deterministic_algorithms(True)
    t = clock()
    cfg, op, base, _, old, _, origin = latest(case)
    base, state, origin = resume(base, origin, parent)
    tau = state["tau"] + state["delta"]
    seed = state["seed"]
    p = ProductPanels(old.electronic, old.vibration, old.count, seed)
    p.cursor = state["cursor"]
    rows = p.joint()[0][:512]
    bank, _, _ = generate(op, base, p, tau, seed + 180000, -1, width=2)
    m = WithHeads(base, bank.coef, bank.vib)
    driver = VibronicPath(op).driver(m, p, solver=IPISolver(rcond=cfg["gram_rtol"]))
    policy = ProductPolicy(0.004, backend="pools", corrections=1)
    theta = m.theta.clone()
    cursor = p.cursor
    report: dict[str, Any] = dict(
        job=os.environ["SLURM_JOB_ID"], origin=origin, tau=tau, seed=seed, cursor=cursor
    )

    def save():
        report["elapsed"] = clock() - t
        Path("out/log.json").write_text(json.dumps(report, allow_nan=False))

    for scale in (0.0, 0.001):
        m.theta.copy_(
            theta
            + scale * torch.sin(torch.arange(len(theta), device=theta.device, dtype=theta.dtype))
        )

        def sample(shared):
            m.share_features = shared
            return (
                m.amplitude(rows),
                m.chart()(rows),
                m.chart(torch.arange(len(theta) - 1, 0, -3, device=theta.device))(rows),
            )

        for ref, actual in zip(sample(False), sample(True), strict=True):
            torch.testing.assert_close(actual, ref, atol=1e-14, rtol=1e-11)
    print("checked both states and charts", flush=True)
    frozen = None
    for shared in (True, False):
        p.cursor = cursor
        m.theta.copy_(theta)
        m.share_features = shared
        events = []
        torch.cuda.reset_peak_memory_stats()
        start = clock()
        reason = None
        try:
            _advance(driver, tau, policy, events, start + 1000)
        except Rejected as error:
            if str(error) != "residual_unresolved":
                raise
            reason = str(error)
        cost = clock() - start
        label = "shared" if shared else "reference"
        report[label] = dict(
            event=events[0],
            reason=reason,
            seconds=cost,
            peak=torch.cuda.max_memory_allocated(),
            cursor=p.cursor,
        )
        print(label, cost, reason, events[0]["screen"], flush=True)
        save()
        if frozen is None:
            frozen = m.theta.clone()
        else:
            report["max_parameter_error"] = float((m.theta - frozen).abs().max())
            save()
            torch.testing.assert_close(m.theta, frozen, atol=1e-12, rtol=1e-10)
            assert report["shared"]["cursor"] == p.cursor and report["shared"]["reason"] == reason
            torch.testing.assert_close(
                events[0]["screen"], report["shared"]["event"]["screen"], rtol=1e-10, atol=1e-12
            )


if __name__ == "__main__":
    main(*sys.argv[1:])
