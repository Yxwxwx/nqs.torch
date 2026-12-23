"""Rank-preserving energy SR probe on top of a frozen vibronic state."""

import json
import os
import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn

from nqs_torch.estimator._product_guard import _core_moments, physical_rows
from nqs_torch.sampler.vibronic import ProductPanels
from tools.validation.ipi_phase6.seal import digest
from tools.validation.ipi_ppp.ground_probe import paired, stats
from tools.validation.ipi_ppp.recheck import symmetry
from tools.validation.ipi_ppp.recover import restore
from tools.validation.ipi_ppp.trial import clock


class ChargeFactors:
    source: Any

    def coefficients(self) -> torch.Tensor:
        raise NotImplementedError

    def features(self, d):
        a, b = d.chunk(2, 1)
        q = (a + b - 1).to(self.coefficients().dtype)
        n = q.shape[1]
        windows = torch.nn.functional.pad(q, (0, n - 1)).unfold(1, n, 1)
        counts = torch.arange(n, 0, -1, device=q.device, dtype=q.dtype)
        return (windows * q[:, None, :]).sum(-1) * counts.rsqrt()

    def factor_values(self, d, y):
        def electronic(z):
            f = self.source._columns(z, True, self.source.theta)
            return f * (self.features(z) @ self.coefficients()).exp()[:, None]

        def vib(z):
            return self.source._columns(z, False, self.source.theta)

        return electronic(d), vib(y), electronic, vib


class ChargeEnvelope(ChargeFactors, nn.Module):
    """Share a single log-Jastrow across all columns, including connected rows."""

    def __init__(self, source):
        super().__init__()
        self.source = source
        self.n_electronic = source.n_electronic
        self.weight = nn.Parameter(source.theta.new_zeros(self.n_electronic // 2))

    def coefficients(self):
        return self.weight

    def forward(self, x):
        return (
            self.source.amplitude(x)
            * (self.features(x[:, : self.n_electronic]) @ self.weight).exp()
        )

    amplitude = forward


class VacuumEnvelope(ChargeEnvelope):
    """Same parameters, restricted to the oscillator vacuum."""

    def forward(self, x):
        z = x[:, self.n_electronic :]
        j = self.features(x[:, : self.n_electronic]) @ self.weight
        return self.source.amplitude(x) * torch.where(z.any(1), 0.0, j).exp()

    amplitude = forward

    def factor_values(self, d, y):
        zero = self.source._columns(y.new_zeros((1, y.shape[1])), False, self.source.theta)

        def electronic(z):
            f = self.source._columns(z, True, self.source.theta)
            extra = (f @ zero.T) * (self.features(z) @ self.weight).expm1()[:, None]
            return torch.cat((f, extra), 1)

        def vib(z):
            f = self.source._columns(z, False, self.source.theta)
            return torch.cat((f, (z.sum(1) == 0)[:, None]), 1)

        return electronic(d), vib(y), electronic, vib


def direction(x, num, den, band, vacuum=None) -> tuple[torch.Tensor, dict[str, Any]]:
    norm = den.sum()
    energy = num.sum() / norm
    f = x - (den @ x) / norm
    cov = f.T @ (den[:, None] * f) / norm
    force = f.T @ (num - energy * den) / norm
    if vacuum is not None:
        a, b = vacuum
        mean = b @ x / norm
        cov = x.T @ (b[:, None] * x) / norm - mean.outer(mean)
        force = x.T @ (a - energy * b) / norm
    val, u = torch.linalg.eigh((cov + cov.T) / 2)
    keep = val > 1e-6 * val[-1]
    frame = u[:, keep] * val[keep].rsqrt()
    v = frame.T @ force
    delta = -(frame @ v) / v.norm().maximum(v.new_tensor(band) * 0.15) * 0.15
    ess = norm.square() / den.square().sum()
    if not (ess >= 32 and keep.any() and torch.isfinite(delta).all()):
        raise ArithmeticError("unresolved charge update")
    return delta, dict(
        energy=float(energy),
        rank=len(v),
        force=float(v.norm()),
        ess=float(ess),
        distance=float((delta @ cov @ delta).sqrt()),
    )


@torch.no_grad()
def run(scope="shared"):
    t = clock()
    torch.use_deterministic_algorithms(True)
    op, template, old, _, _ = restore("gs", 0)
    root = Path("runs/ipi_ppp_repair4/saved")
    log = json.loads((root / "log.json").read_bytes())
    source = root / "vmc24.pt"
    assert digest(source) == log["checks"][-1]["sha"]
    template.source.theta.copy_(torch.load(source, map_location="cuda", weights_only=True)["theta"])
    m = {"shared": ChargeEnvelope, "vacuum": VacuumEnvelope}[scope](template.source)
    core = template.profiles.new.y
    seed = 1887911200

    def panels(key):
        return ProductPanels(old.electronic, old.vibration, 8192, seed + key)

    p = panels(0)
    out: dict[str, Any] = dict(
        job=os.environ["SLURM_JOB_ID"],
        scope=scope,
        initial=digest(source),
        seed=seed,
        training=[],
        held=[],
    )

    def save():
        out.update(elapsed=clock() - t, peak=torch.cuda.max_memory_allocated())
        Path("out/log.json").write_text(json.dumps(out, allow_nan=False))

    for i in range(6):
        pools = p.pools()
        num, den = _core_moments(op, m, 1.0, pools, core, None, 512)
        d, lp = pools[0]
        vacuum = None
        if scope == "vacuum":
            z = torch.cat((d, d.new_zeros((len(d), op.n))), 1)
            q, h = physical_rows(op, m, z, 1.0, 512)
            vacuum = (q * h * (-lp).exp(), q.square() * (-lp).exp())
        delta, rec = direction(m.features(d), num, den, 4 * float(op.t), vacuum)
        m.weight.add_(delta)
        out["training"].append(rec)
        print(i, rec, flush=True)
        save()
    path = Path("out/charge.pt")
    torch.save(dict(weight=m.weight.detach(), cursor=p.cursor, seed=seed), path)
    out.update(seal=digest(path), train_seconds=clock() - t)
    save()
    out["symmetry"] = symmetry(op, m, panels(30000), 1.0, 1)
    trained = m.weight.clone()

    def draws(key):
        ps = panels(key)
        parts = [ps.pools() for _ in range(4)]
        return tuple(
            tuple(torch.cat(tensors) for tensors in zip(*side, strict=True))
            for side in zip(*parts, strict=True)
        )

    p1, p2 = draws(10000), draws(20000)
    initial = None
    for weight in (torch.zeros_like(trained), trained):
        m.weight.copy_(weight)
        a, b = _core_moments(op, m, 1.0, p1, core, None, 512)
        e = paired(a, b)
        c, d = _core_moments(op, m, 1.0, p2, core, e[0], 512)
        rho = paired(c, d).sqrt()
        if initial is None:
            initial = e, rho
        rec = dict(
            energy=stats(e),
            rho=stats(rho),
            delta=stats(e - initial[0]),
            delta_rho=stats(rho - initial[1]),
            ess=[float(w.sum().square() / w.square().sum()) for w in (b, c)],
        )
        out["held"].append(rec)
        print(rec, flush=True)
        save()


if __name__ == "__main__":
    run(*sys.argv[2:])
