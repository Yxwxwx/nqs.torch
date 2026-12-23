"""Held optical test for a multiplicative response on the whole frozen ket."""

import json
import os
import sys
from pathlib import Path
from typing import Any

import torch

from nqs_torch.estimator._product_guard import _core_moments
from nqs_torch.optimizer._projected_correction import signed_step
from nqs_torch.sampler.vibronic import ProductPanels
from tools.validation.ipi_phase6.seal import digest
from tools.validation.ipi_ppp.charge_forms import charge_forms
from tools.validation.ipi_ppp.continuation import latest
from tools.validation.ipi_ppp.ground_charge import ChargeEnvelope
from tools.validation.ipi_ppp.ground_probe import paired, stats
from tools.validation.ipi_ppp.lift import resume
from tools.validation.ipi_ppp.recheck import symmetry
from tools.validation.ipi_ppp.recover import factors
from tools.validation.ipi_ppp.trial import clock


class ShellCharge(ChargeEnvelope):
    """Separate electronic factors for disjoint phonon-number classes."""

    def __init__(self, source, shells):
        super().__init__(source)
        self.shells = shells
        self.weight = torch.nn.Parameter(self.weight.detach().repeat(shells))

    def gates(self, z):
        return torch.nn.functional.one_hot(z.sum(1).clamp_max(self.shells - 1), self.shells)

    def log_features(self, x):
        e = self.n_electronic
        return (self.gates(x[:, e:])[:, :, None] * self.features(x[:, :e])[:, None, :]).flatten(1)

    def forward(self, x):
        return self.source.amplitude(x) * (self.log_features(x) @ self.weight).exp()

    amplitude = forward

    def factor_values(self, d, y):
        def el(z):
            f = self.source._columns(z, True, self.source.theta)
            a = self.features(z) @ self.weight.view(self.shells, -1).T
            return (a.exp()[:, :, None] * f[:, None, :]).flatten(1)

        def vib(z):
            f = self.source._columns(z, False, self.source.theta)
            return (self.gates(z)[:, :, None] * f[:, None, :]).flatten(1)

        return el(d), vib(y), el, vib


@torch.no_grad()
def run(case, parent, count="1"):
    shells = int(count)
    t = clock()
    torch.use_deterministic_algorithms(True)
    cfg, op, base, _, old, _, origin = latest(case)
    base, state, origin = resume(base, origin, parent)
    base.share_features = True
    m = ChargeEnvelope(base)
    core = base.profiles.new.y
    tau = state["tau"]
    seed = 1888011200 if shells == 1 else 1888211200
    out: dict[str, Any] = dict(
        job=os.environ["SLURM_JOB_ID"], origin=origin, seed=seed, shells=shells, held=[]
    )

    def save():
        out.update(elapsed=clock() - t, peak=torch.cuda.max_memory_allocated())
        Path("out/log.json").write_text(json.dumps(out, allow_nan=False))

    d, y, we, wv = factors(base, old, 4096, seed)
    print("pools", len(d), len(y), tau, flush=True)
    s, k = charge_forms(op, m, d, y, we, wv, tau, shells=shells)
    gated = ShellCharge(base, shells)
    sol = signed_step(s, k, rtol=cfg["gram_rtol"])
    coeff = sol.target()
    gated.weight.copy_(coeff[1:] / coeff[0])
    out.update(
        rank=len(sol.coefficients),
        skew=float(sol.skew),
        rhs=float(sol.rhs.norm()),
        length=float(sol.coefficients.norm()),
        solve_seconds=clock() - t,
    )
    print(out, flush=True)

    def panel(key):
        return ProductPanels(old.electronic, old.vibration, 8192, seed + key)

    # The exponential realizes the analytic first-order parameter lift.
    # Verify the finite ray against the frozen linear target on unused samples.
    x, lp = panel(10000).joint()
    q = base.amplitude(x) * (-lp / 2).exp()
    pred = q * (coeff[0] + gated.log_features(x) @ coeff[1:])
    actual = gated.amplitude(x) * (-lp / 2).exp()

    def norm(v):
        return v / v.norm()

    out["target_distance"] = float((norm(pred) - norm(q)).norm())
    out["fit"] = float((norm(actual) - norm(pred)).norm()) / max(out["target_distance"], 1e-12)
    path = Path("out/optical.pt")
    torch.save(dict(s=s, k=k, coeff=coeff, weight=gated.weight.detach()), path)
    out.update(seal=digest(path), train_seconds=clock() - t)
    save()
    out["symmetry"] = symmetry(op, gated, panel(20000), tau, -1)
    ps = panel(30000)
    p1, p2 = ps.pools(), ps.pools()
    trained = gated.weight.clone()
    initial = None
    for weight in (torch.zeros_like(trained), trained):
        gated.weight.copy_(weight)
        a, b = _core_moments(op, gated, tau, p1, core, None, 512)
        e = paired(a, b)
        c, dens = _core_moments(op, gated, tau, p2, core, e[0], 512)
        r = paired(c, dens).sqrt()
        if initial is None:
            initial = r
        rec = dict(
            energy=stats(e),
            rho=stats(r),
            delta=stats(r - initial),
            gain=stats(1 - (r / initial) ** 2),
            ess=[float(w.sum().square() / w.square().sum()) for w in (b, c)],
        )
        out["held"].append(rec)
        print(rec, flush=True)
        save()


if __name__ == "__main__":
    run(*sys.argv[1:])
