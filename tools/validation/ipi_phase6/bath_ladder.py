"""Independent conditional measurement of a sealed finite oscillator state.

All populations and amplitudes use amplitudes in a common real basis. A draw
is a spectator configuration. Sums over the flipping oscillator precede the
ratios, sample covariance and ESS calculations. The CI vector is only used in
the third (observable) stream as a zero-mean control and to check identity.
"""

import json
import os
import time

import numpy as np
import torch

from nqs_torch.sampler.vibronic import PilotMixture, ProductGuide

from .bath_judge import _mass_stats, restore
from .bath_marginal import collapse_site, fields
from .bath_path import Bank
from .bath_response import BathResponse, residual_guide
from .ledger import emit, require
from .path import free_index
from .seal import digest
from .systems import pyrazine


def measures(energy_stream, residual_stream, observable_stream, scale, p_ref, a_ref):
    """The three streams are independent. Each row contains one entire ladder."""
    q, h = energy_stream
    energy = (q * h).sum() / q.square().sum()
    psi, image = residual_stream
    mass = (image - energy * psi).square().sum(1)
    r2 = mass.sum() / psi.square().sum()
    amp, ref, vacuum = observable_stream
    diff = scale * amp - ref
    correction = diff * (diff + 2 * ref)
    norm = 1 + correction.sum(1).mean()
    require(bool(norm > 0), "invalid control normalization")
    err = (diff.square().sum(1).mean() - (diff * ref).sum(1).mean().square()) / norm
    pop = (p_ref + correction[:, ::2].sum(1).mean()) / norm
    condon = (a_ref + (vacuum * diff).sum(1).mean()).square() / norm
    norms = [_mass_stats(x.square().sum(1)) for x in (q, psi, amp)]
    ess, peak = _mass_stats(mass)
    return dict(
        E=float(energy),
        r2=float(1e6 * r2),
        F=float(1 - err),
        condon=float(condon),
        s2=float(pop),
        ess=ess,
        peak=peak,
        norm_ess=min(x[0] for x in norms),
        norm_peak=max(x[1] for x in norms),
    )


class Control:
    """CI amplitudes grouped by the occupied passive strings only."""

    def __init__(self, rows, amplitudes, rotation, site):
        passive = rows.clone()
        passive[:, site] = 0
        unique, index = torch.unique(passive, dim=0, return_inverse=True)
        self.table = dict(zip(map(tuple, unique.tolist()), range(len(unique)), strict=True))
        self.vectors = amplitudes.new_zeros((len(unique) + 1, rotation.shape[2]))
        self.vectors[index, rows[:, site]] = amplitudes
        torch.testing.assert_close(
            self.vectors.norm(), amplitudes.new_ones(()), atol=1e-8, rtol=1e-10
        )
        self.site = site
        self.passive = rotation[:, 0].clone()
        self.active = self.passive[site].clone()
        self.active[1::2] = 0
        self.passive[site] = 1
        self.pop = self.vectors[:, ::2].square().sum()
        vacuum = self.passive.gather(1, unique.T).prod(0)
        self.a = vacuum @ (self.vectors[:-1] @ self.active)

    def __call__(self, rows):
        require(bool((rows[:, self.site] == 0).all()), "expected collapsed occupations")
        ids = torch.tensor(
            [self.table.get(tuple(row), -1) for row in rows.tolist()], dtype=torch.long
        )
        vac = self.passive.gather(1, rows.T).prod(0)
        return self.vectors[ids], vac[:, None] * self.active


@torch.no_grad()
def run(folder, ref, dest, seed):
    tic = time.perf_counter()
    c, last = restore(folder)
    require(
        last["tau"] == 1.0 and c["target"] in ("nu1", "plus0"), "need a complete paired bath state"
    )
    op = pyrazine(c["n"], c["levels"])
    idx = free_index(op, c["target"])
    require(c["free_index"] == idx and c["sign"] == (-1) ** idx, "wrong anchor")
    b = BathResponse(op, idx, capacity=32768, relaxed=c["relaxed"], enriched=c["enriched"])
    state = Bank(b, 1.0, last["center"], last["frame"], c["seed"]).freeze(last["theta"])
    weights = b.law.weights.clone()
    weights[-1] = 0.002
    base = ProductGuide(
        torch.cat((weights, weights.new_tensor([0.08]))),
        torch.cat((b.law.tables, b.frame.rotation[:, 0].square()[None])),
    )
    pilot = base.draw(32768, torch.Generator().manual_seed(seed))
    psi, image = fields(b, state, base, pilot, integrate=False)
    e = (psi * image).sum() / psi.square().sum()
    z = torch.unique(pilot, dim=0)
    guide = residual_guide(b, state, z, e, base_law=base)
    q = b.ladder(z, *state, 1.0)[0][torch.arange(len(z)), z[:, b.site]]
    proposal = collapse_site(PilotMixture(guide, z, q.square(), mass=0.20, limit=1024), b.site)

    def draw(size, key):
        return proposal.draw(size, torch.Generator().manual_seed(key))

    def values(x):
        return fields(b, state, proposal, x, integrate=True)

    pilot_ess = []
    for i in range(4):
        q, h = values(draw(8192, seed + 1 + i))
        pilot_ess.append(min(_mass_stats(v.sum(1))[0] for v in (q.square(), (h - e * q).square())))
    first = 8192
    while first < 131072 and min(pilot_ess) * first < 256 * 8192:
        first *= 2
    dest.mkdir(parents=True, exist_ok=False)
    emit(
        dest / "budget.json",
        dict(seed=seed, minimum_ess=pilot_ess, size=first, panels=32, family=512),
    )
    require(min(pilot_ess) * first >= 256 * 8192, "unresolved pilot")
    with np.load(ref) as a:
        rows = torch.from_numpy(a["rows"]).long()
        require(rows.shape[1] == op.modes and (idx == 0 or len(a["e"]) == idx + 2), "wrong CI")
        signs = (torch.from_numpy(a["rotation"]) * b.frame.rotation).sum(1)
        torch.testing.assert_close(signs.abs(), torch.ones_like(signs), atol=1e-12, rtol=1e-12)
        oracle = torch.from_numpy(a["amplitudes"][:, int(idx != 0)]) * signs.gather(1, rows.T).prod(
            0
        )
        control = Control(rows, oracle, b.frame.rotation, b.site)
        eref = float(a["e"][idx])

    def observe(x):
        z, inv = torch.unique(x, dim=0, return_inverse=True)
        q = values(z)[0]
        v, vac = control(z)
        w = (-0.5 * torch.cat([proposal.log_prob(y) for y in z.split(512)])).exp()[:, None]
        return q[inv], (w * v)[inv], (w * vac)[inv]

    q, v, _ = observe(draw(8192, seed + 5))
    scale = (q * v).sum() / q.square().sum()
    require(bool(scale.isfinite() & (scale.abs() > 0.1)), "unresolved control scale")
    meta = dict(
        job=os.environ["SLURM_JOB_ID"],
        seed=seed,
        ladder_pilot=True,
        conditional=True,
        confirm=True,
        train=c["job"],
        state=digest(folder / "states.pt"),
        reference=digest(ref),
        eref=eref,
        s2ref=float(control.pop),
        cref=float(control.a.square()),
    )
    with (dest / "panels.jsonl").open("x") as fp:
        for group, size in enumerate((first, 2 * first)):
            for i in range(32):
                key = seed + 6 + 3 * (32 * group + i)
                a1, a2, a3 = [draw(size, key + j) for j in range(3)]
                item = measures(values(a1), values(a2), observe(a3), scale, control.pop, control.a)
                print(
                    json.dumps(
                        dict(
                            **meta,
                            **item,
                            key=key,
                            size=size,
                            panel=i,
                            seconds=time.perf_counter() - tic,
                        ),
                        allow_nan=False,
                    ),
                    file=fp,
                    flush=True,
                )
            print(meta["job"], size, time.perf_counter() - tic, flush=True)
