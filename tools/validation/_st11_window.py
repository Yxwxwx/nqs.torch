"""Sampling and timing adapter for a real molecular window experiment."""

import math
import time
from copy import deepcopy
from typing import Any

import _st11_recovery as r
import _st11_resolvent as b
import shifted_campaign as w
import torch

from nqs_torch.distributed import SampleParallel
from nqs_torch.gradient._grassmann import whiten


def clock(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
    return time.perf_counter()


def equation(h, m, batch, a, seed, exact):
    panel = r.Panel(h, m, batch, a.center, threshold=a.threshold, tile=36)
    ops = panel.draw(0 if exact else a.draws, seed, "edges")
    return b.Equation(panel.x, panel.weights, ops, a.center, a.width_eh), panel.stats


def geometry(model, eq):
    x, image = eq.evaluate(model)
    z, s = whiten(x)
    q = x @ z
    aq = image.real @ z
    small = q.T @ aq
    eig, u = torch.linalg.eigh(-0.5 * (small + small.T))
    residual = aq @ u + (q @ u) * eig
    return dict(
        ritz=eig + eq.center,
        residual=residual.norm(dim=0),
        skew=(small - small.T).norm(),
        ess=(q @ u).pow(4).sum(0).reciprocal(),
        singular=s,
    )


def panel_seed(seed, stream, step):
    return seed * 100000 + stream * 10000 + step


class Window:
    """Use independent correction, coefficient, audit and physical outer draws."""

    def __init__(self, h, m, a):
        self.h, self.m, self.a = h, m, a
        self.warm = None
        self.count = 0
        self.previous = None
        self.pool = w.make_pool(h, a)
        self.views = [m.state_view(i) for i in range(m.n_states)]
        self.generators = {
            k: r.generator(a.device, panel_seed(a.seed, i, 0))
            for i, k in enumerate(("basis", "coeff", "audit", "outer", "repeat"), 1)
        }

    def state(self):
        return dict(
            model=self.m.state_dict(),
            warm=self.warm.state_dict() if self.warm is not None else None,
            previous=self.previous.state_dict() if self.previous is not None else None,
            count=self.count,
            streams={k: g.get_state() for k, g in self.generators.items()},
        )

    def restore(self, ck):
        self.m.load_state_dict(ck["model"])
        for k in ("warm", "previous"):
            if ck[k] is not None:
                model = deepcopy(self.m)
                model.load_state_dict(ck[k])
                setattr(self, k, model)
        self.count = ck["count"]
        for k, g in self.generators.items():
            g.set_state(ck["streams"][k].cpu())

    def draw(self, k):
        batch, _ = self.pool.sample_measure(
            self.h.space,
            self.views,
            n_samples=self.a.rows,
            generator=self.generators[k],
            parallel=SampleParallel(),
            chunk_size=4096,
        )
        return batch

    def solve(self, step, depth, warm, *, exact=False):
        a = self.a
        correction, s1 = equation(
            self.h, self.m, self.draw("basis"), a, panel_seed(a.seed, 6, step), exact
        )
        coeff, s2 = equation(
            self.h, self.m, self.draw("coeff"), a, panel_seed(a.seed, 7, step), exact
        )
        out = b.fit(self.m, correction, coeff, depth, warm=warm)
        j = len(out.models)
        n1, n2 = correction.counts(), coeff.counts()
        nr = j - 1
        work: dict[str, Any] = dict(
            inner_updates=out.inner,
            neighbor_derivatives=0,
            response_channels=1,
            real_blocks=j,
            block_applications=nr + j,
            auxiliary_networks=j - 1,
            derivative_centers=2 * nr * len(correction.x),
            real_forward_kets=nr * n1["kets"] + j * n2["kets"],
            edges=nr * n1["edges"] + j * n2["edges"],
            correction=s1,
            coeff=s2,
            correction_support=len(correction.x),
            coeff_support=len(coeff.x),
        )
        return out, work

    def audit(self, result):
        data = []
        for key in ("audit", "repeat"):
            eq, work = equation(self.h, self.m, self.draw(key), self.a, 0, True)
            info = result.audit(eq)
            # Independent quality of the current physical states. Count the extra H pass.
            info.update(geometry(self.m, eq))
            info.update(
                work=work,
                support=len(eq.x),
                real_forward_kets=eq.counts()["kets"] * (1 + len(result.models)),
            )
            data.append(info)
        return data

    @torch.no_grad()
    def step(self, i):
        a = self.a
        tic = clock(a.device)
        warm = self.warm if a.mode == "warm" else None
        depth = 2 if warm is not None else a.blocks
        trial, work = self.solve(i, depth, warm)
        self.warm = trial.models[-1] if a.mode == "warm" else None
        self.count += trial.inner
        t1 = clock(a.device)
        held = None
        if i in (1, 2, 8, 16, 128, 512) or i % 200 == 0:
            held = self.audit(trial)
        t2 = clock(a.device)
        batch = self.draw("outer")
        x = batch.configurations
        # This panel is a pool quadrature. A common positive multiplier cancels in Physical SR.
        weight = batch.normalized_weights().sqrt()
        if batch.log_measure.count_nonzero():
            raise ValueError("expected pool quadrature")
        amp = self.m.amplitude(x) * weight[:, None]
        phi = trial.response(x) * weight[:, None]
        kx = b.window_action(amp, phi)
        z, _ = whiten(amp)
        drift = None
        if self.previous is not None:
            drift = ((amp - self.previous.amplitude(x) * weight[:, None]) @ z).norm()
        work.update(
            outer_centers=len(x),
            outer_amplitude_rows=(len(trial.models) + 1 + int(self.previous is not None)) * len(x),
        )
        work["derivative_centers"] = int(work["derivative_centers"]) + len(x)
        t3 = clock(a.device)
        raw = b.center_design(self.m, x, weight)
        t4 = clock(a.device)
        d, g, meta = b.physical(amp, kx, raw, a.ridge)
        del raw
        t5 = clock(a.device)
        self.previous = deepcopy(self.m)
        displacement = float(b.move(self.m, d, a.rate, a.cap))
        if not math.isfinite(displacement) or displacement <= 0:
            raise ArithmeticError("no finite, nonzero physical change")
        motion = r.subspace(amp, self.m.amplitude(x) * weight[:, None])
        t6 = clock(a.device)
        return displacement, r.plain(
            dict(
                kind="resolvent_outer",
                inner_total=self.count,
                work=work,
                audit=held,
                fit=trial.info,
                physical_motion=motion,
                rhs_drift=drift,
                inner_s=t1 - tic,
                audit_s=t2 - t1,
                outer_values_s=t3 - t2,
                outer_design_s=t4 - t3,
                outer_solve_s=t5 - t4,
                apply_s=t6 - t5,
                **meta,
            )
        )
