"""Single-coupling diagnostic of a finite neural fit. No branch or endpoint claims."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import torch

from nqs_torch.gradient._product_fit import retract
from nqs_torch.models.vibronic import Features, Identity, ProductVibronicNQS, low_products
from nqs_torch.optimizer._projected_correction import signed_step
from nqs_torch.sampler.vibronic import ProductGuide

from .path import free_index
from .surface_response import SurfaceResponse
from .systems import pyrazine


class ResponseBank(torch.nn.Module):
    """One neural coefficient per column, conditional on the active oscillator."""

    def __init__(self, frames, seed):
        super().__init__()
        self.frames = frames
        self.protected = torch.stack([f.label for f in frames])
        self.site = frames[0].active
        self.width = 3 * len(frames)
        levels = len(frames[0].flip)
        features = Features(1, self.width - 1, torch.Generator().manual_seed(seed))
        self.hidden = features(torch.arange(levels, dtype=torch.float64)[:, None])
        self.scale = torch.ones(self.width, dtype=torch.float64)
        self.anchor: torch.Tensor | None = None
        self.cache: tuple[torch.Tensor, torch.Tensor] | None = None

    def columns(self, x):
        blocks = [f.split_action(x, protected=self.protected) for f in self.frames]
        mats = [torch.cat(seq, 1) * self.scale for seq in zip(*blocks, strict=True)]
        if self.anchor is not None:
            for m in mats:
                m[:, 0] = m @ self.anchor
        return mats

    def forward(self, x):
        if self.cache is not None and torch.equal(x, self.cache[0]):
            values = self.cache[1]
        else:
            values = self.columns(x)[0]
        return values, self.hidden[x[:, self.site]]

    def readout(self, z, site, theta, linear):
        occ = site.clamp(0, len(self.hidden) - 1)
        f = self.hidden[occ]
        v = (theta * f).tanh()
        if linear:
            v.zero_()
        amp = (z[:, 1:] * (theta * (1 + 0.1 * v))).sum(1) + z[:, 0]
        der = 1 + 0.1 * (v + theta * f * (1 - v * v)) if not linear else 1.0
        return torch.cat([amp[:, None], z[:, 1:] * der], 1)

    def action(self, x, theta, linear):
        """Amplitude and tangent on one panel, keeping ladder activations on the ket."""
        b, h0, down, up = self.columns(x)

        def readout(z, site):
            return self.readout(z, site, theta, linear)

        a = x[:, self.site]
        return readout(b, a), readout(h0, a), readout(down, a - 1) + readout(up, a + 1)


def sources(op, target, count):
    """Keep close free branches and rank other sampled sources by signed return magnitude."""
    if count < 4:
        raise ValueError("at least four sources required")
    i = free_index(op, target)
    roots = low_products(
        torch.linalg.eigvalsh(op.local_matrices()), op.offset, op.parity, max(48, count, i + 1)
    )
    e, label = roots[i]
    frame = SurfaceResponse(op, label)
    labels = [z for _, z in sorted(roots, key=lambda x: abs(x[0] - e)) if z[frame.active] % 2][:4]
    if not labels or labels[0] != label:
        raise ValueError("ambiguous free source")
    law = ProductGuide(frame.mass, frame.back.abs())
    pilot = torch.unique(law.draw(32768, torch.Generator().manual_seed(91403)), dim=0)
    score = frame.returned(pilot).abs()
    for x in pilot[score.argsort(descending=True)].tolist():
        if len(labels) == count:
            break
        if tuple(x) not in labels:
            labels.append(tuple(x))
    if len(labels) != count:
        raise ValueError("insufficient distinct sources")
    return [SurfaceResponse(op, z, center=e) for z in labels]


def proposal(frames):
    probes = []
    weights = []
    for i, frame in enumerate(frames):
        weight = frame.mass / frame.mass.sum()
        back = frame.back
        double = back.clone()
        double[:, frame.active] = back[:, frame.active] @ frame.flip.T
        quantiles = weight.new_tensor([0.03, 0.44, 0.9])
        selected = torch.searchsorted(weight.cumsum(0), quantiles)
        for b in (frame.products, back, double):
            probes.append(b[selected])
            weights.append(weight.new_full((3,), 1 if i else len(frames)))
    factors = torch.cat(probes)
    wt = torch.cat(weights)
    wt /= wt.sum()
    return ProductGuide(
        torch.cat([wt, 0.3 * wt, wt.new_tensor([0.02])]),
        torch.cat([factors.square(), factors.abs(), torch.ones_like(factors[:1])]),
    )


@torch.no_grad()
def run(out, modes, levels, target, tau, count, variant):
    start = perf_counter()
    if not 0 <= tau <= 1:
        raise ValueError("invalid coupling")
    out.mkdir(exist_ok=False)
    seed = 174411
    frames = sources(pyrazine(modes, levels), target, count)
    law = proposal(frames)
    bank = ResponseBank(frames, seed)
    model = ProductVibronicNQS(
        Identity(bank.width - 1),
        bank,
        0,
        bank.width,
        anchor_tangent=True,
        linear=variant == "linear",
    )
    gen = torch.Generator().manual_seed(seed)

    def panel(generator=gen):
        y, hits = torch.unique(law.draw(8192, generator), dim=0, return_counts=True)
        return y, law.log_prob(y) - hits.double().log(), hits

    def correction(generator=gen):
        y, lp, _ = panel(generator)
        q, h, v = bank.action(y, model.theta, model.linear)
        bra = q.T * ((-lp).exp() / 8192)
        return signed_step(bra @ q, bra @ (h + tau * v))

    def sample():
        y, lp, hits = panel()
        q, h, v = bank.action(y, model.theta, model.linear)
        w = (-0.5 * lp).exp()
        return q[:, 0] * w, (h[:, 0] + tau * v[:, 0]) * w, hits

    if variant in ("scaled", "centered"):
        px, lp, _ = panel(torch.Generator().manual_seed(seed + 9))
        norms = ((-lp).exp() / 8192 @ bank.columns(px)[0].square()).sqrt()
        if not (torch.isfinite(norms) & (norms > 0)).all():
            raise ArithmeticError("unresolved column norm")
        bank.scale[1:] = 1 / norms[1:]
    if variant == "centered":
        guess = correction(torch.Generator().manual_seed(seed + 10)).target()
        if guess[0].abs() <= torch.finfo(guess.dtype).eps * guess.norm():
            raise ArithmeticError("unresolved anchor")
        bank.anchor = guess / guess[0]

    with (out / "steps.jsonl").open("x") as stream:
        for j in range(6):
            y, lp, _ = panel()
            z, lz, _ = panel()
            step = correction()
            old = model.theta.detach().clone()
            bank.cache = (y, bank.columns(y)[0])
            try:
                fit, size = retract(model, model.chart(), step.target(), (y, lp), (z, lz))
            finally:
                bank.cache = None
            if not fit <= 0.1:
                model.theta.copy_(old)
                raise ArithmeticError("unresolved held-out fit")
            q, h, _ = sample()
            e = (q @ h) / (q @ q)
            q, h, hits = sample()
            mass = (h - e * q) ** 2
            ess = mass.sum().square() / (mass.square() / hits).sum()
            row = dict(
                energy=float(e),
                rho_meV=1000 * float((mass.sum() / q.square().sum()).sqrt()),
                ess=float(ess),
                fit=fit,
                size=size,
                tau=tau,
                modes=modes,
                levels=levels,
                count=count,
                seed=seed,
                target=target,
                job=os.environ["SLURM_JOB_ID"],
                time=perf_counter() - start,
                iteration=j,
                variant=variant,
            )
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
    torch.save(
        dict(theta=model.theta, scale=bank.scale, labels=bank.protected, anchor=bank.anchor),
        out / "state.pt",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--modes", type=int, required=True)
    p.add_argument("--levels", type=int, default=16)
    p.add_argument("--target", default="nu1")
    p.add_argument("--tau", type=float, required=True)
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--variant", choices=["raw", "linear", "scaled", "centered"], default="centered")
    run(**vars(p.parse_args()))
