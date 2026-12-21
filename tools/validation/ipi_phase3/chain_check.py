"""Post-seal mixing check for diffuse states. Independent chains, one retained draw each."""

import argparse
import os
from math import comb
from pathlib import Path
from time import perf_counter

import torch

from nqs_torch.driver._ipi_path import stream_key
from nqs_torch.estimator import SpinSquaredOperator
from nqs_torch.gradient._grassmann import whiten
from nqs_torch.hamiltonian._local_rows import split_constant
from nqs_torch.local_energy._one_hop import OneHop
from nqs_torch.sampler.rules import IndependentRule, SpinExchangeRule, UniformExcitationRule
from tools.validation.ipi_phase1.common import save

from .assessment import summarize
from .endpoint import action, amplitude, pilot, restore, tails


def population_size(sites, ne):
    """All same-Sz singles, doubles and the null move in a C1 electronic sector."""
    a, b = ne
    v, w = sites - a, sites - b
    return 1 + a * v + b * w + a * v * b * w + comb(a, 2) * comb(v, 2) + comb(b, 2) * comb(w, 2)


def reverse_mass(op, p, size):
    """Probability numerator after 50% null, 50% uniform excitation including null."""
    centers = p[op.centers]
    count = torch.bincount(op.bra, minlength=len(centers))
    if (count != size - 1).any():
        raise ValueError("incomplete single/double stencil for reverse marginal")
    total = centers.index_add(0, op.bra, p[op.ket])
    return ((centers + total / size) * 0.5)[op.order]


def chain(space, model, parents, z, count, burn, rng, cold):
    def mass(x):
        return (amplitude(model, x) @ z).abs().square().sum(1)

    p = mass(parents)
    if cold:
        x = space.index.unrank(
            torch.randint(space.index.dimension, (count,), device=parents.device, generator=rng)
        )
    else:
        x = parents[torch.multinomial(p, count, replacement=True, generator=rng)]
    global_rule = IndependentRule(space, parents, p, table_probability=0.8)
    single = UniformExcitationRule(include_doubles=False)
    sd = UniformExcitationRule()
    sequence = [single, sd, SpinExchangeRule(), single, global_rule, sd]
    logp = mass(x).log()
    movement = torch.zeros_like(logp)
    for i in range(burn):
        proposal, correction = sequence[i % len(sequence)](space, x, generator=rng)
        logq = mass(proposal).log()
        ratio = logq - logp
        if correction is not None:
            ratio += correction
        take = torch.rand(count, dtype=torch.float64, device=x.device, generator=rng).log() < ratio
        if i >= burn // 2:
            movement += take & (x != proposal).any(1)
        x = torch.where(take[:, None], proposal, x)
        logp = torch.where(take, logq, logp)
    if not logp.isfinite().all():
        raise ArithmeticError("chain at zero support")
    other, _ = sd(space, x, generator=rng)
    y = torch.where(torch.rand(count, 1, device=x.device, generator=rng) < 0.5, x, other)
    return x, y, movement


def quadrature(h, model, y, z, size):
    index = h.space.index
    ids, inv = index.rank(y).unique(return_inverse=True)
    op, c = split_constant(h)
    spin = SpinSquaredOperator(h.space)
    parts = []
    weights = []
    kets = edges = 0
    for rows in index.unrank(ids).split(32):
        stencil = OneHop.build(
            op, rows, torch.ones(len(rows), device=y.device, dtype=torch.float64)
        )
        f = amplitude(model, stencil.states)
        x, hx = stencil.apply(f)
        _, sx, _, _ = action(spin, model, rows)
        parts.append(torch.stack((x, -hx, sx)).cpu())
        weights.append(reverse_mass(stencil, (f @ z).abs().square().sum(1), size).cpu())
        kets += len(stencil.states)
        edges += len(stencil.values)
    prob = torch.cat(weights)[inv.cpu()]
    if not ((prob > 0) & prob.isfinite()).all():
        raise ArithmeticError("invalid reverse mixture probability")
    return (
        torch.cat(parts, dim=1)[:, inv.cpu()],
        prob,
        c,
        dict(kets=kets, edges=edges, unique=len(ids)),
    )


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("inputs", type=Path)
    cli.add_argument("file", type=Path)
    cli.add_argument("--draws", type=int, default=128)
    cli.add_argument("--burn", type=int, default=768)
    cli.add_argument("--pairs", type=int, default=8)
    cli.add_argument("--out", type=Path, default=Path("out"))
    a = cli.parse_args()
    root = a.out / os.environ["SLURM_JOB_ID"] / a.file.parent.name / a.file.stem
    root.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    s, model, spec, coord, sha = restore(a.inputs, a.file, "cuda")
    h = s.path.final
    index = h.space.index
    size = population_size(spec["n_sites"], s.path.ne)
    spin = spec["two_s"] / 2
    for repeat in range(2):
        key = stream_key(98103, "chain-check/" + sha, repeat)
        rng = torch.Generator(device="cuda").manual_seed(key)
        panel, pilot_work = pilot(h, model, s.core.cuda(), stream_key(key, "pilot", 0), 64)
        parents = index.unrank(panel.core.cuda())
        z = whiten(amplitude(model, parents), rtol=1e-8)[0]
        x, y, motion = chain(
            h.space, model, parents, z, 2 * a.draws * a.pairs, a.burn, rng, bool(repeat)
        )
        raw, prob, c, cost = quadrature(h, model, y, z, size)
        data = raw / prob.sqrt()[None, :, None]
        panels = data.split(a.draws, dim=1)
        pairs = list(zip(panels[::2], panels[1::2], strict=True))
        report: dict = summarize(pairs, c, spin * (spin + 1))
        report.update(
            tails=tails(pairs, 0, c),
            pilot=pilot_work,
            cost=cost,
            cold=bool(repeat),
            burn=a.burn,
            draws=len(x),
            key=key,
            coordinate=coord,
            unique_parents=len(index.rank(x).unique()),
            static=int((motion == 0).sum()),
            seconds_since_start=perf_counter() - start,
            sha=sha,
            identity="unresolved",
            peak=torch.cuda.max_memory_allocated(),
        )
        torch.save(
            dict(
                x=x.cpu(), y=y.cpu(), z=z.cpu(), motion=motion.cpu(), raw=raw, prob=prob, constant=c
            ),
            root / f"chain-{repeat}.pt",
        )
        save(root / f"chain-{repeat}.json", report)
        print(
            repeat,
            report["unique_parents"],
            report["static"],
            report["statistics"]["energies"],
            flush=True,
        )


if __name__ == "__main__":
    main()
