"""Independent physical oscillator occupations for sealed linear-bath paths.

The lower-surface basis is displaced. The physical number operator therefore
has off-diagonal elements. Draw one directed edge per joint sample, average
over both orientations analytically and retain exact diagonal contributions.
A sparse independent CI vector supplies a control variate only after sealing.
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import t

from nqs_torch.sampler.vibronic import PilotMixture, ProductGuide

from .bath_judge import _mass_stats, restore
from .bath_path import Bank
from .bath_response import BathResponse
from .ledger import emit, require
from .path import free_index
from .seal import digest
from .systems import PYRA_BANDS, pyrazine


def sparse_reference(rows, amplitudes, rotation):
    """Contract one reduced density at a time, without assuming prefix-closed CI."""
    require(len(rows) == len(amplitudes) and len(rows) > 0, "missing reference amplitudes")
    require(np.unique(rows, axis=0).shape[0] == len(rows), "repeated CI rows")
    require(abs(np.vdot(amplitudes, amplitudes) - 1) < 1e-8, "invalid CI norm")
    levels = rotation.shape[-1]
    require(rows.min() >= 0 and rows.max() < levels, "CI cutoff mismatch")
    result = []
    for j, u in enumerate(rotation):
        # Columns are distinct spectator strings. Keep the original occupations
        # on the bra and ket axes when converting back to the laboratory frame.
        spectator = np.ascontiguousarray(np.delete(rows, j, axis=1), dtype=np.uint8)
        _, inv = np.unique(spectator.view(f"V{spectator.shape[1]}").ravel(), return_inverse=True)
        wave = np.zeros((levels, int(inv.max()) + 1), dtype=amplitudes.dtype)
        wave[rows[:, j], inv] = amplitudes
        density = wave @ wave.conj().T
        result.append(np.real(np.diag(u @ density @ u.conj().T)) @ np.arange(levels))
    return np.array(result)


def number_matrices(rotation):
    """Rotate the original finite number matrices, including their boundary rows."""
    levels = rotation.shape[-1]
    occupation = torch.arange(levels, device=rotation.device)
    op = rotation.mH @ (occupation[:, None] * rotation)
    op = (op + op.mH) * 0.5
    weights = op.abs()
    weights.diagonal(dim1=-2, dim2=-1).zero_()
    total = weights.sum(2, keepdim=True)
    # Diagonal rows use a dummy self edge with exactly zero contribution.
    law = torch.where(
        total > 0, weights / total, torch.eye(levels, device=rotation.device, dtype=weights.dtype)
    )
    return op, law


def contributions(x, j, k, px, py, qx, qy, vx, vy, op, law):
    """Per-draw corrections to CI norm and each number numerator.

    For x != y differing at mode j the pair can be sampled in either direction.
    Its total probability is [p(x)T(x,y)+p(y)T(y,x)] / modes. This expression
    also covers nodes of either amplitude, with no wavefunction division.
    """
    m = x.shape[1]
    i = x.gather(1, j[:, None]).flatten()
    norm = (qx.abs().square() - vx.abs().square()) / px
    correction = norm[:, None] * op.diagonal(dim1=-2, dim2=-1).real[torch.arange(m), x]
    density = (px * law[j, i, k] + py * law[j, k, i]) / m
    require(bool((density > 0).all()), "zero sampled edge probability")
    cross = (op[j, i, k] * (qx.conj() * qy - vx.conj() * vy)).real
    correction.scatter_add_(1, j[:, None], torch.where(i == k, 0.0, 2 * cross / density)[:, None])
    return norm, correction


def measure(proposal, amplitude, oracle, scale, matrices, reference, count, generator):
    op, law = matrices
    x = proposal.draw(count, generator)
    j = torch.randint(x.shape[1], (count,), generator=generator)
    k = torch.multinomial(law[j, x[torch.arange(count), j]], 1, generator=generator).flatten()
    y = x.scatter(1, j[:, None], k[:, None])
    z, inv = torch.unique(torch.cat((x, y)), dim=0, return_inverse=True)
    p = torch.cat([proposal.log_prob(block) for block in z.split(512)]).exp()
    q = amplitude(z) * scale
    v = oracle(z)
    px, py = p[inv].chunk(2)
    qx, qy = q[inv].chunk(2)
    vx, vy = v[inv].chunk(2)
    norm, correction = contributions(x, j, k, px, py, qx, qy, vx, vy, op, law)
    denominator = 1 + norm.mean()
    require(bool(denominator > 0), "unresolved norm")
    result = (reference + correction.mean(0)) / denominator
    ess, peak = _mass_stats((q.abs().square() / p)[inv[:count]])
    return dict(
        values=result.tolist(),
        bath=float(result[4:].sum()),
        norm=float(denominator),
        ess=ess,
        peak=peak,
        unique=len(z),
    )


@torch.no_grad()
def run(folder, ref, dest, seed):
    tic = time.perf_counter()
    c, last = restore(folder)
    require(last["tau"] == 1.0 and ref.name.endswith("-1.0.npz"), "need full coupling")
    n, levels = c["n"], c["levels"]
    op = pyrazine(n, levels)
    index = free_index(op, c["target"])
    require(index == c["free_index"] and c["target"] in PYRA_BANDS, "wrong endpoint")
    b = BathResponse(op, index, capacity=32768, relaxed=c["relaxed"], enriched=c["enriched"])
    state = Bank(b, 1.0, last["center"], last["frame"], c["seed"]).freeze(last["theta"])
    rotation = b.frame.rotation

    def amplitude(x):
        # Evaluate all requested flip occupations for each distinct passive row.
        passive = x.clone()
        passive[:, b.site] = 0
        unique, inv = torch.unique(passive, dim=0, return_inverse=True)
        q = torch.cat([b.ladder(z, *state, 1.0)[0] for z in unique.split(256)])
        return q[inv, x[:, b.site]]

    with np.load(ref) as data:
        rows = data["rows"]
        require(
            rows.shape[1] == n
            and levels == data["rotation"].shape[-1]
            and (not index or len(data["e"]) == index + 2),
            "CI metadata",
        )
        u = data["rotation"]
        v = data["amplitudes"][:, int(index != 0)]
        exact = sparse_reference(rows, v, u)
    sign = (torch.from_numpy(u) * rotation).sum(1)
    torch.testing.assert_close(sign.abs(), torch.ones_like(sign), rtol=1e-12, atol=1e-12)
    aligned = torch.from_numpy(v) * sign.gather(1, torch.from_numpy(rows).long().T).prod(0)
    table = dict(zip(map(tuple, rows.tolist()), aligned.tolist(), strict=True))

    def oracle(x):
        return torch.tensor([table.get(tuple(r), 0.0) for r in x.tolist()], dtype=torch.double)

    dest.mkdir(exist_ok=False, parents=True)
    weights = b.law.weights.clone()
    weights[-1] = 0.002
    base = ProductGuide(weights, b.law.tables)
    pilot = base.draw(32768, torch.Generator().manual_seed(seed))
    z, hits = torch.unique(pilot, dim=0, return_counts=True)
    q = amplitude(z)
    weights = hits * torch.cat([base.log_prob(block) for block in z.split(512)]).neg().exp()
    scale = (weights * q * oracle(z)).sum() / (weights * q.square()).sum()
    require(bool(scale.abs() > 0.1 and scale.isfinite()), "unresolved pilot scale")
    proposal = PilotMixture(base, z, q.square(), mass=0.65, limit=2048)
    matrices = number_matrices(rotation)
    reference = torch.from_numpy(exact)
    setup = (proposal, amplitude, oracle, scale, matrices, reference)

    def panel(size, key):
        return measure(*setup, size, torch.Generator().manual_seed(key))

    pilot_stats = [panel(8192, seed + 1 + i) for i in range(4)]
    first = 8192
    while first < 131072 and min(row["ess"] for row in pilot_stats) * first < 8192 * 256:
        first *= 2
    meta = dict(
        job=os.environ["SLURM_JOB_ID"],
        train=c["job"],
        target=c["target"],
        index=index,
        modes=n,
        levels=levels,
        state=digest(folder / "states.pt"),
        reference=digest(ref),
        seed=seed,
        first=first,
        scale=float(scale),
        pilot=pilot_stats,
        ci=exact.tolist(),
        ci_bath=float(exact[4:].sum()),
        solver=digest(Path(__file__)),
    )
    emit(dest / "budget.json", meta)
    require(min(row["ess"] for row in pilot_stats) * first >= 8192 * 256, "pilot ESS")
    results = []
    for group, size in enumerate((first, 2 * first)):
        for i in range(32):
            key = seed + 5 + 32 * group + i
            results.append(dict(size=size, panel=i, seed=key, **panel(size, key)))
        emit(dest / "panels.jsonl", results)
    summary = []
    for size in (first, 2 * first):
        records = [r for r in results if r["size"] == size]
        a = np.array([r["values"] + [r["bath"]] for r in records])
        mean = a.mean(0)
        margin = a.std(0, ddof=1) * t.isf(0.05 / (2 * 2048), 31) / np.sqrt(32)
        ess = min(r["ess"] for r in records)
        peak = max(r["peak"] for r in records)
        for label, est, half, ci in zip(
            ["10a", "6a", "1", "9a", *[f"{i}b" for i in range(1, n - 3)], "bath"],
            mean,
            margin,
            [*exact, exact[4:].sum()],
            strict=True,
        ):
            summary.append(
                dict(
                    job=meta["job"],
                    train=c["job"],
                    n=n,
                    levels=levels,
                    target=c["target"],
                    size=size,
                    mode=label,
                    estimate=est,
                    margin=half,
                    ci=ci,
                    delta=est - ci,
                    min_ess=ess,
                    max_share=peak,
                    seconds=time.perf_counter() - tic,
                )
            )
        print(summary[-1], flush=True)
    emit(dest / "occupations.csv", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "ref", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("--seed", type=int, required=True)
    run(**vars(p.parse_args()))
