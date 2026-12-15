"""Finite-sector direction snapshots. Run separately from paired calibration and training."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from _shifted_steps import MonotoneSGD, ObservedShift, RefinedMinSR
from _spectral import digest, prepared, save, states
from shifted_molecules import model

from nqs_torch.driver import ExcitedVMC
from nqs_torch.objective import ShiftedTarget
from nqs_torch.optimizer._excited_solver import solve_natural_gradient
from nqs_torch.sampler import ExactSum, MeasureBatch
from nqs_torch.vqs import MultiState


@torch.no_grad()
def capture(manifest, out, seed):
    cfg = json.loads(manifest.read_text())
    root = Path(cfg["inputs"])
    _, h, _ = prepared(root, digest(Path(cfg["manifest"])), 1000)
    k = cfg["k"]
    prior = json.loads((root / "proposed.json").read_text())["priors"][str(k)][cfg["prior"]]
    target = ShiftedTarget(prior["omega"])
    lr = 0.09 * prior["gap"]
    state = MultiState(h.space, model=model(h, seed, 16), sampling=ExactSum(), memory=None)
    x = states(h)
    q = h.space.constrained_proposal.log_probability(x).exp().numpy()
    rng = torch.Generator().manual_seed(seed + 12345)
    obs = ObservedShift(target)
    opt = MonotoneSGD(h, state, obs, lr, adaptive=True)
    pc = RefinedMinSR(cfg["ridge"])
    driver = ExcitedVMC(h, state=state, objective=obs, optimizer=opt, preconditioner=pc)
    params = list(state.model.parameters())
    rows = []
    arrays: dict = dict(
        q=q, A=target.omega * np.eye(len(q)) - h.to_scipy_csr().toarray(), omega=target.omega
    )

    def snapshot(step):
        base = [p.clone() for p in params]
        arrays[f"p{step}"] = torch.cat([p.flatten() for p in base]).numpy()
        exact = target.evaluate(h, state, need_tangent=True)
        for n in [0, *cfg["T"]]:
            if n:
                ids = torch.randint(len(q), (n,), generator=rng)
                arrays[f"ids{step}_{n}"] = ids.numpy()
                indices, c = ids.unique(return_counts=True)
                batch = MeasureBatch(
                    x[indices],
                    torch.full((len(c),), -np.log(len(q)), dtype=torch.float64),
                    counts=c,
                )
                state.set_fixed_batch(batch)
            try:
                ev = target.evaluate(h, state, need_tangent=True)
                sol = solve_natural_gradient(
                    pc, force=ev.force, tangent=ev.tangent, target=ev.target
                )
                dp = -lr * sol.direction
                pieces = ev.layout.unflatten(dp)
                logs = []
                for scale in (0.0, 1.0, -1.0, 128.0, 1e-5):
                    for p, b, d in zip(params, base, pieces, strict=True):
                        p.copy_(b + scale * d)
                    logs.append(state.model(x)[:, 0])
                log = torch.stack(logs)
                values = (log - log.real.max()).exp()
                assert values.imag.abs().max() < 1e-10 and sol.residual <= 1e-8
                arrays[f"f{step}_{n}"] = values.real.numpy()
                arrays[f"s{step}_{n}"] = dp.numpy()
                rows.append(
                    dict(
                        seed=seed,
                        step=step,
                        T=n,
                        residual=sol.residual,
                        lr=lr,
                        sigma=float(exact.diagnostics["variance_phys"]) ** 0.5,
                        g_exact=float(exact.force @ dp),
                        g_train=float(ev.force @ dp),
                        norm=float(dp.norm()),
                    )
                )
            finally:
                for p, b in zip(params, base, strict=True):
                    p.copy_(b)
                state.set_fixed_batch(None)

    out.mkdir()
    for i in range(max(cfg["steps"]) + 1):
        if i in cfg["steps"]:
            snapshot(i)
        if i < max(cfg["steps"]):
            driver.step()
    np.savez(out / "directions.npz", **arrays)
    save(
        out / "sealed.json",
        dict(sha=digest(out / "directions.npz"), manifest=digest(manifest), rows=rows),
    )


def calibrate(manifest, folder, out):
    import csv

    from _st_paired import contributions, jackknife, rounding_floor
    from scipy.stats import t

    cfg = json.loads(manifest.read_text())
    meta = json.loads((folder / "sealed.json").read_text())
    assert meta["manifest"] == digest(manifest) and meta["sha"] == digest(folder / "directions.npz")
    data = np.load(folder / "directions.npz")
    q = data["q"]
    count = cfg["replicates"]
    blocks = cfg["blocks"]
    seed = meta["rows"][0]["seed"]
    rng = np.random.default_rng([seed, 41233])
    one, two = t.ppf([0.975, 0.9875], blocks - 1)
    records = []
    for row in meta["rows"]:
        step, n = row["step"], row["T"]
        f = data[f"f{step}_{n}"]
        a = f @ data["A"].T
        terms = contributions(f[0] + np.zeros_like(f), a[0] + np.zeros_like(a), f, a)[
            [1, 2, 3, 4, 0]
        ]

        def change(z, beta):
            x, y, w, d, e, c = np.moveaxis(z, -1, 0)
            return (d + beta * c - x / y * e) / w

        # Apply A to the displacement before subtracting near an eigenstate.
        u = f[[1, 2, 3, 4, 0]] - f[0]
        v = u @ data["A"].T
        omega0 = f[0] @ a[0] / (a[0] @ a[0])
        truth = (2 * (v @ (f[0] - omega0 * a[0])) + ((u - omega0 * v) * v).sum(1)) / (
            (v + a[0]) ** 2
        ).sum(1)

        np.testing.assert_allclose(truth, change(terms.sum(1), 1), rtol=1e-8, atol=1e-10)
        for guide, p in [
            ("default", q),
            ("uniform", np.ones_like(q) / len(q)),
            ("half", (q + 1 / len(q)) / 2),
        ]:
            weights = (terms / p[None, :, None]).transpose(1, 0, 2).reshape(len(q), -1)

            def sample(size, reps):
                hist = rng.multinomial(size // blocks, p, size=(reps, blocks))
                return (hist @ weights).reshape(reps, blocks, len(terms), 6).transpose(0, 2, 1, 3)

            pilot = sample(cfg["pilot"], 1)
            first = {}
            for size in cfg["B"]:
                batches = sample(size, count)
                for beta in cfg["beta"]:
                    floor = rounding_floor(terms, beta)
                    pilot_se = jackknife(pilot, beta)[1][0]
                    delta, se, _, valid = jackknife(batches, beta)
                    if size == 1024:
                        first[beta] = (delta, se, valid)
                    for looks in [1, 2] if size == 4096 else [1]:
                        critical = one if looks == 1 else two
                        v, sd, ok = delta, se, valid
                        if looks == 2:
                            x, y, z = first[beta]
                            use = z & (abs(x) <= critical * y + floor)
                            v, sd, ok = (
                                np.where(use, b, a)
                                for a, b in zip((x, y, z), (v, sd, ok), strict=True)
                            )
                        accepted = ok & (v + critical * sd < -floor)
                        for j, arm in enumerate(cfg["arms"]):
                            records.append(
                                dict(
                                    **row,
                                    arm=arm,
                                    floor=floor[j],
                                    truth=truth[j],
                                    guide=guide,
                                    B=size,
                                    looks=looks,
                                    beta=beta,
                                    pilot=pilot_se[j],
                                    high=bool(
                                        pilot_se[j] > 0
                                        and abs(truth[j])
                                        >= 4 * pilot_se[j] * np.sqrt(cfg["pilot"] / size)
                                    ),
                                    mean=v[:, j].mean(),
                                    se=sd[:, j].mean(),
                                    accept=accepted[:, j].mean(),
                                    valid=ok[:, j].mean(),
                                    coverage=(
                                        ok[:, j] & (abs(v[:, j] - truth[j]) <= critical * sd[:, j])
                                    ).mean(),
                                )
                            )
    with out.open("x") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    if sys.argv[1] == "calibrate":
        calibrate(*map(Path, sys.argv[2:]))
    else:
        capture(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
