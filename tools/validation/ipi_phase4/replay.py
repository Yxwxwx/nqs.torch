"""Post-seal diagnostics only. No path, seed or weight in the locked matrix is changed."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from numpy.linalg import norm

from nqs_torch.gradient._ipi import IPILinearSystem
from nqs_torch.optimizer import IPISolver

from .common import SPEC, reference, verify
from .dimer import Anchored, Panel, draw
from .judge import table
from .orbitals import Conditioned
from .pyrazine import Geometry, coordinates, correct, inertia, integrate


def pyra_probe(path, meta, saved, events):
    m = reference("pyra4")
    n, h, v = m.operators(16)
    k = meta["k"]
    core, initial, eval_p = coordinates(n, h, k, meta["seed"], meta["arm"])
    if meta["arm"] == "unguarded":
        i = next(i for i, x in enumerate(events) if x["accepted"] and x["inertia"] != k)
    else:
        i = next((i for i, x in enumerate(events) if not x["accepted"]), len(events) - 1)
    p = saved["parameters"][i - 1] if i else initial
    tau = events[i]["attempted_tau"]
    H = h + tau * v
    shift = saved["shift"][i]
    W = m.embed(H, core, shift, 46)
    L, F, _ = integrate(H, W, core, shift, None, None)
    geom = Geometry(eval_p, L, F)
    x, j, e, r = geom(p)
    d, _, _ = reference_direction(j, F, e, r, x)
    out = dict(
        attempt=i,
        tau=tau,
        pre=norm(r),
        unit=norm(geom(p + d)[3]),
        half=norm(geom(p + 0.5 * d)[3]),
        derivative=2 * r @ ((F @ j - e * j) @ d),
    )
    for key, refit in [("direct", False), ("fit", True)]:
        trial = correct(p, geom, refit, [])
        u, t, e, r = geom(trial)
        count, _ = inertia(u, F, e)
        q = W @ np.linalg.solve(L, u)
        q /= norm(q)
        y = H @ q
        out[key + "_rho"] = norm(y - q * (q @ y))
        out[key + "_inertia"] = count
        out[key + "_projected"] = norm(r)
        out[key + "_outside"] = norm(r - t @ np.linalg.lstsq(t, r, rcond=1e-9)[0])
    return out


def reference_direction(j, F, e, r, x):
    u, s, vh = np.linalg.svd(j, full_matrices=False)
    keep = s > s[0] * 1.0e-9
    a = u[:, keep]
    rhs = a.T @ r
    k = a.T @ (F @ a - e * a)
    z = np.linalg.lstsq(k, -rhs, rcond=1.0e-9)[0]
    return vh[keep].T @ (z / s[keep]), x + a @ z, norm(k @ z + rhs)


def dependency_test(seed):
    """Restrict propagation to the backward cone of requested H W rows."""
    ref = reference("pyra4")
    n, h, v = ref.operators(16)
    core, p, evaluate = coordinates(n, h, 18, seed, "sketch")
    q = evaluate(p)[0]
    H = h + v / 12
    shift = q @ (H[core][:, core] @ q)
    tick = perf_counter()
    W = ref.embed(H, core, shift, 46)
    full = perf_counter() - tick
    scores = (W[~core] ** 2).sum(1)
    ids = np.flatnonzero(~core)
    picks = np.random.default_rng(seed + 4178).choice(
        ids, 256, p=0.9 * scores / scores.sum() + 0.1 / len(ids)
    )
    requested = np.union1d(np.flatnonzero(core), picks)
    rows = np.union1d(requested, H[requested].indices)
    tick = perf_counter()
    cone = rows
    depth = 0
    for _ in range(45):
        depth += 1
        active = cone[~core[cone]]
        prior = np.union1d(cone, H[active].indices)
        if len(prior) == len(cone):
            break
        cone = prior
    sub = ref.embed(H[cone][:, cone], core[cone], shift, 46)
    elapsed = perf_counter() - tick
    error = norm(W[rows] - sub[np.searchsorted(cone, rows)])
    if error > 1e-10:
        raise ArithmeticError("backward dependency cone")
    return dict(
        seed=seed,
        rows=len(requested),
        neighbors=len(rows),
        depth=depth,
        cone=len(cone),
        full=len(n),
        full_s=full,
        restricted_s=elapsed,
        error=error,
    )


@torch.no_grad()
def orbital_probe(path, meta, saved, events):
    i = next(i for i, x in enumerate(events) if not x["accepted"])
    tau = events[i]["attempted_tau"]
    s = reference("ppp4").Sector(2, meta["sign"])
    net = Conditioned(s, meta["arm"], meta["seed"], meta["k"], "cuda")
    p = torch.as_tensor(saved["previous"][i], device="cuda")
    x, j = net.state(p, True)
    assert j is not None
    if norm(x.cpu().numpy() - saved["q"][i]) > 1e-10:
        raise ArithmeticError("wrong CSF frame or checkpoint")
    e, r = net.residual(x, tau)
    b = net.action(j, tau) - e * j
    result = IPISolver(rcond=1e-9).solve(IPILinearSystem(j, b, r, True))
    d = -result.direction
    y = b @ d
    r0 = float(r.norm())
    first = events[i]["steps"][0]
    if abs(r0 - first["pre"]) > 1e-9:
        raise ArithmeticError("not the same rejected step")
    alpha = first["tests"][0][0]
    move = j @ d

    def rho(q):
        v = q.cpu().numpy()
        h = s.action(v, tau)
        return norm(h - v * (v @ h))

    def normalized(t):
        return t / t.norm()

    trial = p + alpha * d
    target = normalized(x + alpha * move)
    direct = rho(net.state(trial)[0])
    for _ in range(6):
        v, t = net.state(trial, True)
        assert t is not None
        gram = t.T @ t
        step = torch.linalg.solve(
            gram + 1e-12 * torch.eye(len(p), device="cuda", dtype=p.dtype), t.T @ (target - v)
        )
        trial += step
    residual_refit = rho(net.state(trial)[0])
    grid = [alpha * 2.0 ** (-a) for a in range(15)]
    exact = [rho(net.state(p + a * d)[0]) for a in grid]
    return dict(
        attempt=i,
        tau=tau,
        pre=r0,
        derivative=float(2 * r @ y),
        defect=result.residual,
        tstar=float(-(r @ y) / (y @ y)) if y.norm() else None,
        alpha=alpha,
        unit=rho(net.state(p + d)[0]),
        original=direct,
        half=exact[1],
        best=min(exact),
        physical_tangent=rho(target),
        refit=residual_refit,
        original_replay_error=abs(first["tests"][0][1] - direct),
    )


def bedt_probe(path, meta, saved, events):
    dims = (24, 24)
    model = Anchored(dims, 10, meta["seed"], [0, 0], 0.37)
    params = np.array([reference("bedt").MODES[m] for m in meta["mode"]]).T
    sign = meta["sign"]
    rng = np.random.default_rng(meta["seed"] + 78221)

    def probe(i, p, d, tau):
        hop = meta["t0"] + tau * (0.30 - meta["t0"])
        full = Panel(dims, params, sign, tau, hop, *draw(dims, 0, 0, None))
        fresh = Panel(dims, params, sign, tau, hop, *draw(dims, meta["cut"], meta["tail"], rng))
        x, b, r = full.state(model, p, True)
        q, before = full.state(model, p)
        ids = saved["panels"][i, 0]
        _, fresh_pre = fresh.state(model, p)
        alpha = events[i]["alpha"]
        trial = p + alpha * d
        _, fresh_post = fresh.state(model, trial)
        target = q + alpha * (x @ d)
        target /= norm(target)
        fit = trial.copy()
        # Diagnostic refit to the frozen tangent prediction, never an ED vector.
        for _ in range(2):
            v = full.state(model, fit)[0]
            jac = full.state(model, fit, True)[0]
            fit += np.linalg.lstsq(jac, target - v, rcond=1e-3)[0]
        return dict(
            attempt=i,
            tau=tau,
            pre=before,
            derivative=2 * r @ (b @ d),
            norm_mass=q[ids] @ q[ids],
            residual_mass=(r[ids] @ r[ids]) / (r @ r),
            unit=full.state(model, p + d)[1],
            half=full.state(model, p + 0.5 * d)[1],
            alpha=alpha,
            original=full.state(model, trial)[1],
            fresh_pre=fresh_pre,
            fresh_post=fresh_post,
            refit=full.state(model, fit)[1],
        )

    return [
        probe(i, *data)
        for i, data in enumerate(
            zip(saved["step_p"], saved["step_d"], saved["step_tau"], strict=True)
        )
        if i == len(saved["step_p"]) - 1 or data[2] != saved["step_tau"][i + 1]
    ]


def audit(root, out):
    entries = []
    for seal in sorted(root.glob("*/*/*/*/seal.json")):
        path = seal.parent
        meta = verify(path)
        arm = meta["arm"]
        method = None
        if arm in ("joint", "orbital", "response") and not meta["endpoint"]:
            method = orbital_probe
        if arm in ("narrow", "unguarded", "no_refit"):
            method = pyra_probe
        if arm.startswith("39_"):
            method = bedt_probe
        if method is None:
            continue
        events = json.loads((path / "steps.json").read_text())
        with np.load(path / "state.npz") as data:
            result = method(path, meta, data, events)
        for item in result if isinstance(result, list) else [result]:
            entries.append(dict(seed=meta["seed"], arm=arm, target=meta["target"], **item))
        print(path, flush=True)
    table(out / "replays.csv", entries)
    table(out / "dependency.csv", [dependency_test(seed) for seed in SPEC["sampling_seeds"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    audit(args.root, args.out)
