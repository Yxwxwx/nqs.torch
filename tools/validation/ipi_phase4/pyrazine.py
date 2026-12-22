"""Frozen displaced-frame propagation, with explicit projected vs physical checks."""

from time import perf_counter

import numpy as np
from numpy.linalg import norm

from .common import SPEC, Record, measure, reference, solve

CFG = SPEC["pyra"]


def coordinates(n, h, k, seed, arm):
    ref = reference("pyra4")
    core = (n[:, 0] % 2 == 1) & (n @ ref.w < 0.70)
    anchor = np.eye(core.sum())[np.argsort(h.diagonal()[core])[k]]
    ids = n[core].copy()
    offset = 0
    for j in range(ids.shape[1]):
        unique, ranks = np.unique(ids[:, j], return_inverse=True)
        ids[:, j] = ranks + offset
        offset += len(unique)
    if arm == "linear":
        initial = np.zeros(len(ids))

        def linear(p):
            return p + anchor, np.eye(len(p))

        return core, initial, linear
    else:
        initial = (
            np.random.default_rng(seed).normal(size=(offset + 1, 3 if arm == "narrow" else 12))
            * 0.4
        )
        base = ref.mlp(ids, initial)[0]

        def evaluate(p):
            value, jac = ref.mlp(ids, p.reshape(initial.shape))
            return (value - base) + anchor, jac

    return core, initial.ravel(), evaluate


def integrate(H, W, core, shift, rng, extra):
    ids = np.arange(len(W))
    if extra is None:
        idx = ids
        weights = np.ones(len(W))
    else:
        norm2 = np.einsum("ij,ij->i", W, W)
        tail = ids[~core]
        order = tail[np.argsort(-norm2[tail], kind="stable")]
        rest = order[extra:]
        prob = 0.9 * norm2[rest] / norm2[rest].sum() + 0.1 / len(rest)
        count = CFG["tail_draws"]
        rows, hits = np.unique(
            rng.choice(len(rest), count, p=prob / prob.sum()), return_counts=True
        )
        idx = np.r_[ids[core], order[:extra], rest[rows]]
        weights = np.r_[np.ones(core.sum() + extra), hits / (count * prob[rows])]
    x = W[idx]
    stencil = H[idx]
    A = x.T @ (weights[:, None] * (stencil @ W - shift * x))
    L = np.linalg.cholesky(x.T @ (weights[:, None] * x)).T
    F = np.linalg.solve(L.T, (A + A.T) * 0.5)
    F = np.linalg.solve(L.T, F.T).T + shift * np.eye(len(L))
    return (
        L,
        (F + F.T) / 2,
        dict(
            rows=len(idx),
            neighbors=len(np.unique(stencil.indices)),
            ess=weights.sum() ** 2 / (weights @ weights),
            edges=stencil.nnz - len(idx),
        ),
    )


def state(p, evaluate, L, F):
    coef, grad = evaluate(p)
    x = L @ coef
    z = norm(x)
    x /= z
    j = L @ grad / z
    j -= np.outer(x, x @ j)
    hx = F @ x
    e = x @ hx
    return x, j, e, hx - e * x


def displacement(x, j, F, E, r):
    b = F @ j - E * j
    d, info = solve(j, b, r, 1e-9)
    target = x + j @ d
    target /= norm(target)
    info.update(derivative=2 * r @ (b @ d))
    return d, target, info


def correct(p, geometry, refit, steps):
    for _ in range(CFG["inner"]):
        x, j, e, r = geometry(p)
        if norm(r) < 1e-9:
            break
        d, target, info = displacement(x, j, geometry.f, e, r)
        value = info | dict(pre=norm(r), before_refit=norm(geometry(p + d)[0] - target))
        steps.append(value)
        if abs(x @ target) < 0.84:
            value["reason"] = "too far"
            break
        trial = p + d
        for _ in range(CFG["max_refits"] if refit else 0):
            u, t, _, _ = geometry(trial)
            if norm(u - target) < 1e-9:
                break
            trial += t.T @ np.linalg.solve(
                t @ t.T + np.outer(u, u) + 1e-12 * np.eye(len(u)), target - u
            )
        value.update(after_refit=norm(geometry(trial)[0] - target), post=norm(geometry(trial)[3]))
        if value["post"] < norm(r):
            p = trial
        else:
            for i in range(8):
                trial = p + d * 2.0 ** (-i)
                if norm(geometry(trial)[3]) < norm(r):
                    value.update(alpha=2.0 ** (-i), post=norm(geometry(trial)[3]))
                    p = trial
                    break
            else:
                value["reason"] = "no descent"
                break
    return p


class Geometry:
    def __init__(self, evaluate, L, F):
        self.evaluate, self.l, self.f = evaluate, L, F
        self.calls = 0

    def __call__(self, p):
        self.calls += 1
        return state(p, self.evaluate, self.l, self.f)


def inertia(x, F, E):
    unit = x.copy()
    unit[0] += np.copysign(1.0, unit[0])
    unit /= norm(unit)
    support = (np.eye(len(x)) - 2 * np.outer(unit, unit))[:, 1:]
    values = np.linalg.eigvalsh(support.T @ (F @ support - E * support))
    return int(sum(values < 0)), min(abs(values))


def train(folder, seed, arm, k):
    rec = Record(folder, "pyra", seed, arm, str(k))
    ref = reference("pyra4")
    n, h, v = ref.operators(CFG["cut"])
    core, p, evaluate = coordinates(n, h, k, seed, arm)
    q = np.zeros(len(n))
    q[core] = evaluate(p)[0]
    extra = {"sketch": 0, "head": 180}.get(arm)
    rng = np.random.default_rng(seed + 4178)
    tau, delta = 0.0, 1 / 12
    converged = False
    solves = 0
    for _ in range(CFG["max_attempts"]):
        nxt = min(1.0, tau + delta)
        H = h + nxt * v
        shift = q @ (H @ q)
        tick = perf_counter()
        W = ref.embed(H, core, shift, CFG["layers"])
        build = perf_counter() - tick
        L, F, stats = integrate(H, W, core, shift, rng, extra)
        geometry = Geometry(evaluate, L, F)
        steps = []
        candidate = correct(p, geometry, arm != "no_refit", steps)
        solves += len(steps)
        x, j, e, r = geometry(candidate)
        count, margin = inertia(x, F, e)
        u, sv, _ = np.linalg.svd(j, full_matrices=False)
        keep = sv > 1e-9 * sv[0]
        tang = u[:, keep] @ (u[:, keep].T @ r)
        psi = W @ np.linalg.solve(L, x)
        psi /= norm(psi)
        overlap = (q @ psi) ** 2
        ok = (
            (arm == "unguarded" or (count == k and margin > 1e-12))
            and norm(r) < 1e-8
            and overlap >= 0.75
        )
        rec.snapshot(candidate=candidate, attempted_tau=nxt, shift=shift)
        if ok:
            tau, q, p = nxt, psi, candidate
            delta = min(1 / 12, 2 * delta)
            converged = tau == 1.0 and abs(shift - e) < 1e-9
        else:
            delta *= 0.5
        rec.snapshot(q=q, tau=tau, parameters=p)
        rec.log(
            tau=tau,
            attempted_tau=nxt,
            accepted=bool(ok),
            shift=shift,
            projected_E=e,
            inertia=count,
            inertia_margin=margin,
            rank=int(keep.sum()),
            tangent=norm(tang),
            orthogonal=norm(r - tang),
            overlap=overlap,
            steps=steps,
            full_trial=measure(psi, H @ psi),
            current=measure(q, (h + tau * v) @ q),
            physical=measure(q, (h + v) @ q),
            embedding_s=build,
            geometry_calls=geometry.calls,
            **stats,
        )
        if converged or delta < 1e-7 or (not ok and tau == 1.0):
            break
    rec.finish(
        tau,
        converged=bool(converged),
        k=k,
        params=len(p),
        ncore=int(core.sum()),
        solver_calls=solves,
        full_actions=4 * len(rec.events),
        propagation_matmuls=(CFG["layers"] - 1) * len(rec.events),
        projected_actions=sum(s["geometry_calls"] for s in rec.events),
    )


def suite(folder, seed):
    for arm in CFG["arms"]:
        arm = arm.split()[0]
        for k in CFG["targets"]:
            if arm in ("unguarded", "no_refit") and k not in (9, 18):
                continue
            train(folder, seed, arm, k)
