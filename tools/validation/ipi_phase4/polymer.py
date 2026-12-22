"""Readout-space scalar transport. Hidden-feature fits and signed solves are distinct."""

from time import perf_counter

import numpy as np
from numpy.linalg import norm
from scipy import sparse
from scipy.linalg import eigh

from .common import SPEC, Record, measure, reference

CFG = SPEC["ppp"]
TARGETS = [("gs", 1, 0), ("opt0", -1, 0), ("opt1", -1, 1)]


def features(s, k, width, seed):
    model = reference("ppp4_dvr").Displacement(s, CFG["nmax"], k, width, seed)
    model.degree = CFG["degree"]
    model.root = k
    m = CFG["nmax"] + 1
    b = np.sqrt(np.arange(1, m)) / 2
    x = sparse.csr_matrix(np.diag(b, 1) + np.diag(b, -1))
    model.coords = [
        sparse.kron(sparse.eye(m**i), sparse.kron(x, sparse.eye(m ** (5 - i))), format="csr")
        for i in range(6)
    ]
    return model


def adapt(model, q, r, cycles, draws, seed, phonons):
    if not cycles:
        return {}
    s = model.s
    ep, U = phonons
    denom = 0.08 + (s.ee - s.ee[0])[:, None] + (ep - ep[0])[None, :]
    y = q - (s.U @ ((s.U.T @ r.reshape(s.shape) @ U) / denom) @ U.T).ravel()
    y /= norm(y)
    diff = model.from_phonon(y.reshape(s.shape) - model.anchor)
    marginal = (diff**2).sum(axis=0)
    rows = len(marginal)
    weights = np.ones(rows)
    if draws:
        p = 0.8 * marginal / marginal.sum() + 0.2 / rows
        hits = np.random.default_rng(seed).choice(rows, size=draws, p=p)
        weights = np.bincount(hits, minlength=rows) / (draws * p)
    model.w, predicted, it = model.fit(y, cycles, np.random.default_rng(seed), draws)
    return dict(
        fit_iterations=it,
        fit_draws=draws,
        fit_unique=int(np.count_nonzero(weights)),
        fit_ess=weights.sum() ** 2 / (weights @ weights),
        fit_error=norm(predicted - y),
    )


def trial(model, q, tau, cycles, draws, seed, phonons):
    s = model.s
    hq = s.action(q, tau)
    r = hq - q * (q @ hq)
    tick = perf_counter()
    stats = adapt(model, q, r, cycles, draws, seed, phonons)
    fit_seconds = perf_counter() - tick
    model.stage = tau
    small = reference("ppp4_projected").Reduced(model)
    x = small.reduce(q)
    x /= norm(x)
    error = norm(small.action(x, tau) - small.reduce(s.action(small.lift(x), tau)))
    if error >= 1e-9:
        raise ArithmeticError("phonon basis changed the projected action")
    best = norm(r)
    candidate = q
    corrections = []
    for _ in range(CFG["max_readout_corrections"]):
        h = small.action(x, tau)
        e = x @ h
        source = h - e * x
        if norm(source) < 1e-9:
            break
        d = small.solve(x, h, tau, e, source, rtol=1.0e-9)
        y = small.action(d, tau) - e * d
        defect = norm(source + y - x * (x @ y)) / norm(source)
        u = x + d
        x = u / norm(u)
        v = small.lift(x)
        overlap = (q @ v) ** 2
        info = dict(
            primal_defect=defect,
            motion=norm(d),
            overlap=overlap,
            projected_derivative=2 * source @ y,
        )
        corrections.append(info)
        if overlap < 0.90:
            break
        new = measure(v, s.action(v, tau))["rho_meV"] / 1000
        info["residual"] = new
        if new < best:
            best, candidate = new, v
    return candidate, dict(
        pre=norm(r),
        post=best,
        calls_reduced=small.calls,
        rank=small.shape[1],
        projection_error=error,
        fit_seconds=fit_seconds,
        steps=corrections,
        **stats,
    )


def train(folder, seed, arm, tag, sign, k):
    rec = Record(folder, "ppp", seed, arm, tag)
    s = reference("ppp4").Sector(CFG["nmax"], sign)
    width = 0 if arm == "physical" else CFG["width"]
    cycles = CFG["cycles"] if arm in ("trained", "sampled") else 0
    draws = CFG["draws"] if arm == "sampled" else 0
    model = features(s, k, width, seed)
    phonons = eigh(s.hp.toarray()) if cycles else None
    q = s.start(k)
    tau, delta = 0.0, 0.125
    reduced = 0
    for i in range(CFG["max_attempts"]):
        nxt = min(1.0, tau + delta)
        old = model.w.copy()
        candidate, stats = trial(model, q, nxt, cycles, draws, seed + i + 1, phonons)
        accepted = stats["post"] < stats["pre"]
        reduced += stats["calls_reduced"]
        if accepted:
            tau, q = nxt, candidate
            delta = min(0.125, delta * 2)
        else:
            model.w = old
            delta /= 2
        rec.snapshot(q=q, parameters=model.w, tau=tau)
        rec.log(
            tau=tau,
            attempted_tau=nxt,
            accepted=accepted,
            calls_full=s.calls + 2,
            current=measure(q, s.action(q, tau)),
            physical=measure(q, s.action(q, 1.0)),
            **stats,
        )
        if tau == 1 or delta < 1 / 128:
            break
    if reduced + s.calls > CFG["max_actions_per_state"]:
        raise ArithmeticError("operator budget")
    np.save(rec.path / "frame.npy", s.Z.toarray())
    rec.finish(
        tau,
        k=k,
        sign=sign,
        hidden=width,
        full_actions=s.calls,
        reduced_actions=reduced,
        solver_calls=sum(len(s["steps"]) for s in rec.events),
    )


def suite(folder, seed):
    for arm in ("physical", "frozen", "trained", "sampled"):
        for args in TARGETS:
            train(folder, seed, arm, *args)
