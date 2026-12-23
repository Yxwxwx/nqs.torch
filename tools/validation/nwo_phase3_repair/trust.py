"""Finite, paired compensated-source corrections. No global Q positivity assumption."""

from __future__ import annotations

import math

import torch

from .correct import herm, rayleigh, sample_moments


def head_metric(diag, e, s, w, metric_floor, inertia):
    """Metric in head coordinates. Permuting the columns of W, E, s has no effect."""
    weight = w.abs().square()
    mass = weight.sum(1)
    min_mass = max(1e-8, 1e-4 * float(mass.max()), inertia)
    den = (diag[:, None] - e[None, :] + s[None, :]).clamp_min(metric_floor)
    return (den @ weight.T) * (mass.clamp_min(min_mass) / mass.clamp_min(1e-30))


def ritz_rotation(g, k, tol=1e-9):
    """Orthonormalize and diagonalize in one common positive pilot metric."""
    g, k = herm(g), herm(k)
    if not (torch.isfinite(g).all() and torch.isfinite(k).all()):
        raise ValueError("non-finite projected matrix")
    ev, u = torch.linalg.eigh(g)
    if ev[0] <= torch.maximum(ev[-1] * tol, ev.new_zeros(())):
        raise ValueError("rank-deficient pilot metric")
    white = u * ev.rsqrt()
    e, q = torch.linalg.eigh(herm(white.mH @ k @ white))
    return e, white @ q, float(ev[-1] / ev[0])


def paired_trace(old, new):
    """Centered G and K groups, frozen draw and fixed physical columns."""
    if old.shape != new.shape or len(old) < 2:
        raise ValueError("paired whole groups required")

    def score(a, b):
        return 1000 * (rayleigh(*b)[0] - rayleigh(*a)[0])

    x, y = old.sum(0), new.sum(0)
    loo = torch.stack([score(x - a, y - b) for a, b in zip(old, new, strict=True)])
    return {
        "delta_mEh": float(score(x, y)),
        "se_mEh": float(loo.std(unbiased=False) * (len(loo) - 1) ** 0.5),
        "max_delete_one_mEh": float(loo.max()),
    }


def model_increment(x, hx, new, hnew, origin, w, e, s):
    """True finite trial, including compensation away from the outer-iteration origin.

    x=TU+Y, delta is supported on Q. HX and Hnew use common weak edges.
    Does not square a noisy operator application.
    """
    delta = new - x
    force = hx - x * e + (x - origin) * s
    hd = hnew - hx - delta * (e - s)
    weight = w[:, None]
    linear = (weight * delta.conj() * force).sum().real
    curve = (weight * delta.conj() * hd).sum().real
    d2 = (weight * delta.abs().square()).sum()
    return torch.stack((linear, curve, d2))


def _metric(u, h, w, c):
    return torch.stack(sample_moments(u, h - c * u, w))


@torch.no_grad()
def trusted_step(pilot, i):
    """Acceptance is a development screen. Blind evaluation uses separate streams."""
    t = pilot.t
    saved = t._snapshot_params()
    dirs, info = pilot.propose(i)
    checks = pilot.panels(i, "check", pilot.groups)
    a = pilot.a
    entries = []
    original = []
    for j, b in enumerate(checks):
        v, w, h = pilot.rows(b, i, "check", j)
        u, hu = v @ a, h @ a
        ref = (
            u
            - (
                v[:, -pilot.m :]
                - pilot._eval_frozen_f(
                    b.configurations, ~t.reference.is_core_mask(b.configurations)
                )
            )
            @ a[-pilot.m :]
        )
        entries.append((u, hu, ref, w))
        original.append(_metric(u, hu, w, pilot.c))
    old = torch.stack(original)
    accepted = False
    trials = []
    try:
        for scale in (1.0, 0.5, 0.25):
            t._restore_params([p - scale * d for p, d in zip(saved, dirs, strict=True)])
            test = []
            changes = []
            for j, b in enumerate(checks):
                u, hu, uk, w = entries[j]
                v, _, h = pilot.rows(b, i, "check", j)
                x, hx = v @ a, h @ a
                test.append(_metric(x, hx, w, pilot.c))
                changes.append(model_increment(u, hu, x, hx, uk, w, pilot.e_k, pilot.shifts))
            linear, bq, d2 = torch.stack(changes).mean(0)
            dn = float((d2 / old[:, 0].mean(0).trace().real).sqrt())
            try:
                score = paired_trace(old, torch.stack(test))
            except ValueError:
                trials.append({"scale": scale, "reason": "invalid_trial_gram"})
                continue
            proxy = float(1000 * (linear + 0.5 * bq))
            if not torch.isfinite(torch.stack((linear, bq, d2))).all() or not all(
                math.isfinite(x) for x in (dn, proxy, *score.values())
            ):
                trials.append({"scale": scale, "reason": "nonfinite_trial"})
                continue
            delta = score["delta_mEh"]
            accepted = (
                dn <= t.max_rel_tangent_step
                and dn > 0
                and proxy < 0
                and delta + pilot.accept_se * score["se_mEh"] < 0
            )
            trials.append(
                {
                    "scale": scale,
                    **score,
                    "model_mEh": proxy,
                    "linear_mEh": float(1000 * linear),
                    "quadratic_mEh": float(500 * bq),
                    "relative_step": dn,
                    "reason": "accept" if accepted else "hold",
                }
            )
            if accepted:
                break
    finally:
        if not accepted:
            t._restore_params(saved)
    return {
        **info,
        "i": i,
        "accepted": accepted,
        "trials": trials,
        "paired_trial_delta_mEh": [q.get("delta_mEh") for q in trials],
    }
