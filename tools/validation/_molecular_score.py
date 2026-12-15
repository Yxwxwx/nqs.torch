"""Post-freeze validation of a small real-RHF sector against PySCF FCI actions."""

from __future__ import annotations

import json
from time import perf_counter
from typing import Any

import numpy as np
from _spectral import digest, load, prepared, save, spin_matrix, states


def reference(a, h, *, two_s=0, ms2=0):
    from pyscf import fci

    n, ne = len(a["orb"]), int(a["ne"])
    if h.index.dimension > 4096 and ms2:
        raise ValueError("open-shell dense scoring cap")
    if two_s < abs(ms2) or (two_s - ms2) % 2 or (ne + ms2) % 2:
        raise ValueError("incompatible spin")
    na, nb = (ne + ms2) // 2, (ne - ms2) // 2
    x = states(h)
    up = x.numpy() & 1
    dn = x.numpy() >> 1
    np.testing.assert_array_equal(up.sum(1), na)
    np.testing.assert_array_equal(dn.sum(1), nb)
    np.testing.assert_array_equal(np.bitwise_xor.reduce(((up ^ dn) * a["orb"]), axis=1), 0)
    alpha, beta = (fci.cistring.make_strings(range(n), count) for count in (na, nb))

    def addr(bits, strings):
        return np.searchsorted(strings, bits @ (1 << np.arange(n)))

    i, j = addr(up, alpha), addr(dn, beta)
    # Move grouped beta orbitals through the higher-site alpha occupations.
    parity = 1 - 2 * ((dn * (na - up.cumsum(1))).sum(1) % 2)
    inputs = np.zeros((len(alpha), len(beta)))
    op = fci.direct_spin1.absorb_h1e(a["h"], a["g"], n, (na, nb)) * 0.5
    full = np.empty((len(x), len(x)))
    spin = np.empty_like(full)
    mask = np.ones_like(inputs, dtype=bool)
    mask[i, j] = False
    leak = 0.0
    for col, (ia, ib, sgn) in enumerate(zip(i, j, parity, strict=True)):
        inputs[ia, ib] = sgn
        y = fci.direct_spin1.contract_2e(op, inputs, n, (na, nb))
        sy = fci.spin_op.contract_ss(inputs, n, (na, nb))
        inputs[ia, ib] = 0
        leak = max(leak, float(abs(y[mask]).max(initial=0)))
        full[:, col] = y[i, j] * parity
        spin[:, col] = sy[i, j] * parity
    full += a["core"] * np.eye(len(x))
    vals, states_s = np.linalg.eigh(spin)
    sector = states_s[:, abs(vals - two_s * (two_s + 2) / 4) < 1e-8]
    e, u = np.linalg.eigh(sector.T @ full @ sector)
    refs = sector @ u
    dense = h.to_scipy_csr().toarray()
    errors = dict(
        operator=float(abs(full - dense).max()),
        spin=float(abs(spin - spin_matrix(h, x)).max()),
        eigen=float(abs(dense @ refs - refs * e).max()),
        leak=leak,
        commutator=float(abs(spin @ full - full @ spin).max()),
    )
    if max(errors.values()) > 2e-9:
        raise ValueError(errors)
    return e, refs, full, spin, errors


def level_metrics(ref, y, k, *, two_s=0) -> dict[str, Any]:
    e, refs, h, spin, _ = ref
    peak = np.abs(y).max()
    if not 0 < peak < np.inf:
        raise ValueError("invalid state")
    state = (y / peak) / np.linalg.norm(y / peak)
    hy = h @ state
    energy = float(np.vdot(state, hy).real)
    spread = float(np.linalg.norm(hy - energy * state))
    overlaps = abs(refs.T @ state) ** 2
    cluster = abs(e - e[k]) < 1e-8
    fid = float(overlaps[cluster].sum())
    gap = float(abs(e[~cluster] - e[k]).min(initial=np.inf))
    if not np.isfinite(gap):
        raise ValueError("no reference level outside the target cluster")
    err = energy - float(e[k])
    ss = float(np.vdot(state, spin @ state).real)
    hit = (
        abs(err) <= 0.0016
        and fid >= 0.999
        and spread <= 0.05 * gap
        and abs(ss - two_s * (two_s + 2) / 4) < 1e-8
    )
    return dict(
        hit=hit,
        energy=energy,
        delta_mEh=1000 * err,
        sigma_mEh=1000 * spread,
        nearest=int(overlaps.argmax()),
        fidelity=fid,
        spin=ss,
        gap_mEh=1000 * gap,
        cluster=np.flatnonzero(cluster).tolist(),
    )


def window(e, k, w):
    margin = min(w - e[k - 1], e[k] - w)
    return dict(
        inside=bool(margin > 0),
        margin_mEh=float(1000 * margin),
        fraction=float(margin / (e[k] - e[k - 1])) if e[k] - e[k - 1] > 1e-8 else None,
        upper=int(np.searchsorted(e, w, side="right")),
    )


def prior_table(root, prop, ref):
    results = []
    with np.load(root / "priors.npz") as data:
        for label, candidates in prop["priors"].items():
            k = int(label)
            for name, rec in candidates.items():
                result: dict[str, Any] = dict(
                    k=k, method=name, **rec, cost=prop["setup_s"] + rec["seconds"]
                )
                if "unavailable" not in rec:
                    y = data[f"{name}_{k}"]
                    g = level_metrics(ref, y[:, 0], 0)
                    t = level_metrics(ref, y[:, 1], k)
                    np.testing.assert_allclose(t["energy"], rec["levels"][k], rtol=0, atol=2e-9)
                    result.update(
                        **window(ref[0], k, rec["omega"]),
                        **t,
                        ground=g,
                        gap_error_mEh=t["delta_mEh"] - g["delta_mEh"],
                    )
                results.append(result)
    return results


def validate_run(run, prop, manifest, name, oracle):
    rec = json.loads((run / "trained.json").read_text())
    if (
        rec["input"] != prop
        or rec["manifest"] != manifest
        or rec["name"] != name
        or (rec["oracle"] is not None) != oracle
    ):
        raise ValueError("training inputs changed")
    for kind, d in rec["entries"].items():
        row = load(run / f"{kind}.json", d)
        if digest(run / f"{kind}.npz") != row["vectors"]:
            raise ValueError("changed frozen vectors")
    return rec


def score_trial(directory, ref, kind, row):
    k = row["k"]
    if kind == "ground":
        k = 0
    result: dict[str, Any] = dict(
        method=kind,
        k=row["k"],
        seed=row["seed"],
        hit=False,
        error=row["error"],
        stop=row.get("stop"),
        recovery_s=row.get("recovery", {}).get("seconds", 0.0),
        failed_solve_s=row.get("failed_solve_s", 0.0),
        refinements=sum(len(stage.get("refinements", [])) for stage in row["stages"]),
        job=row["job"],
        seconds=row["seconds"],
        cpu=row["cpu"],
        params=row.get("parameters"),
        prior_s=row["prior_seconds"],
        accepted_steps=sum(len(stage["trace"]) for stage in row["stages"]),
        trajectory=[],
    )
    probes = [p for s in row["stages"] for step in s["probes"] for p in step]
    result.update(
        rejected=sum(not p["accepted"] for p in probes),
        probes=len(probes),
        probe_s=sum(p["seconds"] for p in probes),
        online_s=sum(c["eval_seconds"] for s in row["stages"] for c in s["checks"]),
    )
    if row.get("omega") is not None:
        result.update(**window(ref[0], k, row["omega"]), omega=row["omega"])
    if not row["stages"]:
        return result
    target_stage = k if kind.startswith("penalty") else 0
    if row["stages"][-1]["stage"] != target_stage:
        return result
    with np.load(directory / f"{kind}.npz") as data:
        for check in row["stages"][-1]["checks"]:
            y = data[check["key"]]
            if kind.startswith("nes"):
                q, r = np.linalg.qr(y, mode="reduced")
                if np.linalg.matrix_rank(r) != k + 1:
                    raise ValueError("rank-deficient NES checkpoint")
                vals, v = np.linalg.eigh(q.conj().T @ ref[2] @ q)
                np.testing.assert_allclose(vals, check["ritz"], rtol=0, atol=1e-8)
                y = q @ v
            metrics = level_metrics(ref, y[:, -1], k)
            metrics.update(seconds=check["seconds"], step=check["step"])
            if k and y.shape[1] > 1:
                metrics["own_ground"] = level_metrics(ref, y[:, 0], 0)
            if kind.startswith("iid"):
                errors = check["errors"]
                delta = 1000 * (check["energy"] - ref[0][k])
                radius = 2131.45 * errors["physical_energy"] if errors else None
                metrics.update(mc_delta=float(delta), radius=radius, exact_hit=metrics["hit"])
                metrics["resolved"] = bool(
                    radius is not None and check["status"] == "valid" and abs(delta) + radius <= 1.6
                )
                metrics["hit"] &= metrics["resolved"]
            else:
                np.testing.assert_allclose(metrics["energy"], check["energy"], atol=1e-8, rtol=0)
                if "variance" in check:
                    np.testing.assert_allclose(
                        (metrics["sigma_mEh"] * 0.001) ** 2, check["variance"], atol=1e-9, rtol=1e-8
                    )
            result["trajectory"].append(metrics)
    if result["trajectory"] and not result["error"]:
        endpoint = result["trajectory"][-1]
        result.update({k: v for k, v in endpoint.items() if k != "seconds"})
    return result


def assess(root, out, config, sha, name, oracle):
    tic = perf_counter()
    seal_file = out / "frozen.json"
    seal = json.loads(seal_file.read_text())
    if seal["manifest"] != sha:
        raise ValueError("changed manifest")
    prop = load(root / "proposed.json", seal["proposal"])
    if prop["prepared"] != digest(root / "prepared.json") or prop["vectors"] != digest(
        root / "priors.npz"
    ):
        raise ValueError("changed input")
    a, h, info = prepared(root, sha, config["max_dimension"])
    if set(seal["runs"]) != {
        f"k{k}-{s}"
        for k in info["case"]["roots"]
        for s in config["seeds"]
        + (config["extra_seeds"] if f"{name}:{k}" in config["primary"] else [])
    }:
        raise ValueError("incomplete case")
    runs = {}
    for run, path_hash in seal["runs"].items():
        load(out / run / "trained.json", path_hash)
        if oracle and int(run.split("-")[-1]) not in config["seeds"]:
            continue
        path = out / ("oracle" if oracle else "") / run
        runs[path] = validate_run(path, seal["proposal"], sha, name, oracle)
    ref = reference(a, h)
    e = ref[0]
    if len(e) != prop["singlets"]:
        raise ValueError("singlet dimension mismatch")
    prior = prior_table(root, prop, ref)
    ref_time = perf_counter() - tic
    scores = []
    for directory, trial in runs.items():
        for kind, record_hash in trial["entries"].items():
            row = load(directory / f"{kind}.json", record_hash)
            s = score_trial(directory, ref, kind, row)
            s.update(
                case=name,
                setup_s=trial["setup"],
                warmup_s=trial["warmup"],
                prepare_s=info["seconds"],
            )
            scores.append(s)
    save(
        out / ("oracle-scored.json" if oracle else "scored.json"),
        dict(
            seal=digest(seal_file),
            checks=ref[4],
            ref_seconds=ref_time,
            complete=True,
            levels=e.tolist(),
            priors=prior,
            scores=scores,
            offline_s=perf_counter() - tic,
        ),
    )
    print(name, len(scores), ref[4], flush=True)
