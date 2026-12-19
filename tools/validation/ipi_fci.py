"""Independent spin-resolved physical judge. This file is never imported by training."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np


class Reference:
    def __init__(self, root, suite):
        from pyscf import fci, lib

        lib.num_threads(1)
        self.suite = suite
        with np.load(root / f"{suite}.npz") as data:
            self.ne = ne = tuple(map(int, data["ne"]))
            n = len(data["eps"])
            self.eps = data["eps"]
            self.constant = float(data["c0"])
            self.core = float(data["ecore"])
            absorb: Any = fci.direct_spin1.absorb_h1e
            h2 = absorb(data["h"], data["g"], n, ne, 0.5)

        def occupations(count):
            strings = fci.cistring.make_strings(range(n), count)
            return (strings[:, None] >> np.arange(n)) & 1

        a, b = map(occupations, ne)
        shape = (len(a), len(b))
        alpha = np.repeat(a, len(b), axis=0)
        beta = np.tile(b, (len(a), 1))
        self.rows = alpha + 2 * beta
        dim = len(alpha)
        self.phase = 1 - 2 * (((beta.cumsum(1) - beta) * alpha).sum(1) % 2)
        self.labels = {tuple(row): i for i, row in enumerate(self.rows)}
        eye = np.eye(dim)

        def dense(fn):
            return np.stack([fn(v.reshape(shape)).ravel() for v in eye], axis=1)

        self.h = dense(lambda v: fci.direct_spin1.contract_2e(h2, v, n, ne)) + self.core * eye
        self.h0 = np.diag((alpha + beta) @ self.eps + self.constant)
        self.ss = dense(lambda v: fci.spin_op.contract_ss(v, n, ne))
        self.spin = 0 if suite == "M1" else 2
        self.k = 1 if suite == "M1" else 3
        self.commutator = np.linalg.norm(self.h @ self.ss - self.ss @ self.h)
        assert self.commutator < 1e-9 and np.linalg.norm(self.h - self.h.T) < 1e-10
        s, vec = np.linalg.eigh(self.ss)
        basis = vec[:, abs(s - self.spin) < 1e-9]
        assert basis.shape[1] == (10 if suite == "M1" else 105)
        self.energy, coeff = np.linalg.eigh(basis.T @ self.h @ basis)
        self.vectors = basis @ coeff
        self.gap = min(
            self.energy[1] - self.energy[0], self.energy[self.k + 1] - self.energy[self.k]
        )
        self.limit = min(1e-3, 0.05 * self.gap)

    def order(self, rows):
        ids = np.array([self.labels[tuple(row)] for row in rows])
        assert np.array_equal(np.sort(ids), np.arange(len(self.rows)))
        return ids

    def convert(self, rows, psi):
        return psi[np.argsort(self.order(rows))] * self.phase[:, None]

    def check(self, data):
        ids = self.order(data["x"])
        errors = {}
        for name, lam in [("H0", 0.0), ("Hq", 0.25), ("H1", 1.0)]:
            h = (1 - lam) * self.h0 + lam * self.h
            mat = h * self.phase[:, None] * self.phase
            errors[name] = float(np.max(abs(data[name] - mat[np.ix_(ids, ids)])))
        for key in ["initial", "live"]:
            psi = self.convert(data["x"], data[key])
            errors[f"spin_{key}"] = float(
                np.linalg.norm(self.ss @ psi - self.spin * psi) / np.linalg.norm(psi)
            )
        if self.suite != "M1":
            # Independent construction from the first excited *diagonal* shell.
            levels = np.diag(self.h0)
            energy = np.min(levels[levels > levels.min() + 1e-9])
            shell = np.flatnonzero(abs(levels - energy) < 1e-9)
            assert len(shell) == 4
            a = np.eye(len(levels))[:, shell]
            assert np.linalg.norm(self.ss @ a - 2 * a) < 1e-9
            interaction = a.T @ (self.h - self.h0) @ a
            delta, u = np.linalg.eigh(interaction)
            assert delta[-1] - delta[-2] > 1e-8
            q = a @ u[:, :3]
            mix = np.linalg.qr(np.random.default_rng(415).standard_normal((4, 4)))[0]
            rotated = a @ mix @ np.linalg.eigh(mix.T @ interaction @ mix)[1][:, :3]
            errors["shell_rotation"] = float(np.linalg.norm(rotated @ rotated.T - q @ q.T))
            anchor = self.convert(data["x"], data["initial"])[:, :3]
            if np.count_nonzero(np.any(anchor != 0, axis=1)) <= 4:
                errors["shell_identity"] = float(np.linalg.norm(anchor @ anchor.T - q @ q.T))
        assert max(errors.values()) < 1e-9, errors
        return errors

    def measure(self, psi, lam):
        norms = np.linalg.norm(psi, axis=0)
        if not np.all(np.isfinite(norms) & (norms > 0)):
            return {"passed": False, "reason": "nonfinite_or_zero_column"}
        x = psi / norms
        u, s, _ = np.linalg.svd(x, full_matrices=False)
        ratio = float(s[-1] / s[0])
        if ratio <= 1e-8:
            return {"passed": False, "reason": "rank", "rank_ratio": ratio}
        energy, v = np.linalg.eigh(u.T.conj() @ self.h @ u)
        q = u @ v
        result = {}
        if q.shape[1] == 4:
            ground = q[:, 0]
            result.update(
                ground_energy=energy[0],
                ground_error_mEh=1000 * (energy[0] - self.energy[0]),
                ground_overlap_sq=abs(self.vectors[:, 0].conj() @ ground) ** 2,
                ground_residual=np.linalg.norm(self.h @ ground - energy[0] * ground),
                ground_spin_error=np.linalg.norm(self.ss @ ground - self.spin * ground),
            )
            result["ground_passed"] = bool(
                abs(result["ground_error_mEh"]) <= 1.6
                and result["ground_overlap_sq"] >= 0.999
                and result["ground_residual"] <= min(1e-3, 0.05 * (self.energy[1] - self.energy[0]))
                and result["ground_spin_error"] <= 1e-8
            )
            q, energy = q[:, 1:], energy[1:]
        assert len(energy) == self.k
        href = self.energy[1 : self.k + 1]
        err = 1e3 * (energy - href)
        res = self.h @ q - q * energy
        norms = np.linalg.norm(res, axis=0)
        spins = np.linalg.norm(self.ss @ q - self.spin * q, axis=0)
        projection = self.vectors.T.conj() @ q
        weakest = float(np.linalg.svd(projection[1 : self.k + 1], compute_uv=False)[-1] ** 2)
        leak = abs(projection) ** 2
        upper = np.abs(self.energy - self.energy[self.k + 1]) < 1e-8
        reasons = []
        for ok, name in [
            (lam == 1.0, "incomplete_path"),
            (self.gap > 1e-8, "cluster_boundary_unresolved"),
            (weakest >= 0.999, "identity"),
            (max(abs(err)) <= 1.6, "energy"),
            (max(norms) <= self.limit, "residual"),
            (max(spins) <= 1e-8, "spin"),
        ]:
            if not ok:
                reasons.append(name)
        result.update(
            passed=not reasons,
            reason=";".join(reasons),
            rank_ratio=ratio,
            weakest=weakest,
            gap=self.gap,
            residual_limit=self.limit,
            max_energy_mEh=max(abs(err)),
            max_residual=max(norms),
            max_spin_error=max(spins),
            lower_leak_sum=leak[0].sum(),
            upper_leak_sum=leak[upper].sum(),
            total_external_leak=self.k - leak[1 : self.k + 1].sum(),
        )
        for i in range(self.k):
            for key, vals in [
                ("energy", energy),
                ("ref", href),
                ("error_mEh", err),
                ("residual", norms),
                ("spin_error", spins),
                ("lower_leak", leak[0]),
                ("upper_leak", leak[upper].sum(0)),
            ]:
                result[f"{key}_{i + 1}"] = vals[i]
        if psi.shape[1] == self.k:
            mass = np.sum(abs(res) ** 2, axis=1)
            result["born_residual_share"] = float(
                mass[np.any(psi != 0, axis=1)].sum() / max(mass.sum(), 1e-300)
            )
        return result


def write_csv(path, records):
    keys = list(dict.fromkeys(k for row in records for k in row))
    with path.open("w") as f:
        out = csv.DictWriter(f, fieldnames=keys)
        out.writeheader()
        out.writerows(records)


def check_seals(root, suite):
    cases = [
        row for row in csv.DictReader((root / "matrix_locked.csv").open()) if row["suite"] == suite
    ]
    for row in cases:
        folder = root / row["run_id"]
        seal = json.loads((folder / "sealed.json").read_text())
        assert seal["run_id"] == row["run_id"] and not seal["debug"]
        for name, digest in seal["checkpoints"].items():
            if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
                raise ValueError("candidate changed after seal")
    return cases


def main(root, suite, dev):
    start = time.perf_counter()
    if dev and suite == "M3":
        raise ValueError("no pre-training reference on M3")
    cases = [] if dev else check_seals(root, suite)
    ref = Reference(root, suite)
    if dev:
        with np.load(root / f"dev_{dev}_{suite}.npz") as data:
            errors = ref.check(data)
            anchor = ref.measure(ref.convert(data["x"], data["initial"]), 1.0)
            print(suite, errors, anchor)
            (root / f"phase_{dev}_{suite}.json").write_text(
                json.dumps(dict(errors=errors, anchor=anchor), default=float, indent=2)
            )
        return
    all_rows = []
    for case in cases:
        name = case["run_id"]
        t0 = time.perf_counter()
        records = []
        seal = json.loads((root / name / "sealed.json").read_text())
        with np.load(root / f"{name}-waves.npz") as data:
            errors = ref.check(data)
            for key in sorted(k for k in data if k.startswith("sample_")):
                meta = json.loads(str(data[key.replace("sample_", "metadata_")]))
                psi = ref.convert(data["x"], data[key])
                rec = ref.measure(psi, meta["lam"])
                if (
                    meta["checkpoint"] == seal["last_point"]
                    and seal["reason"] == "numerical_failure"
                ):
                    rec.update(
                        passed=False, reason=(rec["reason"] + ";numerical_failure").strip(";")
                    )
                rec["support_rows"] = int(np.any(psi != 0, axis=1).sum())
                records.append(dict(meta, **rec))
        write_csv(root / f"{name}-scored.csv", records)
        all_rows += records
        final = records[-1]
        print(
            name,
            final["passed"],
            final["reason"],
            final.get("max_energy_mEh"),
            final.get("weakest"),
            final.get("max_residual"),
        )
        (root / f"{name}-judge.json").write_text(
            json.dumps(
                dict(
                    final=final,
                    check=errors,
                    commutator=ref.commutator,
                    judge_seconds=time.perf_counter() - t0,
                ),
                indent=2,
                default=float,
            )
        )
    write_csv(root / f"{suite}-all.csv", all_rows)
    print("judge seconds", time.perf_counter() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("suite")
    parser.add_argument("--dev", choices=("cpu", "cuda"))
    args = parser.parse_args()
    main(Path(os.environ["IPI_RUN"]), args.suite, args.dev)
