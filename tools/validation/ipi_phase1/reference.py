"""Independent same-spin molecular reference. No nqs.torch imports."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from pyscf import fci, lib
from scipy.sparse import coo_matrix
from scipy.sparse import linalg as sparse_linalg


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sealed(root):
    lock = json.loads((root / "development_lock.json").read_text())
    matrix = root / "matrix_locked.csv"
    if digest(matrix) != lock["matrix_sha256"]:
        raise ValueError("matrix changed after development lock")
    entries = [r for r in csv.DictReader(matrix.open()) if r["role"] == "heldout"]
    if len(entries) != 42 or len(set(r["run_id"] for r in entries)) != 42:
        raise ValueError("incomplete blind matrix")
    for row in entries:
        sub = root / row["run_id"]
        seal = json.loads((sub / "sealed.json").read_text())
        if seal["smoke"] or seal["case"] != row or seal["matrix_sha256"] != digest(matrix):
            raise ValueError("seal identity mismatch")
        header = json.loads((sub / "header.json").read_text())
        if (
            header["case"] != row
            or header["settings"] != lock["parameters"][row["run_id"]]
            or header["lock"] != lock["recipe_sha256"]
            or header["script"] != lock["method"]["scripts"]["train.py"]
            or header["seed"] != int(row["seed"])
            or not {"header.json", "events.jsonl", "frames.h5", "initial.pt", "state.chk"}.issubset(
                seal["files"]
            )
        ):
            raise ValueError(f"method or archive mismatch for {sub.name}")
        for item, sha in seal["files"].items():
            if digest(sub / item) != sha:
                raise ValueError("modified endpoint")
    return entries


class Reference:
    def __init__(self, directory, suite):
        lib.num_threads(1)
        self.suite = suite
        file = directory / f"{suite}.npz"
        self.sha = digest(file)
        if json.loads(file.with_suffix(".json").read_text())["sha256"] != self.sha:
            raise ValueError("integral digest mismatch")
        with np.load(file) as data:
            ne = tuple(map(int, data["ne"]))
            eps = data["eps"]
            n = len(eps)
            core = float(data["ecore"])
            c0 = float(data["c0"])
            direct: Any = fci.direct_spin1
            eri = direct.absorb_h1e(data["h"], data["g"], n, ne, 0.5)
            link = tuple(fci.cistring.gen_linkstr_index_trilidx(range(n), m) for m in ne)
        assert ne[0] - ne[1] == 2
        a, b = [(fci.cistring.make_strings(range(n), m)[:, None] >> np.arange(n)) & 1 for m in ne]
        shape = (len(a), len(b))
        a, b = np.repeat(a, len(b), axis=0), np.tile(b, (len(a), 1))
        self.rows = a + 2 * b
        self.diag = (a + b) @ eps + c0
        self.phase = 1 - 2 * (((b.cumsum(1) - b) * a).sum(1) % 2)
        self.dim = d = len(a)
        self.calls = 0

        def product(x):
            self.calls += 1
            v = np.ascontiguousarray(x, dtype=np.float64).reshape(shape)
            return direct.contract_2e(eri, v, n, ne, link_index=link).reshape(-1) + core * v.ravel()

        self.product = product
        self.ss = self.spin_matrix()
        rng = np.random.default_rng(238)
        x = rng.normal(size=d)
        v = fci.spin_op.contract_ss(x.reshape(shape), n, ne).ravel()
        self.spin_check = float(np.linalg.norm(self.ss @ x - v) / np.linalg.norm(x))
        self.comm = float(
            np.linalg.norm(self.ss @ product(x) - product(self.ss @ x)) / np.linalg.norm(x)
        )
        if max(self.spin_check, self.comm) > 1e-9:
            raise ArithmeticError("spin or Fock convention mismatch")
        self.dense = d < 1000
        self.start, self.stop = (8, 9) if ne == (4, 2) else (1, 4)
        if self.dense:
            self.h = np.column_stack([product(e) for e in np.eye(d)])
            assert np.linalg.norm(self.h - self.h.T) < 1e-10
            s, v = np.linalg.eigh(self.ss.toarray())
            self.sub = v[:, abs(s - 2) < 1e-9]
            self.width = float(
                np.ptp(np.linalg.eigvalsh(self.sub.T @ (self.h - np.diag(self.diag)) @ self.sub))
            )
        self.cache = {}

    def spin_matrix(self):
        """S²=Ms(Ms+1)+S-S+ in site order, then undo interleaving."""
        keys = {tuple(row): i for i, row in enumerate(self.rows)}
        i, j, w = [], [], []
        for t, row in enumerate(self.rows):
            for beta in np.flatnonzero(row == 2):
                i.append(t)
                j.append(t)
                w.append(1)
                for alpha in np.flatnonzero(row == 1):
                    new = row.copy()
                    new[beta], new[alpha] = 1, 2
                    i.append(t)
                    u = keys[tuple(new)]
                    j.append(u)
                    w.append(self.phase[t] * self.phase[u])
            i.append(t)
            j.append(t)
            w.append(2)
        return coo_matrix((np.asarray(w, float), (i, j)), shape=(self.dim, self.dim)).tocsr()

    def apply(self, q, lam=1.0):
        if self.dense:
            y = self.h @ q
        elif np.iscomplexobj(q):
            return self.apply(q.real, lam) + 1j * self.apply(q.imag, lam)
        else:
            y = np.column_stack([self.product(t) for t in q.T])
        return lam * y + (1 - lam) * self.diag[:, None] * q

    def solve(self, lam, seed):
        rng = np.random.default_rng(seed)
        if self.dense:
            z = self.sub
            if seed % 2:
                z = z @ np.linalg.qr(rng.normal(size=(z.shape[1], z.shape[1])))[0]
            e, w = np.linalg.eigh(z.T @ self.apply(z, lam))
            return e, z @ w
        count = self.stop + 6
        shift = self.diag.min()

        def mv(x):
            return (
                lam * self.product(x)
                + ((1 - lam) * self.diag - shift) * x
                + (1.0 + seed % 2) * (self.ss @ x - 2 * x)
            )

        sparse: Any = sparse_linalg
        op = sparse.LinearOperator((self.dim, self.dim), matvec=mv, dtype=float)
        e, v = sparse.eigsh(
            op, k=count, v0=rng.normal(size=self.dim), ncv=52, tol=2e-14, which="SA"
        )
        return e + shift, v

    def get(self, lam):
        if lam in self.cache:
            return self.cache[lam]
        if lam == 0 and not self.dense:
            raise ValueError("use the resolved initial O2 shell at lambda zero")
        tic = perf_counter()
        runs = [self.solve(lam, j) for j in (2822, 3911)]
        e, v = runs[0]
        stop = self.stop + 2
        while stop < len(e) and e[stop] - e[stop - 1] < 1e-8:
            stop += 1
        if stop == len(e):
            raise ArithmeticError("unresolved guard multiplicity")
        overlap = np.linalg.svd(v[:, :stop].T @ runs[1][1][:, :stop], compute_uv=False)
        check = dict(
            repeat_error=float(abs(e[:stop] - runs[1][0][:stop]).max()),
            repeat_min=float(min(overlap) ** 2),
            spin_check=self.spin_check,
            commutator=self.comm,
        )
        for j, (energies, vec) in enumerate(runs):
            q = vec[:, :stop]
            check[f"residual{j}"] = float(
                np.linalg.norm(self.apply(q, lam) - q * energies[:stop], axis=0).max()
            )
            check[f"spin{j}"] = float(np.linalg.norm(self.ss @ q - 2 * q, axis=0).max())
        check["limit"] = self.limit(e)
        check["gap"] = self.gap(e)
        check["seconds"] = perf_counter() - tic
        check["matvecs"] = self.calls
        check["adequate"] = bool(
            check["repeat_min"] > 0.99999999
            and check["repeat_error"] < 1e-9
            and max(check["spin0"], check["spin1"]) < 1e-8
            and max(check["residual0"], check["residual1"]) < min(1e-8, 1e-3 * check["limit"])
        )
        self.cache[lam] = e[:stop], v[:, :stop], check
        return self.cache[lam]

    def gap(self, e, start=None):
        i = self.start if start is None else start
        return float(min(e[i] - e[i - 1], e[self.stop] - e[self.stop - 1]))

    def limit(self, e, start=None):
        return min(0.001, 0.05 * self.gap(e, start))

    def shell(self):
        level = self.diag.min()
        if self.start == 8:
            anchor = np.where((self.rows == [1, 3, 3, 0, 1, 0]).all(1))[0]
            assert self.phase[anchor[0]] == -1
        else:
            level = self.diag[self.diag > level + 1e-9].min()
            anchor = np.where(abs(self.diag - level) < 1e-9)[0]
            assert len(anchor) == 4
        c = np.zeros((self.dim, len(anchor)))
        c[anchor, np.arange(len(anchor))] = 1.0
        assert np.linalg.norm(self.ss @ c - 2 * c) < 1e-10
        slopes, u = np.linalg.eigh(c.T @ (self.apply(c) - c * self.diag[:, None]))
        if self.start != 8:
            assert slopes[-1] - slopes[-2] > 1e-8
        return c @ u[:, : self.stop - self.start], slopes


def reference(directory, root, suite):
    tic = perf_counter()
    ref = Reference(directory, suite)
    initial, slopes = ref.shell()
    output = root / "reference" / suite
    output.mkdir(exist_ok=True, parents=True)
    grid = range(1, 9) if ref.dense else [8]
    for i in grid:
        lam = i / 8
        e, v, check = ref.get(lam)
        print(suite, lam, e, check, flush=True)
        np.savez(
            output / f"{lam}.npz",
            e=e,
            v=v,
            check=json.dumps(check),
            sha=ref.sha,
            initial=initial,
            slopes=slopes,
        )
    print("seconds", perf_counter() - tic)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=("DI", "D6", "D9", "TIa", "TIb", "T6", "T9"))
    suite = parser.parse_args().suite
    root = Path(os.environ["IPI_RUN"])
    if suite.startswith("T"):
        sealed(root)
    reference(Path(os.environ["IPI_INPUT"]) / "integrals", root, suite)
