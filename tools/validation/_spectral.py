"""Small-sector molecular inputs and blind, spin-pure projected Ritz windows.

This validation tool deliberately caps the determinant space. It never forms H_QQ.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from nqs_torch import HamiltonianDriver
from nqs_torch.estimator import SpinSquaredOperator


def digest(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as file:
        json.dump(value, file, allow_nan=False, indent=2)
        file.write("\n")


def load(path, sha):
    if digest(path) != sha:
        raise ValueError(f"changed input {path}")
    return json.loads(path.read_text())


def geometry(case):
    bond = case["bond"]
    if case["molecule"] == "H2O":
        half = np.deg2rad(case["angle"] / 2)
        return [("O", (0, 0, 0))] + [
            ("H", (0, sign * bond * np.sin(half), bond * np.cos(half))) for sign in (-1, 1)
        ]
    a, b = {"LiH": ("Li", "H"), "N2": ("N", "N")}[case["molecule"]]
    return [(a, (0, 0, 0)), (b, (0, 0, bond))]


def prepare(case, root, manifest_hash):
    start = perf_counter()
    from pyscf import gto, scf

    from nqs_torch._pyscf.ao2mo import integrals

    mol = gto.M(
        atom=geometry(case), basis=case["basis"], unit="Angstrom", symmetry=case["group"], verbose=0
    )
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    if not mf.converged:
        raise ValueError("RHF did not converge")
    core = case["core"]
    n, ne, ms, ecore, h, g, orb = integrals.get_rhf_integrals(mf, ncore=core, g2e_symm=1)
    if mf.mo_occ is None or mf.mo_energy is None or mf.mo_coeff is None:
        raise ValueError("missing RHF orbitals")
    if ms or not np.all(mf.mo_occ[: core + ne // 2] == 2):
        raise ValueError("expected a closed-shell RHF determinant")
    root.mkdir(exist_ok=False, parents=True)
    path = root / "integrals.npz"
    np.savez(
        path,
        h=h,
        g=g,
        orb=orb,
        ne=ne,
        core=ecore,
        mo=mf.mo_energy[core:],
        coeff=mf.mo_coeff[:, core:],
        rhf=mf.e_tot,
    )
    save(
        root / "prepared.json",
        dict(
            case=case,
            manifest=manifest_hash,
            integrals=digest(path),
            seconds=perf_counter() - start,
            n=n,
            ne=ne,
            ecore=ecore,
            nuclear=mol.energy_nuc(),
            rhf=mf.e_tot,
        ),
    )


def problem(a, limit):
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1", "AbelianPG")
    driver.initialize_system(
        len(a["orb"]), target=driver.Q(int(a["ne"]), 0, 0), orb_sym=a["orb"].tolist()
    )
    h = driver.get_qc_hamiltonian(h1e=a["h"], g2e=a["g"], ecore=float(a["core"]))
    if h.index.dimension > limit:
        raise ValueError("small-space validation cap exceeded")
    return h


def prepared(root, manifest_hash, limit):
    info = json.loads((root / "prepared.json").read_text())
    path = root / "integrals.npz"
    if info["manifest"] != manifest_hash or info["integrals"] != digest(path):
        raise ValueError("incompatible molecular inputs")
    with np.load(path) as archive:
        data = dict(archive)
    return data, problem(data, limit), info


def states(h):
    return h.index.unrank(torch.arange(h.index.dimension))


def spin_matrix(h, x):
    d, off, targets, v = SpinSquaredOperator(h.space).connections(x)
    s = np.diag(d.numpy()).copy()
    np.add.at(
        s,
        (np.repeat(np.arange(len(x)), off.diff().numpy()), h.index.rank(targets).numpy()),
        v.numpy(),
    )
    return s


def masks(x, mo, ne):
    occ = ((x & 1) + (x >> 1)).numpy()
    filled = ne // 2

    def below(stop):
        while stop > filled and stop < len(mo) and abs(mo[stop] - mo[stop - 1]) < 1e-7:
            stop -= 1
        return occ[:, stop:].sum(1) == 0

    cis = occ[:, filled:].sum(1) <= 1
    if ne == 2:
        small, large = below(6), below(8)
    else:
        # Two distinct, proper truncations also when the active space contains <8 orbitals.
        small = below(len(mo) - 1)
        large = occ[:, 0] == 2
    return dict(cis=cis, small=small, large=large, union=small | cis)


def singlets(s2, mask):
    rows = np.flatnonzero(mask)
    vals, u = np.linalg.eigh(s2[np.ix_(rows, rows)])
    out = np.zeros((len(s2), int((abs(vals) < 1e-8).sum())))
    out[rows] = u[:, abs(vals) < 1e-8]
    return out


def apply_columns(h, x, basis):
    rows = np.flatnonzero(np.any(basis != 0, axis=1))
    diag, off, y, c = h.connections(x[rows])
    if c.is_complex():
        raise TypeError("this RHF study uses real integrals")
    out = np.zeros_like(basis)
    out[rows] = diag.numpy()[:, None] * basis[rows]
    np.add.at(
        out,
        h.index.rank(y).numpy(),
        c.numpy()[:, None] * basis[np.repeat(rows, off.diff().numpy())],
    )
    return out


def projected(h, x, basis, k, rounds, cap) -> tuple[dict, np.ndarray | None]:
    # Sparse images of P and at most two new vectors per round. Never build
    # an external block. Dimension cap and rejection are independent of FCI.
    started = perf_counter()
    if basis.shape[1] <= k or basis.shape[1] > cap:
        return dict(unavailable="projected dimension", dimension=basis.shape[1]), None
    image = apply_columns(h, x, basis)
    initial = basis.shape[1]
    residual_ranks = []
    vals, u = np.linalg.eigh(basis.T @ image)
    for _ in range(rounds):
        if basis.shape[1] >= cap:
            break
        r = image @ u[:, [k - 1, k]]
        for _ in range(2):
            r -= basis @ (basis.T @ r)
        v, d, _ = np.linalg.svd(r, full_matrices=False)
        rank = min(int((d > 1e-10).sum()), cap - basis.shape[1])
        residual_ranks.append(rank)
        if not rank:
            break
        extra = v[:, :rank]
        image = np.column_stack((image, apply_columns(h, x, extra)))
        basis = np.column_stack((basis, extra))
        vals, u = np.linalg.eigh(basis.T @ image)
    gap = float(vals[k] - vals[k - 1])
    result = dict(
        dimension=len(vals),
        initial=initial,
        ranks=residual_ranks,
        matvecs=len(vals),
        external_matvecs=len(vals) - initial,
        discarded=2 * len(residual_ranks) - sum(residual_ranks),
        levels=vals.tolist(),
        omega=float((vals[k] + vals[k - 1]) / 2),
        gap=gap,
        residual_norms=np.linalg.norm(
            image @ u[:, [k - 1, k]] - (basis @ u[:, [k - 1, k]]) * vals[k - 1 : k + 1], axis=0
        ).tolist(),
        ritz_seconds=perf_counter() - started,
    )
    if gap <= 1e-8:
        result["unavailable"] = "unresolved prior gap"
    return result, basis @ u[:, [0, k]]


def propose(root, manifest_hash, limit):
    start = perf_counter()
    a, h, info = prepared(root, manifest_hash, limit)
    x = states(h)
    s = spin_matrix(h, x)
    # Only the dimension of the spin sector is needed, from the number
    # of Ms=0 and Ms=1 determinants. No Hamiltonian spectrum enters here.
    orb = a["orb"]
    n = int(a["ne"]) // 2
    from itertools import combinations

    def irrep_counts(num):
        return np.bincount(
            [
                int(np.bitwise_xor.reduce(orb[list(indices)], initial=0))
                for indices in combinations(range(len(orb)), num)
            ],
            minlength=8,
        )

    n_singlet = len(x) - int(irrep_counts(n + 1) @ irrep_counts(n - 1))
    masks_by_name = masks(x, a["mo"], int(a["ne"]))
    hf = int(
        np.nonzero(masks_by_name["cis"] & (((x & 1) + (x >> 1))[:, n:].sum(1).numpy() == 0))[
            0
        ].item()
    )
    if abs(float(h.connections(x[[hf]])[0][0]) - float(a["rhf"])) > 1e-8:
        raise ValueError("RHF energy mismatch")
    prep = perf_counter() - start
    priors = {}
    vectors = {}
    for k in info["case"]["roots"]:
        candidates = {}
        for kind, base, iterations in (
            ("cis", "cis", 0),
            ("small", "small", 0),
            ("large", "large", 0),
            ("union", "union", 0),
            ("rr", "union", 1),
            ("extend", "union", 5),
        ):
            tic = perf_counter()
            p = singlets(s, masks_by_name[base])
            rec, y = projected(h, x, p, k, iterations, n_singlet - 1)
            rec["seconds"] = perf_counter() - tic
            candidates[kind] = rec
            if y is not None:
                vectors[f"{kind}_{k}"] = y
        priors[str(k)] = candidates
    path = root / "priors.npz"
    np.savez(path, **vectors)
    save(
        root / "proposed.json",
        dict(
            prepared=digest(root / "prepared.json"),
            manifest=manifest_hash,
            vectors=digest(path),
            determinants=len(x),
            singlets=n_singlet,
            setup_s=prep,
            priors=priors,
            total_s=perf_counter() - start,
        ),
    )
