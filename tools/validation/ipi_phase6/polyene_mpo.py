"""Independent two-leg hard-core representation for offline PPP optical references.

Open nearest-neighbor hopping within either ordered spin string is sign free.
Locally diagonalize particle-hole * spin interchange (00 <-> 11). Charge is
odd, so fix half filling with a charge-square penalty and measure it separately.
Only the two reference sectors are targeted. No inversion or S² certificate.
"""

import argparse
import json
import os
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def operators(driver, n, cut):
    q = driver.bw.SX
    basis = [(q(0, 0), 1), (q(0, 1), 1), (q(1, 0), 1), (q(-1, 0), 1)]
    # Columns in the basis 00,10,01,11
    rot = np.array([[1.0, 1.0, 0.0, 0.0], [0, 0, 1, 0], [0, 0, 0, 1], [1, -1, 0, 0]])
    rot[:, :2] /= np.sqrt(2.0)
    charge = np.rint(rot.T @ np.diag([-1.0, 0.0, 0.0, 1.0]) @ rot)
    names = "abcdefghijklmnop"
    units = np.eye(16).reshape(16, 4, 4)
    el = dict(zip(names, units, strict=True))
    el.update({"": np.eye(4), "Q": charge, "R": charge @ charge, "U": np.diag([1, 1, -1, -1])})
    size = cut + 1
    raise_b = np.diag(np.sqrt(np.arange(1, size)) / 2, 1)
    ph = {"": np.eye(size), "B": raise_b + raise_b.T, "W": np.diag(np.arange(size) + 0.5)}
    # A joint site lets a two-site sweep exchange electronic quantum
    # numbers without having to cross a neutral-only bond.
    combined = {name: np.kron(op, ph[""]) for name, op in el.items()}
    combined.update({name: np.kron(el[""], op) for name, op in ph.items()})
    driver.ghamil = driver.get_custom_hamiltonian(
        [[(label, size) for label, _ in basis]] * n, [combined] * n, orb_dependent_ops=""
    )
    T = np.zeros((4, 4, 4, 4))
    for bit in (1, 2):
        for a, b in np.ndindex(4, 4):
            if (a ^ b) & bit:
                T[a, a ^ bit, b, b ^ bit] = 1
    T = np.einsum("iajb,ic,ad,je,bf->cdef", T, rot, rot, rot, rot, optimize=True).reshape(16, 16)
    return [
        (names[i], names[j], T[i, j]) for i, j in zip(*np.nonzero(abs(T) > 1.0e-13), strict=True)
    ]


def build(driver, n, cut, penalty):
    hopping = operators(driver, n, cut)
    t, u, omega = 2.539, 10.06, 0.2 * np.sqrt(2)
    g = np.sqrt(0.115 * np.pi * omega / (2 * t))
    pos = np.zeros((n, 2))
    for i in range(n - 1):
        pos[i + 1] = pos[i] + [1.35, 1.46][i % 2] * np.array([np.sqrt(3), (-1) ** i]) / 2
    H, number, dipole = [driver.expr_builder() for _ in range(3)]
    for i in range(n):
        j = i
        H.add_term("U", [j], u / 4)
        H.add_term("W", [j], 0.2 if i in (0, n - 1) else omega)
        H.add_term("R", [j], penalty)
        number.add_term("R", [j], 1.0)
        dipole.add_term("Q", [j], pos[i, 0] - pos[-1, 0] / 2)
        for k in range(i):
            rij = np.linalg.norm(pos[i] - pos[k])
            H.add_term("QQ", [k, j], u / np.hypot(1.0, rij * u / 14.397) + 2 * penalty)
            number.add_term("QQ", [k, j], 2.0)
        if i == n - 1:
            continue
        H.add_term("BB", [j, j + 1], -omega)
        for a, b, w in hopping:
            H.add_term(a + b, [j, j + 1], -t * w)
            H.add_term(a + "B" + b, [j, j, j + 1], t * g * w)
            H.add_term(a + b + "B", [j, j + 1, j + 1], -t * g * w)
    H.add_term("B", [0, n - 1], [-1.204 * t * g, 1.204 * t * g])
    return [
        driver.get_mpo(b.finalize(adjust_order=False, fermionic_ops=""))
        for b in (H, number, dipole)
    ]


def run(a, scratch):
    core = import_module("pyblock2.driver.core")
    driver = core.DMRGDriver(
        scratch=scratch,
        symm_type=core.SymmetryTypes.SAny,
        n_threads=int(os.environ["OMP_NUM_THREADS"]),
        stack_mem=2 << 30,
    )
    driver.set_symmetry_groups("U1", "Z2")
    q = driver.bw.SX
    driver.initialize_system(n_sites=a.n, hamil_init=False, target=q(0, 0), vacuum=q(0, 0))
    H, charge, dip = build(driver, a.n, a.cut, 2.0)
    driver.bw.b.Random.rand_seed(a.seed)
    states = [
        driver.get_random_mps(tag=f"P{i}", bond_dim=max(a.bonds[0], 128), target=q(0, i))
        for i in range(2)
    ]
    for k, bond in enumerate(a.bonds):
        record = dict(n=a.n, cut=a.cut, bond=bond, seed=a.seed, sectors=[])
        for state in states:
            driver.dmrg(
                H,
                state,
                n_sweeps=6,
                bond_dims=[bond] * 6,
                noises=[1.0e-4 if k == 0 else 1.0e-6, 1.0e-6, 1.0e-8, 0.0, 0.0, 0.0],
                thrds=[1.0e-10] * 3 + [1.0e-13] * 3,
                tol=1.0e-10,
                iprint=1,
            )
            dims, dws, energies = driver.get_dmrg_results()
            val = driver.expectation(state, H, state)
            deviation = driver.expectation(state, charge, state)
            variance = driver.expectation(state, H, state, stacked_mpo=H) - val**2
            record["sectors"].append(
                dict(
                    penalized_variance=variance,
                    E=val - 2 * deviation,
                    charge2=deviation,
                    dims=dims.tolist(),
                    dws=dws.tolist(),
                    energies=energies.tolist(),
                )
            )
        record["gap"] = record["sectors"][1]["E"] - record["sectors"][0]["E"]
        record["strength"] = driver.expectation(states[1], dip, states[0]) ** 2
        print(json.dumps(record), flush=True)
        with (a.out / f"{bond}.json").open("x") as f:
            json.dump(record, f, allow_nan=False)
    driver.finalize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("n", type=int)
    parser.add_argument("cut", type=int)
    parser.add_argument("seed", type=int)
    parser.add_argument("bonds", type=int, nargs="+")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory() as root:
        run(args, root)
