"""Candidate model definitions. Reference processes never import this module."""

import numpy as np

from nqs_torch import HamiltonianDriver


def electronic_operators():
    """Ascending site order with alpha before beta in each local Fock state."""
    alpha = np.zeros((4, 4))
    beta = np.zeros((4, 4))
    alpha[1, 0] = alpha[3, 2] = beta[2, 0] = 1
    beta[3, 1] = -1
    return {
        "": np.eye(4),
        "c": alpha,
        "d": alpha.T,
        "C": beta,
        "D": beta.T,
        "N": np.diag([0, 0, 0, 1]),
        "n": np.diag([0, 1, 1, 2]),
    }


def make_model(case, *, sgf=False):
    model, sites, bonds = (case[key] for key in ("model", "sites", "bonds"))
    d = HamiltonianDriver()
    holstein = model == "holstein"
    if model in {"ising", "heisenberg"}:
        d.set_symmetry_groups("U1")
        sector = {} if model == "ising" else {0: 0}
    elif model == "bose":
        d.set_symmetry_groups("U1")
        sector = {0: case["particles"]}
    else:
        d.set_symmetry_groups("U1Fermi", "U1")
        sector = {0: case["particles"]}
        if not sgf:
            sector[1] = 0
    Q = d.Q
    d.initialize_system(sites * (2 if holstein else 1), sector=sector)
    b = d.expr_builder()
    paired = [i for edge in bonds for i in edge]
    directed = [i for a, z in bonds for i in (a, z, z, a)]
    if model in {"ising", "heisenberg"}:
        raising = np.array([[0, 0], [1, 0]])
        basis = [[(Q(-1), 1), (Q(1), 1)]] * sites
        z = np.diag([-1.0, 1.0])
        ops = [{"": np.eye(2), "Z": z, "P": raising, "M": raising.T, "X": raising + raising.T}]
        ops *= sites
        b.add_term("ZZ", paired, (-1 if model == "ising" else 0.25) * case["J"])
        if model == "ising":
            b.add_term("X", range(sites), -case["h"])
        else:
            phase = np.exp(1j * case["flux"]) if "flux" in case else 1.0
            b.add_term("PM", paired, 0.5 * case["J"] * phase)
            b.add_term("MP", paired, 0.5 * case["J"] * np.conj(phase))
        odd = ""
    elif model == "bose":
        number = np.arange(case["nmax"] + 1)
        raising = np.diag(np.sqrt(number[1:]), -1)
        basis = [[(Q(i), 1) for i in number]] * sites
        onsite = 0.5 * case["U"] * number * (number - 1) - case["mu"] * number
        ops = [
            {"": np.eye(len(number)), "E": raising, "F": raising.T, "V": np.diag(onsite)}
        ] * sites
        b.add_term("EF", directed, -case["t"]).add_term("V", range(sites), 1)
        odd = ""
    else:
        basis = [[(Q(0, 0), 1), (Q(1, 1), 1), (Q(1, -1), 1), (Q(2, 0), 1)]] * sites
        ops = [electronic_operators()] * sites
        b.add_term("cd", directed, -case["t"]).add_term("CD", directed, -case["t"])
        b.add_term("N", range(sites), case["U"])
        odd = "cdCD"
        if holstein:
            nph = case["nph"]
            raising = np.diag(np.sqrt(np.arange(1, nph)), -1)
            basis += [[(Q(), nph)]] * sites
            ops += [{"": np.eye(nph), "E": raising, "F": raising.T}] * sites
            b.add_term("EF", [j for i in range(sites, 2 * sites) for j in (i, i)], case["omega"])
            pairs = [j for i in range(sites) for j in (i, i + sites)]
            b.add_term("nE", pairs, case["g"]).add_term("nF", pairs, case["g"])
    d.ghamil = d.get_custom_hamiltonian(basis, ops)
    return d.get_hamiltonian(b.finalize(fermionic_ops=odd))
