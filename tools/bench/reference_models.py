"""Build independent block2 and NetKet references from the physical case catalog."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np


def netket_operator(case):
    import jax
    import netket as nk

    jax.config.update("jax_enable_x64", True)
    n, model = case["sites"], case["model"]
    graph = nk.graph.Graph(edges=[tuple(e) for e in case["bonds"]], n_nodes=n)
    if model == "ising":
        hi = nk.hilbert.Spin(0.5, N=n, inverted_ordering=False)
        return nk.operator.Ising(hi, graph, h=case["h"], J=-case["J"], dtype=np.float64)
    if model == "heisenberg":
        hi = nk.hilbert.Spin(0.5, N=n, total_sz=0, inverted_ordering=False)
        if "flux" not in case:
            return nk.operator.Heisenberg(
                hi, graph, J=case["J"] / 4, sign_rule=False, dtype=np.float64
            )
        phase = np.exp(1j * case["flux"])
        bond = case["J"] * np.array(
            [
                [0.25, 0, 0, 0],
                [0, -0.25, phase.conjugate() / 2, 0],
                [0, phase / 2, -0.25, 0],
                [0, 0, 0, 0.25],
            ],
            dtype=np.complex128,
        )
        return nk.operator.LocalOperator(
            hi, [bond] * len(case["bonds"]), case["bonds"], dtype=np.complex128
        )
    if model == "hubbard":
        hi = nk.hilbert.SpinOrbitalFermions(n, s=0.5, n_fermions_per_spin=(n // 2, n // 2))
        return nk.operator.FermiHubbardJax(hi, graph, t=case["t"], U=case["U"], dtype=np.float64)
    hi = nk.hilbert.Fock(n_max=case["nmax"], n_particles=case["particles"], N=n)
    return nk.operator.BoseHubbard(
        hi, graph, U=case["U"], J=case["t"], mu=case["mu"], dtype=np.float64
    )


def netket_basis(case, operator):
    """Map NetKet states to lexicographic site labels and Fock permutation phases."""
    states = np.asarray(operator.hilbert.all_states()).astype(np.int64)
    phase = np.ones(len(states))
    if case["model"] == "hubbard":
        alpha, beta = np.split(states, 2, axis=1)
        inversions = (alpha * (beta.cumsum(1) - beta)).sum(1)
        phase = 1 - 2 * (inversions % 2)
        states = alpha + 2 * beta
    elif case["model"] in {"ising", "heisenberg"}:
        states = (states + 1) // 2
    perm = np.lexsort(states.T[::-1])
    return perm, states[perm], phase[perm]


def hubbard_dmrg(case, seed, tolerance, oracle):
    """Time SZ state-averaged DMRG, then verify its expanded vectors in the ED basis."""
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes
    from science import diagnostics

    n, k = case["sites"], case["k"]
    bond_dim, n_sweeps = 128, 8
    with TemporaryDirectory(prefix="hubbard-dmrg-") as scratch:
        start = perf_counter()
        driver = DMRGDriver(
            scratch=scratch,
            symm_type=SymmetryTypes.SZ,
            n_threads=int(os.environ["OMP_NUM_THREADS"]),
        )
        driver.bw.b.Random.rand_seed(seed)
        driver.initialize_system(n_sites=n, n_elec=case["particles"], spin=0)
        expr = driver.expr_builder()
        both = [i for a, b in case["bonds"] for i in (a, b, b, a)]
        expr.add_term("cd", both, -case["t"]).add_term("CD", both, -case["t"])
        expr.add_term("cdCD", [i for i in range(n) for _ in range(4)], case["U"])
        mpo = driver.get_mpo(expr.finalize(fermionic_ops="cdCD"), iprint=0)
        built = perf_counter()
        mps = driver.get_random_mps(tag="KET", nroots=k, bond_dim=bond_dim)
        initialized = perf_counter()
        energies = np.asarray(
            driver.dmrg(
                mpo,
                mps,
                n_sweeps=n_sweeps,
                tol=1e-12,
                bond_dims=[bond_dim],
                noises=[0.0],
                thrds=[1e-22],
                iprint=0,
                store_wfn_spectra=False,
            )
        )
        solved = perf_counter()
        _, discarded, history = driver.get_dmrg_results()
        if not oracle:
            op = netket_operator(case)
            perm, basis, phase = netket_basis(case, op)
            matrix = op.to_sparse().tocsr()[perm, :][:, perm]
            oracle.update(
                matrix=matrix.multiply(phase[:, None] * phase[None, :]).tocsr(),
                determinants=basis.tolist(),
            )
        verify_start = perf_counter()
        vectors = np.column_stack(
            [
                driver.get_csf_coefficients(
                    driver.split_mps(mps, i, f"ROOT{i}"),
                    cutoff=0.0,
                    given_dets=oracle["determinants"],
                    iprint=0,
                )[1]
                for i in range(k)
            ]
        )
        order = energies.argsort()
        stats = diagnostics(oracle["matrix"], energies[order], vectors[:, order])
        assert max(stats["residuals"]) <= tolerance and stats["orthogonality"] <= 1e-9, stats
        return {
            **stats,
            "milliseconds": 1000 * (solved - start),
            "model_mpo_ms": 1000 * (built - start),
            "mps_initialization_ms": 1000 * (initialized - built),
            "sweeps_ms": 1000 * (solved - initialized),
            "global_validation_ms": 1000 * (perf_counter() - verify_start),
            "dimensions": len(vectors),
            "dtype": vectors.dtype.name,
            "bond_dim": bond_dim,
            "sweeps": len(history),
            "max_discarded_weight": float(max(discarded)),
        }


def dmrg(case, name):
    from pyblock2.driver.core import DMRGDriver, MPOAlgorithmTypes, SymmetryTypes

    n, model = case["sites"], case["model"]
    bosonic = model == "bose"
    mode = SymmetryTypes.SAny if bosonic else SymmetryTypes.SZ
    scratch = Path(os.environ["TMPDIR"]) / f"block2-{name}"
    driver = DMRGDriver(
        scratch=str(scratch), symm_type=mode, n_threads=int(os.environ.get("OMP_NUM_THREADS", 1))
    )
    driver.set_random_seed(193) if hasattr(
        driver, "set_random_seed"
    ) else driver.bw.b.Random.rand_seed(193)
    q = driver.bw.SX
    if bosonic:
        driver.set_symmetry_groups("U1")
        q = driver.bw.SX
        driver.initialize_system(
            n_sites=n, vacuum=q(0), target=q(case["particles"]), hamil_init=False
        )
        nums = np.arange(case["nmax"] + 1)
        plus = np.diag(np.sqrt(nums[1:]), -1)
        basis = [[(q(int(i)), 1) for i in nums]] * n
        ops = [{"": np.eye(len(nums)), "E": plus, "F": plus.T, "N": np.diag(nums)}] * n
    else:
        driver.initialize_system(n_sites=2 * n, n_elec=case["particles"], spin=0)
        creation = []
        for spin in range(2):
            mat = np.zeros((4, 4))
            for ket in range(4):
                bit = 1 << spin
                if not ket & bit:
                    mat[ket | bit, ket] = (-1) ** ((ket & (bit - 1)).bit_count())
            creation.append(mat)
        a, b = creation
        basis = [[(q(i.bit_count(), (i & 1) - (i >> 1), 0), 1) for i in range(4)]] * n
        ops = [{"": np.eye(4), "c": a, "d": a.T, "C": b, "D": b.T}] * n
        dim = case["nph"]
        bdag = np.diag(np.sqrt(np.arange(1, dim)), -1)
        basis += [[(q(0, 0, 0), dim)]] * n
        ops += [{"": np.eye(dim), "E": bdag, "F": bdag.T}] * n
    driver.ghamil = driver.get_custom_hamiltonian(basis, ops)
    b = driver.expr_builder()
    both = [i for a, z in case["bonds"] for i in (a, z, z, a)]
    if bosonic:
        b.add_term("EF", both, -case["t"])
        b.add_term("NN", [j for i in range(n) for j in (i, i)], case["U"] / 2)
        b.add_term("N", list(range(n)), -(case["mu"] + case["U"] / 2))
        odd = ""
    else:
        b.add_term("cd", both, -case["t"]).add_term("CD", both, -case["t"])
        b.add_term("cdCD", [i for i in range(n) for _ in range(4)], case["U"])
        b.add_term("EF", [i + n for i in range(n) for _ in range(2)], case["omega"])
        triples = [j for i in range(n) for j in (i, i, i + n)]
        for name in ("cdE", "cdF", "CDE", "CDF"):
            b.add_term(name, triples, case["g"])
        odd = "cdCD"
    mpo = driver.get_mpo(
        b.finalize(adjust_order=True, fermionic_ops=odd), algo_type=MPOAlgorithmTypes.FastBipartite
    )
    mps = driver.get_random_mps(tag="NQS_REFERENCE", bond_dim=250, nroots=1)
    energy = driver.dmrg(
        mpo,
        mps,
        n_sweeps=10,
        bond_dims=[250] * 4 + [500] * 6,
        noises=[1e-4] * 4 + [1e-5] * 4 + [0] * 2,
        thrds=[1e-10] * 8 + [1e-11] * 2,
        dav_max_iter=35,
        iprint=1,
    )
    return float(energy)


def _compositions(sites, total, cap):
    if sites == 0:
        if total == 0:
            yield ()
        return
    for i in range(max(0, total - cap * (sites - 1)), min(total, cap) + 1):
        for tail in _compositions(sites - 1, total - i, cap):
            yield (i, *tail)


def _bose_sparse(case):
    from scipy.sparse import coo_matrix, diags

    n, cap = case["sites"], case["nmax"]
    x = np.asarray(list(_compositions(n, case["particles"], cap)), dtype=np.int64)
    stride = (cap + 1) ** np.arange(n - 1, -1, -1)
    codes = x @ stride
    energies = ((case["U"] / 2) * x * (x - 1) - case["mu"] * x).sum(1)
    rows, cols, values = [], [], []
    for i, j in [edge for a, b in case["bonds"] for edge in ((a, b), (b, a))]:
        r = np.flatnonzero((x[:, i] > 0) & (x[:, j] < cap))
        c = np.searchsorted(codes, codes[r] - stride[i] + stride[j])
        rows.append(r)
        cols.append(c)
        values.append(-case["t"] * np.sqrt(x[r, i] * (x[r, j] + 1)))
    d = len(x)
    return (
        diags(energies, format="csr")
        + coo_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=(d, d)
        ).tocsr()
    )


def _holstein_sparse(case):
    from scipy.sparse import csr_matrix, diags, eye, kron

    n, dim = case["sites"], case["nph"]
    d_full = 1 << (2 * n)
    codes = np.arange(d_full)
    creators = []
    for mode in range(2 * n):
        bit = 1 << (2 * n - mode - 1)
        empty = codes[(codes & bit) == 0]
        parity = np.array([int(x // (2 * bit)).bit_count() % 2 for x in empty])
        creators.append(csr_matrix((1 - 2 * parity, (empty | bit, empty)), shape=(d_full, d_full)))
    numbers = [(c @ c.T).diagonal() for c in creators]
    electrons = diags(sum(case["U"] * numbers[2 * i] * numbers[2 * i + 1] for i in range(n)))
    for i, j in case["bonds"]:
        for spin in (0, 1):
            op = creators[2 * i + spin] @ creators[2 * j + spin].T
            electrons -= case["t"] * (op + op.T)
    wanted = case["particles"] // 2
    keep = np.flatnonzero((sum(numbers[::2]) == wanted) & (sum(numbers[1::2]) == wanted))
    d_ph = dim**n
    x = np.arange(d_ph)[:, None] // (dim ** np.arange(n - 1, -1, -1)) % dim
    h = kron(electrons.tocsr()[keep, :][:, keep], eye(d_ph), format="csr")
    h += kron(eye(len(keep)), diags(case["omega"] * x.sum(1)), format="csr")
    ladder = diags(np.sqrt(np.arange(1, dim)), 1, shape=(dim, dim))
    for i in range(n):
        disp = kron(kron(eye(dim**i), ladder + ladder.T), eye(dim ** (n - 1 - i)))
        density = diags(case["g"] * (numbers[2 * i] + numbers[2 * i + 1])[keep])
        h += kron(density, disp, format="csr")
    return h


def independent_tutorial_matrix(case):
    return _bose_sparse(case) if case["model"] == "bose" else _holstein_sparse(case)
