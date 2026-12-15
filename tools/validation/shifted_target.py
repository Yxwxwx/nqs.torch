"""Small calibrated ST-NQS experiments. JSON lines include every trial, including misses."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from math import sqrt

import numpy as np
import torch
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import ExcitedVMC
from nqs_torch.estimator import SpinSquaredOperator, estimate_shifted_target
from nqs_torch.models import NNBF, MLPPhase, SpinAdaptedNNBF, Transformer
from nqs_torch.objective import ShiftedTarget
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import ExactSum, GuidedMixture
from nqs_torch.vqs import MultiState

R, C = torch.float64, torch.complex128


def hamiltonian(h1, g2, offset, ne):
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(len(h1), target=driver.Q(ne, 0))
    return driver.get_qc_hamiltonian(h1e=h1, g2e=g2, ecore=offset)


def hubbard(square=False):
    levels = [0.2, 0.0, -0.13]
    if square:
        levels.append(0.31)
    h = np.diag(levels)
    bonds = ((0, 1), (0, 2), (1, 3), (2, 3)) if square else ((0, 1), (1, 2))
    for i, j in bonds:
        h[i, j] = h[j, i] = -1.0
    interaction = np.zeros((*h.shape, *h.shape))
    for i in range(len(h)):
        interaction[i, i, i, i] = 2.0
    return hamiltonian(h, interaction, 0.375, 2)


class Table(nn.Module):
    """Complete complex test coordinates with one exact, movable node."""

    amplitude_supports_row_scale = True

    def __init__(self, space):
        super().__init__()
        self.space = space
        values = torch.randn((space.index.dimension, 2), dtype=R)
        values[0] = 0
        self.values = nn.Parameter(values)

    def amplitude(self, x, *, log_scale):
        return torch.view_as_complex(self.values)[self.space.index.rank(x)] * torch.exp(
            -torch.as_tensor(log_scale, device=x.device, dtype=R)
        )

    def forward(self, x):
        return self.amplitude(x, log_scale=0.0).log()


class Correlator(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(n, 5), nn.Tanh(), nn.Linear(5, 1)).double()

    def forward(self, x):
        return self.layers(x.double()).flatten()


def network(space, kind, seed):
    torch.manual_seed(seed)
    if kind == "table":
        return Table(space)
    if kind == "plain":
        return Correlator(len(space.dims))
    if kind == "nnbf":
        return NNBF(space, hidden_sizes=(6,), complex_phase=True)
    if kind == "sa":
        return SpinAdaptedNNBF(space, two_s=0, hidden_sizes=(6,), dtype=R)
    if kind in ("site", "mlp"):
        phase = None if kind == "site" else MLPPhase(space.dims, hidden_sizes=(16,), dtype=R)
        torch.manual_seed(seed)
        return Transformer(
            space,
            d_model=8,
            n_heads=2,
            n_layers=1,
            dim_feedforward=12,
            complex_phase=True,
            phase_model=phase,
            dtype=R,
        )
    import quimb.tensor as qtn

    from nqs_torch.models import NeuralTensorNetwork, ProductWavefunction, TensorNetworkWavefunction

    if kind == "peps":
        graph = qtn.PEPS.rand(2, 2, bond_dim=2, phys_dim=4, seed=47, dtype="float64")
        return NeuralTensorNetwork(
            space,
            graph,
            site_inds=graph.site_inds,
            hidden_size=4,
            trainable=True,
            memory_budget_bytes=128 << 20,
        )
    if kind != "mps":
        raise ValueError(kind)
    rng = np.random.default_rng(27)
    tensors = [
        qtn.Tensor(rng.standard_normal(shape), inds=inds)
        for shape, inds in [
            ((4, 2), ("a", "u")),
            ((2, 4, 2), ("u", "b", "v")),
            ((2, 4), ("v", "c")),
        ]
    ]
    base = TensorNetworkWavefunction(
        space,
        qtn.TensorNetwork(tensors),
        site_inds=("a", "b", "c"),
        trainable=True,
        memory_budget_bytes=128 << 20,
    )
    return ProductWavefunction(base, Correlator(3))


def basis(h):
    return h.index.unrank(torch.arange(h.index.dimension))


def spin_square(h):
    states = basis(h)
    diag, offsets, neighbors, values = SpinSquaredOperator(h.space).connections(states)
    rows = torch.arange(len(states)).repeat_interleave(offsets.diff())
    spin = diag.diag()
    spin[rows, h.index.rank(neighbors)] = values
    return spin


def molecular(count, bond):
    from pyscf import fci, gto, scf

    from nqs_torch._pyscf.ao2mo import integrals

    atoms = [("H", (0, 0, j * bond)) for j in range(count)]
    mol = gto.M(atom=atoms, basis="6-31g" if count == 2 else "sto-3g", verbose=0)
    mf = scf.RHF(mol).run()
    assert mf.converged
    n, ne, _, offset, h1, g2, _ = integrals.get_rhf_integrals(mf, g2e_symm=8)
    h = hamiltonian(h1, g2, offset, ne)
    # Diagonalize the full Ms=0 sector with PySCF. Permute grouped spins
    # into interleaved spin-orbitals before comparing any overlaps.
    solver = fci.direct_spin1.FCI(mol)
    energies, vectors = solver.kernel(h1, g2, n, ne, nroots=h.index.dimension)
    na = ne // 2

    def address(bits):
        return fci.cistring.str2addr(n, na, sum(value << i for i, value in enumerate(bits)))

    indices = []
    for row in basis(h).tolist():
        up = [s & 1 for s in row]
        dn = [s >> 1 for s in row]
        swaps = sum(b * sum(up[j + 1 :]) for j, b in enumerate(dn))
        indices.append((address(up), address(dn), (-1) ** swaps))
    selected = [
        (float(e + offset), [sign * vec[i, j] for i, j, sign in indices])
        for e, vec in zip(energies, vectors, strict=True)
        if abs(fci.spin_op.spin_square0(vec, n, ne)[0]) < 1e-8
    ]
    levels = torch.tensor([e for e, _ in selected], dtype=R)
    refs = torch.tensor([v for _, v in selected], dtype=R).T
    dense = torch.from_numpy(h.to_scipy_csr().toarray())
    spin = spin_square(h)
    mismatch = float((dense @ refs - refs * levels).abs().max())
    assert mismatch < 2e-10 and (spin @ refs).abs().max() < 2e-9
    return h, levels, refs.to(C), mismatch


@torch.no_grad()
def wave(model, x):
    logs = model(x)
    psi = (logs - logs.real.max()).exp().to(C)
    return psi / psi.norm()


def trial(h, levels, vectors, index, kind, seed, alpha, steps, mode, system):
    mc = mode != "exact_sum"
    dense = torch.from_numpy(h.to_scipy_csr().toarray())
    spin = spin_square(h)
    commutator = float((dense @ spin - spin @ dense).abs().max())
    assert commutator < 2e-10
    molecule = system.startswith("H")
    torch.manual_seed(seed)
    model = (
        SpinAdaptedNNBF(h.space, two_s=0, hidden_sizes=(16,), n_orbital_sets=2, dtype=R)
        if molecule
        else network(h.space, kind, seed)
    )
    omega = float(torch.lerp(levels[index - 1], levels[index], alpha))
    cluster = (levels - levels[index]).abs() < 1e-9
    gap = float((levels[~cluster] - levels[index]).abs().min())
    lr = 0.08 if kind == "table" else 0.046
    if molecule or alpha != 0.5:
        lr = 0.18 * min(omega - float(levels[index - 1]), float(levels[index]) - omega)
    ridge = 1e-5 if kind == "table" else 0.001
    sampling = (
        GuidedMixture(mode=mode, guide_strength=0.1, n_chains=32, n_discard=16)
        if mc
        else ExactSum()
    )
    state = MultiState(h.space, model=model, sampling=sampling, n_samples=128, seed=seed + 2000)
    engine = ExcitedVMC(
        h,
        state=state,
        objective=ShiftedTarget(omega),
        preconditioner=MinSR(ridge),
        optimizer=torch.optim.SGD(model.parameters(), lr=lr),
    )
    x = basis(h)
    ref = vectors[:, cluster]
    psi = wave(model, x)

    def fidelity(psi):
        return float((ref.mH @ psi).abs().square().sum())

    trajectory = [fidelity(psi)]
    dispersion = float(1 - psi.sgn().mean().abs())
    times = []
    checks = []
    iterations = []
    coverage = []
    error = None
    for _ in range(steps):
        start = time.perf_counter()
        try:
            record = engine.step()
        except (RuntimeError, ValueError, ArithmeticError) as exc:
            error = str(exc)
            break
        times.append(time.perf_counter() - start)
        iterations.append(record.solver_iterations)
        coverage.append(
            {
                key: record.diagnostics[key]
                for key in (
                    "sampling_mode",
                    "n_distinct_physical_rows_global",
                    "ket_rows_local",
                    "physical_ess",
                    "action_ess",
                    "low_ess",
                )
            }
        )
        start = time.perf_counter()
        psi = wave(model, x)
        trajectory.append(fidelity(psi))
        checks.append(time.perf_counter() - start)
        if trajectory[-1] > 1 - (1e-10 if kind == "table" else 1e-8):
            break
    start = time.perf_counter()
    exact = MultiState(h.space, model=model, sampling=ExactSum())
    result = estimate_shifted_target(h, exact, omega=omega, spectrum=levels, target_index=index)
    hits = error is None and trajectory[-1] >= 0.999 and sqrt(result.variance_phys) <= 0.05 * gap
    report = dict(
        system=system,
        seed=seed,
        kind=kind,
        mc=mc,
        sampling=mode,
        coverage=coverage,
        omega=omega,
        alpha=alpha,
        lr=lr,
        ridge=ridge,
        samples=128 if mc else len(x),
        dimension=len(x),
        target=index,
        levels=levels.tolist(),
        error=error,
        steps=len(times),
        initial_phase_dispersion=dispersion,
        overlap=trajectory[-1],
        fidelity=trajectory,
        hit=hits,
        gap=gap,
        abs_error=abs(result.physical_energy - float(levels[index])),
        spin_square=float(torch.vdot(psi, spin.to(C) @ psi).real),
        commutator=commutator,
        nearest=int((levels - result.physical_energy).abs().argmin()),
        training_seconds=sum(times),
        cold_step_seconds=times[0] if times else None,
        independent_seconds=sum(checks) + time.perf_counter() - start,
        solver_iterations=iterations,
        parameters=sum(p.numel() for p in model.parameters()),
        evaluation=asdict(result),
    )
    if kind == "table" and seed == 734 and alpha == 0.5 and not mc:
        assert trajectory[-1] > 1 - 1e-7
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models", nargs="+", default=["table", "plain", "nnbf", "sa", "site", "mlp"]
    )
    parser.add_argument("--molecules", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[734])
    parser.add_argument("--alpha", type=float, nargs="+", default=[0.5])
    parser.add_argument("--steps", type=int, default=100)
    route = parser.add_mutually_exclusive_group()
    route.add_argument(
        "--mc", dest="mode", action="store_const", const="auto", help="guided auto sampling"
    )
    route.add_argument(
        "--importance",
        dest="mode",
        action="store_const",
        const="importance",
        help="IID full-sector guide",
    )
    parser.set_defaults(mode="exact_sum")
    args = parser.parse_args()
    if args.molecules:
        for count, bond in ((2, 0.74), (4, 1.2), (4, 1.8)):
            h, levels, vectors, err = molecular(count, bond)
            for seed in args.seeds:
                for alpha in args.alpha:
                    result = trial(
                        h,
                        levels,
                        vectors,
                        1,
                        "sa",
                        seed,
                        alpha,
                        args.steps,
                        args.mode,
                        f"H{count}@{bond}",
                    )
                    print(json.dumps(dict(result, fci_matrix_error=err)), flush=True)
    else:
        for kind in args.models:
            h = hubbard(kind == "peps")
            levels, vectors = torch.linalg.eigh(
                torch.as_tensor(h.to_scipy_csr().toarray(), dtype=C)
            )
            for seed in args.seeds:
                for alpha in args.alpha:
                    print(
                        json.dumps(
                            trial(
                                h,
                                levels,
                                vectors,
                                2,
                                kind,
                                seed,
                                alpha,
                                args.steps,
                                args.mode,
                                "square" if kind == "peps" else "chain",
                            )
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
