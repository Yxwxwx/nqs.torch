"""General excited-state VMC across three ansatz families and both Route A / Route B.

Demonstrates the exact same 3-orbital, 2-electron (Ms=0) electronic Hubbard
Hamiltonian with:
  1. Physical backflow (NNBF),
  2. Autoregressive Transformer,
  3. Tensor-network x neural hybrid (TensorNetworkWavefunction + ProductWavefunction),
solved identically by Route A (OverlapPenalty + sequential deflation) and
Route B (Natural Excited States, NES), with both ExactSum and Monte Carlo
sampling (GuidedMixture / NESMetropolis).

Run:
    .venv/bin/python examples/excited_states.py --ansatz all --route both
"""

from __future__ import annotations

import argparse
import math

import numpy as np
import torch
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import ExcitedVMC
from nqs_torch.estimator import OneBodyOperator, estimate_subspace
from nqs_torch.memory import MemoryPolicy
from nqs_torch.models import NNBF, StateCollection, Transformer
from nqs_torch.objective import NES, OverlapPenalty
from nqs_torch.sampler import ExactSum, GuidedMixture, NESMetropolis
from nqs_torch.vqs import MultiState


def make_hamiltonian():
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(3, target=driver.Q(2, 0))
    h1 = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, -1.0], [0.0, -1.0, 0.0]])
    g2 = np.zeros((3,) * 4)
    i = np.arange(3)
    g2[i, i, i, i] = 2.0
    return driver.get_qc_hamiltonian(h1e=h1, g2e=g2)


class Correlator(nn.Module):
    """Ordinary PyTorch module returning complex log amplitudes [B]."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(12, 8), nn.Tanh(), nn.Linear(8, 2)).double()

    def forward(self, x):
        features = torch.nn.functional.one_hot(x, 4).double().flatten(1)
        logabs, phase = self.net(features).unbind(-1)
        return torch.complex(logabs, phase)


class NonlinearPhaseMLP(nn.Module):
    """Many-body phase network for autoregressive Transformer wavefunctions.

    The default 1-body additive phase cannot represent multi-site fermionic sign
    structure, and tiny initial phases sit near a real-Hamiltonian saddle point.
    Passing a small nonlinear phase head with O(pi) initial spread keeps the
    solver and driver completely ansatz-agnostic.
    """

    def __init__(self, n_sites: int, hidden: int = 16, init_phase_std: float = math.pi):
        super().__init__()
        self.fc1 = nn.Linear(4 * n_sites, hidden, dtype=torch.float64)
        self.fc2 = nn.Linear(hidden, 1, dtype=torch.float64)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=init_phase_std / math.sqrt(hidden))
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = torch.nn.functional.one_hot(x.long(), 4).to(self.fc1.weight.dtype).flatten(1)
        return self.fc2(torch.tanh(self.fc1(features))).squeeze(-1)


def make_model(H, kind: str, seed: int) -> nn.Module:
    torch.manual_seed(seed)
    if kind == "physical":
        return NNBF(
            H.space,
            hidden_sizes=(8,),
            n_determinants=2,
            complex_phase=True,
            dtype=torch.float64,
        )
    if kind == "transformer":
        return Transformer(
            H.space,
            d_model=16,
            n_heads=2,
            n_layers=1,
            dim_feedforward=32,
            complex_phase=True,
            phase_model=NonlinearPhaseMLP(len(H.space.dims), hidden=16, init_phase_std=math.pi),
            dtype=torch.float64,
        )
    if kind == "tn_hybrid":
        import quimb.tensor as qtn

        from nqs_torch.models import ProductWavefunction, TensorNetworkWavefunction

        rng = np.random.default_rng(seed)
        tn = qtn.TensorNetwork(
            [
                qtn.Tensor(rng.normal(size=(4, 2)), inds=("s0", "b0")),
                qtn.Tensor(rng.normal(size=(2, 4, 2)), inds=("b0", "s1", "b1")),
                qtn.Tensor(rng.normal(size=(2, 4)), inds=("b1", "s2")),
            ]
        )
        base = TensorNetworkWavefunction(
            H.space,
            tn,
            site_inds=("s0", "s1", "s2"),
            trainable=True,
            memory_budget_bytes=128 << 20,
        )
        return ProductWavefunction(base, Correlator())
    raise ValueError(f"unknown ansatz kind: {kind!r}")


def run_route_a(H, kind: str, *, n_roots: int, n_steps: int, ed_vals, use_mc: bool):
    # Toy-system teaching shift from known ED spectral width + margin
    beta = float(ed_vals[-1] - ed_vals[0]) + 0.5
    references = []
    for root in range(n_roots):
        family = StateCollection([make_model(H, kind, seed=100 + root)])
        sampling = (
            GuidedMixture(
                guide=H.space.constrained_proposal,
                guide_strength=1e-2,
                mode="auto",
                n_chains=32,
                n_discard=16,
            )
            if use_mc
            else ExactSum()
        )
        state = MultiState(
            H.space,
            model=family,
            sampling=sampling,
            n_samples=256,
            seed=100 + root,
            memory=MemoryPolicy(budget_bytes=2 << 30),
        )
        objective = OverlapPenalty(references=references, beta=beta)
        lr = 0.01 if kind == "transformer" else 0.02
        optimizer = torch.optim.Adam(family.parameters(), lr=lr)
        engine = ExcitedVMC(H, state=state, objective=objective, optimizer=optimizer)
        engine.run(n_steps=n_steps)
        references.append(state.freeze(index=0))
    return estimate_subspace(H, states=references, sampling=ExactSum(), measure_spin=True)


def run_route_b(H, kind: str, *, n_roots: int, n_steps: int, use_mc: bool):
    family = StateCollection([make_model(H, kind, seed=200 + root) for root in range(n_roots)])
    sampling = (
        NESMetropolis(
            guide=H.space.constrained_proposal,
            guide_strength=1e-2,
            mode="guided",
            n_chains=32,
            n_discard=16,
        )
        if use_mc
        else ExactSum()
    )
    state = MultiState(
        H.space,
        model=family,
        sampling=sampling,
        n_samples=256,
        seed=307,
        memory=MemoryPolicy(budget_bytes=2 << 30),
    )
    engine = ExcitedVMC(
        H,
        state=state,
        objective=NES(energy_reduction="sum"),
        optimizer=torch.optim.Adam(family.parameters(), lr=0.02),
    )
    engine.run(n_steps=n_steps)
    dipole = OneBodyOperator(H.space, np.diag([-1.0, 0.0, 1.0]))
    return estimate_subspace(
        H,
        states=family,
        sampling=ExactSum(),
        observables={"dipole": dipole},
        measure_spin=True,
    )


def main():
    parser = argparse.ArgumentParser(description="General excited-state VMC demonstration.")
    parser.add_argument(
        "--ansatz",
        choices=("physical", "transformer", "tn_hybrid", "all"),
        default="physical",
    )
    parser.add_argument("--route", choices=("a", "b", "both"), default="both")
    parser.add_argument("--n-roots", type=int, default=3)
    parser.add_argument("--n-steps", type=int, default=250)
    parser.add_argument("--mc", action="store_true", help="Use GuidedMixture / NESMetropolis.")
    args = parser.parse_args()

    H = make_hamiltonian()
    ref = H.diagonalize(k=args.n_roots, representation="dense")
    ed = ref.eigenvalues.numpy()
    print(f"3-orbital 2e (Ms=0) Hubbard ED lowest {args.n_roots} roots: {np.round(ed, 6)}")

    kinds = ("physical", "transformer", "tn_hybrid") if args.ansatz == "all" else (args.ansatz,)
    for kind in kinds:
        if kind == "tn_hybrid":
            try:
                import quimb.tensor  # noqa: F401
            except ImportError:
                print("Skipping tn_hybrid (optional tensor-network extra 'quimb' not installed).")
                continue
        if args.route in ("a", "both"):
            res_a = run_route_a(
                H, kind, n_roots=args.n_roots, n_steps=args.n_steps, ed_vals=ed, use_mc=args.mc
            )
            err_a = res_a.energies.numpy() - ed
            print(
                f"[{kind} | Route A] E={np.round(res_a.energies.numpy(), 6)} "
                f"err={np.round(err_a, 6)} S^2={np.round(res_a.spin_squared.numpy(), 4)} "
                f"res={np.round(res_a.physical_residual_norms.numpy(), 4)}"
            )
        if args.route in ("b", "both"):
            res_b = run_route_b(H, kind, n_roots=args.n_roots, n_steps=args.n_steps, use_mc=args.mc)
            err_b = res_b.energies.numpy() - ed
            print(
                f"[{kind} | Route B] E={np.round(res_b.energies.numpy(), 6)} "
                f"err={np.round(err_b, 6)} S^2={np.round(res_b.spin_squared.numpy(), 4)} "
                f"gram={np.round(res_b.gram_eigenvalues.numpy(), 4)}"
            )


if __name__ == "__main__":
    main()
