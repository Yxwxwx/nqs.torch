"""Odd electrons in adjacent spinors. Run the independent MC readout after fitting.

    python examples/kramers_marginal_nes.py --steps 2 --audit quick
    torchrun --standalone --nproc-per-node=2 examples/kramers_marginal_nes.py --steps 160 --audit full
    python examples/kramers_marginal_nes.py --h2s 4 --steps 120 --audit full
    python examples/kramers_marginal_nes.py --input H2S-5-1.npz --steps 10 --no-ed

Only --h2s needs PySCF. --ed is a separate, read-only mode for a tiny system.
"""

import argparse
import os
from math import comb
from pathlib import Path
from typing import cast

import numpy as np
import torch
import torch.distributed as dist
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import ExcitedVMC
from nqs_torch.kramers import check_kramers_hamiltonian
from nqs_torch.memory import MemoryPolicy
from nqs_torch.models import KramersAdaptedNNBF
from nqs_torch.objective import NES
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import QuaternionicMetropolis
from nqs_torch.vqs import MultiState

LAYOUT = "adjacent:T(p)=pbar,T(pbar)=-p;chemist-s1"


def hund(detuning=0.0, alpha=0.01, remote=1.0):
    """Three electrons, scalar crossing and a controllable one-body SOC."""
    h = np.diag(np.repeat([0.0, 0.3, 0.7 + detuning], 2)).astype(complex)
    h[0, 4], h[1, 5] = 1j * alpha, -1j * alpha
    h[0, 3] = h[1, 2] = 0.7j * alpha * remote
    h[2, 5], h[3, 4] = 0.6 * alpha * remote, -0.6 * alpha * remote
    h += np.triu(h, 1).conj().T
    g = np.zeros((6,) * 4, complex)
    for p, q in np.ndindex(3, 3):
        for i, j in np.ndindex(2, 2):
            g[2 * p + i, 2 * q + i, 2 * q + j, 2 * p + j] = 0.5 if p == q else 0.1
    return h, g, 0.0, 3


def h2s(ncas=4, soc=1.0):
    """Distorted H2S+, one-body X2C and bare Coulomb. Energies in Hartree."""
    from pyscf import ao2mo, gto, scf
    from pyscf.scf.hf import SCF

    mol = gto.M(
        atom="S 0 0 0; H 1.32 0 0; H -0.11 1.42 0",
        basis="cc-pvdz",
        unit="Angstrom",
        charge=1,
        spin=1,
        symmetry=False,
        verbose=0,
    )
    mf = cast(SCF, scf.ROHF(mol).sfx2c1e())
    mf.conv_tol = 1.0e-11
    mf.kernel()
    if not mf.converged or mf.mo_coeff is None or mf.mo_occ is None or ncas not in (4, 5):
        raise ValueError("need converged 4 or 5 orbital H2S+ input")
    mo = np.array(mf.mo_coeff, copy=True)
    mo[:, mo[np.abs(mo).argmax(0), np.arange(mo.shape[1])] < 0] *= -1
    stop = np.count_nonzero(mf.mo_occ) + 2
    ncore = stop - ncas
    core, c = mo[:, :ncore], mo[:, ncore:stop]
    np.testing.assert_allclose(mo.T @ mf.get_ovlp() @ mo, np.eye(mo.shape[1]), atol=1e-10, rtol=0)
    np.testing.assert_equal(mf.mo_occ[:ncore], 2.0)
    ao = mol.GHF().x2c().get_hcore()
    n = mol.nao
    j = np.kron([[0, -1], [1, 0]], np.eye(n))
    tr = j @ ao.conj() @ j.T
    defects = [float(np.max(abs(ao - m))) for m in (tr, ao.conj().T)]
    if defects[0] > 1e-8 or defects[1] > 1e-10:
        raise ValueError(f"invalid X2C core {defects}")
    print(f"Raw X2C time reversal defect {defects[0]:.3g}, Hermiticity defect {defects[1]:.3g}")
    ao = (ao + tr + ao.conj().T + tr.conj().T) / 4
    h0 = (ao[:n, :n] + ao[n:, n:]).real / 2
    density = core @ core.T
    vj, vk = mf.get_jk(dm=density)
    potential = 2 * np.asarray(vj) - np.asarray(vk)
    ecore = float(mol.energy_nuc() + np.trace(density @ (2 * h0 + potential)))
    eff = c.T @ (h0 + potential) @ c
    coeff = np.kron(np.eye(2), c).reshape(2 * n, 2, ncas).transpose(0, 2, 1).reshape(2 * n, -1)
    h = np.kron(eff, np.eye(2)) + soc * coeff.T @ (ao - np.kron(np.eye(2), h0)) @ coeff
    eri = ao2mo.restore(1, ao2mo.kernel(mol, c), ncas)
    g = np.kron(eri, np.einsum("ab,cd->abcd", np.eye(2), np.eye(2))).astype(complex)
    return h, g, ecore, int(mol.nelectron - 2 * ncore)


def build(h, g, ecore, nelec):
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi")
    driver.initialize_system(n_sites=len(h), target=driver.Q(nelec))
    H = driver.get_qc_hamiltonian(
        h1e=h,
        g2e=g,
        ecore=ecore,
        orbital_layout="spinor",
        orbital_charges=[driver.Q(1)] * len(h),
        integral_layout="general_s1",
    )
    check_kramers_hamiltonian(H)
    return H


def integrals(args):
    if args.input is not None:
        with np.load(args.input, allow_pickle=False) as data:
            if data["layout"].item() != LAYOUT or data["units"].item() != "Eh":
                raise ValueError(f"expected Hartree integrals with layout {LAYOUT}")
            ecore, nelec = float(data["ecore"]), data["nelec"].item()
            if not np.isfinite(ecore) or type(nelec) is not int:
                raise ValueError("expected finite ecore and integer nelec")
            return data["h"], data["g"], ecore, nelec
    return hund() if args.h2s is None else h2s(args.h2s)


@torch.no_grad()
def pilot_draws(model: KramersAdaptedNNBF, seed: int):
    """Reproduce the historical CPU draw order. All model evaluations are FP64."""
    torch.manual_seed(seed)
    for layer in model.orbital_net.modules():
        if isinstance(layer, nn.Linear):
            prior = nn.Linear(layer.in_features, layer.out_features, dtype=torch.float32)
            layer.load_state_dict(prior.state_dict())
    model.offset.copy_(torch.randn_like(model.offset) * 0.25)
    for j in range(min(model.offset.shape[1] // 2, model.offset.shape[2])):
        model.offset[:, 2 * j, j, 0] += 0.65


def run(args, device, parallel):
    data = integrals(args) if parallel.rank == 0 else None
    inputs = parallel.broadcast_object(data)
    assert inputs is not None
    h, g, offset, n = inputs
    H = build(h, g, 0.0, n)
    if args.ed:
        if comb(len(h), n) > 56:
            raise ValueError("ED mode is limited to 56 determinants")
        if parallel.rank == 0:
            print("Unpaired ED", np.linalg.eigvalsh(H.to_scipy_csr().toarray()) + offset)
        return

    molecule = args.input is not None or args.h2s is not None
    units = "Eh" if molecule else "model units"
    holes = (n + 1) // 2
    pairs = args.pairs if args.pairs is not None else (min(holes, 3) if molecule else 3)
    use_holes = molecule and pairs <= holes
    if not molecule:
        chains, keep, reheat, lr, change, late, shift = 32, 4, 3, 0.38, 120, 0.12, 0.003
    elif n == 5:
        chains, keep, reheat, lr, change, late, shift = 16, 2, 4, 0.15, 10, 0.15, 0.005
    else:
        chains, keep, reheat, lr, change, late, shift = 48, 5, 4, 0.28, 80, 0.10, 0.002
    if chains % parallel.size:
        raise ValueError("split the global chains evenly across workers")
    torch.manual_seed(args.seed)
    family = KramersAdaptedNNBF(
        H.space,
        n_pairs=pairs,
        hidden_sizes=(12 if molecule else 10,),
        n_orbital_sets=pairs if use_holes else 2,
    )
    if args.pilot_init:
        pilot_draws(family, args.seed)
    if use_holes:
        family.initialize_holes(noise=0.06)
    family.to(device)
    sampler = QuaternionicMetropolis(
        beta=args.beta,
        row_floor=1e-8,
        n_chains=chains // parallel.size,
        n_discard=25,
        n_rethermalize=reheat,
    )
    state = MultiState(
        H.space,
        model=family,
        sampling=sampler,
        n_samples=chains * keep,
        parallel=parallel,
        seed=173 + args.seed,
        action_method=args.action_method,
        action_threshold=0.025 if molecule else 0.012,
        action_draws=12 if molecule else 8,
        memory=MemoryPolicy(4 << 30),
    )
    state.estimator_rng.manual_seed(1025 + args.seed + 2 * parallel.rank)
    optimizer = torch.optim.SGD(family.parameters(), lr=lr)
    loop = ExcitedVMC(
        H,
        state=state,
        optimizer=optimizer,
        preconditioner=MinSR(diag_shift=shift, memory_budget_bytes=1 << 30),
        objective=NES(
            born_estimator="marginal",
            energy_reduction="mean",
            coalesce_rows=True,
            marginal_diagnostics=True,
        ),
    )
    for i in range(args.steps):
        if i == change:
            optimizer.param_groups[0]["lr"] = late
        step = loop.step()
        if i == 0:
            d = step.diagnostics
            totals = parallel.sum_(
                torch.tensor([d["n_action_centers_local"], d["weak_events_local"]], device=device)
            ).tolist()
            if parallel.rank == 0:
                print(
                    f"Marginal NES (mean), {sampler.measure.identity}, {state.n_samples} tuples, "
                    f"{totals[0]} centers, {totals[1]} nonzero weak events, "
                    f"Tyler iterations {d['marginal_iterations']}, full rank {len(d['gram_eigenvalues'])}"
                )
        if parallel.rank == 0 and (i == 0 or i + 1 == args.steps or (i + 1) % 20 == 0):
            print(f"step {i + 1} training mean {step.loss + offset:.10f} {units}", flush=True)

    if args.audit == "off":
        return
    full = args.audit == "full"
    audit = loop.audit_kramers(
        seed=(10_000_000 if molecule else 20_000_000) + 1000 * args.seed,
        groups=12 if full else 3,
        n_chains=96 if full else 32,
        sweeps=8 if full else 4,
        n_discard=40 if full else 12,
    )
    if parallel.rank == 0:
        names = [f"E{i}" for i in range(pairs)] + [
            f"E{i}-E{j}" for i in range(pairs) for j in range(i)
        ]
        for i, name in enumerate(names):
            value = float(audit.values[i]) + (offset if i < pairs else 0.0)
            print(f"{name} = {value:.10f} ± {audit.standard_errors[i]:.3g} {units} (jackknife SE)")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group()
    src.add_argument("--h2s", type=int, choices=(4, 5), help="Number of active spatial orbitals")
    src.add_argument("--input", type=Path, help="Adjacent-spinor NPZ, chemist s1, Hartree")
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pairs", type=int)
    p.add_argument("--beta", type=float, default=0.85)
    p.add_argument(
        "--action-method",
        choices=("systematic", "exact", "direct", "semistochastic"),
        default="systematic",
    )
    p.add_argument("--audit", choices=("quick", "full", "off"), default="quick")
    p.add_argument(
        "--ed", action=argparse.BooleanOptionalAction, default=False, help="Run ED only and exit"
    )
    p.add_argument(
        "--pilot-init", action="store_true", help="Use the historical CPU parameter draws"
    )
    args = p.parse_args()
    if args.steps < 1:
        p.error("steps must be positive")
    device = torch.device("cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda", int(os.getenv("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
    if int(os.getenv("WORLD_SIZE", "1")) > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        run(
            args,
            device,
            SampleParallel(dist.group.WORLD) if dist.is_initialized() else SampleParallel(),
        )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
