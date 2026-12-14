"""Molecular excited-state VMC with frozen integrals, SpinAdaptedNNBF (D>1), and staged save/resume.

PySCF is imported only at the integral-extraction boundary to produce frozen
molecular integrals and an independent FCI reference for a small active space
(linear H4 / STO-3G, 4e/4o). The core excited-state solvers (OverlapPenalty and
NES) consume only the resulting Hamiltonian and spin-adapted models.

Supports deterministic staged (N, lr, diag_shift, warmup) training and strict
checkpoint save/resume across stage boundaries via ``--protocol``, ``--resume``,
and ``--output``.

Run:
    .venv/bin/python tools/validation/molecular_excited_states.py --two-s 0 --n-roots 2
    .venv/bin/python tools/validation/molecular_excited_states.py --mc --n-steps 40 --stop-at 20 --output h4_stage.chk
    .venv/bin/python tools/validation/molecular_excited_states.py --mc --n-steps 40 --resume h4_stage.chk --output h4_final.chk
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from nqs_torch import HamiltonianDriver
from nqs_torch.checkpoint import load_checkpoint, load_checkpoint_metadata, save_checkpoint
from nqs_torch.driver import ExcitedVMC
from nqs_torch.estimator import OneBodyOperator, estimate_subspace
from nqs_torch.memory import MemoryPolicy
from nqs_torch.models import SpinAdaptedNNBF, StateCollection
from nqs_torch.objective import NES, OverlapPenalty
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import ExactSum, NESMetropolis
from nqs_torch.sampler.rules import CompositeRule, ConstrainedRule, UniformExcitationRule
from nqs_torch.vqs import MultiState


@dataclass(frozen=True)
class Stage:
    """One fixed training stage indexed by committed ``engine.iteration``."""

    until: int
    n_tuples: int
    learning_rate: float
    diag_shift: float
    warmup_sweeps: int = 0


def default_stages(n_steps: int) -> tuple[Stage, ...]:
    mid = max(1, n_steps // 2)
    if mid >= n_steps:
        return (
            Stage(
                until=n_steps, n_tuples=256, learning_rate=0.15, diag_shift=2e-3, warmup_sweeps=0
            ),
        )
    return (
        Stage(until=mid, n_tuples=256, learning_rate=0.15, diag_shift=2e-3, warmup_sweeps=0),
        Stage(until=n_steps, n_tuples=512, learning_rate=0.05, diag_shift=1e-3, warmup_sweeps=4),
    )


def load_stages(protocol_path: str | None, n_steps: int) -> tuple[Stage, ...]:
    if protocol_path is None:
        return default_stages(n_steps)
    p = Path(protocol_path)
    if not p.is_file():
        raise FileNotFoundError(
            f"protocol file not found: {p}. Provide a JSON file with a 'stages' list of "
            "{until, n_tuples, learning_rate, diag_shift, warmup_sweeps}."
        )
    raw = json.loads(p.read_text(encoding="utf-8"))
    if "stages" not in raw or not raw["stages"]:
        raise ValueError("protocol JSON must define a non-empty 'stages' list")
    return tuple(
        Stage(
            until=int(s["until"]),
            n_tuples=int(s["n_tuples"]),
            learning_rate=float(s["learning_rate"]),
            diag_shift=float(s["diag_shift"]),
            warmup_sweeps=int(s.get("warmup_sweeps", 0)),
        )
        for s in raw["stages"]
    )


def stage_at(iteration: int, stages: tuple[Stage, ...]) -> tuple[int, Stage]:
    for idx, stg in enumerate(stages):
        if iteration < stg.until:
            return idx, stg
    raise StopIteration


def schedule_fingerprint(
    *,
    bond: float,
    two_s: int,
    n_roots: int,
    n_orbital_sets: int,
    use_mc: bool,
    stages: tuple[Stage, ...],
) -> str:
    payload = {
        "system": "H4_STO3G",
        "bond": float(bond),
        "two_s": int(two_s),
        "n_roots": int(n_roots),
        "n_orbital_sets": int(n_orbital_sets),
        "mc": bool(use_mc),
        "stages": [
            {
                "until": s.until,
                "n_tuples": s.n_tuples,
                "learning_rate": s.learning_rate,
                "diag_shift": s.diag_shift,
                "warmup_sweeps": s.warmup_sweeps,
            }
            for s in stages
        ],
    }
    return (
        "h4-staged-" + hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
    )


def extract_h4_integrals(bond_angstrom: float = 1.2):
    """Extract frozen MO integrals and independent FCI reference via optional PySCF."""
    from pyscf import ao2mo, fci, gto, scf

    coords = "; ".join(f"H 0 0 {i * bond_angstrom:.6f}" for i in range(4))
    mol = gto.M(atom=coords, basis="sto-3g", spin=0, unit="Angstrom", verbose=0)
    mf = scf.RHF(mol).run()
    mo = mf.mo_coeff
    if mo is None or not mf.converged:
        raise RuntimeError("RHF did not converge to a molecular orbital basis")
    h1 = mo.T @ mf.get_hcore() @ mo
    g2 = ao2mo.restore(1, ao2mo.kernel(mol, mo), mo.shape[1])
    ecore = float(mol.energy_nuc())

    # Independent PySCF FCI reference resolved by total spin S^2
    solver = fci.direct_spin1.FCI(mol)
    solver.nroots = 8
    electronic, fci_vecs = solver.kernel(h1, g2, mo.shape[1], (2, 2))
    fci_s2 = [float(fci.spin_op.spin_square0(v, mo.shape[1], (2, 2))[0]) for v in fci_vecs]
    return h1, g2, ecore, np.asarray(electronic) + ecore, np.asarray(fci_s2)


def main():
    parser = argparse.ArgumentParser(description="Molecular excited-state VMC (H4 STO-3G).")
    parser.add_argument("--bond", type=float, default=1.2, help="H-H spacing in Angstrom.")
    parser.add_argument(
        "--two-s", type=int, default=0, choices=(0, 2), help="Target 2S (0=singlet, 2=triplet)."
    )
    parser.add_argument("--n-roots", type=int, default=2)
    parser.add_argument(
        "--n-orbital-sets", type=int, default=2, help="D_orb per SpinAdaptedNNBF state."
    )
    parser.add_argument("--n-steps", type=int, default=150)
    parser.add_argument(
        "--stop-at",
        type=int,
        default=None,
        help="Optional earlier iteration to pause and save checkpoint under the same full schedule.",
    )
    parser.add_argument(
        "--mc", action="store_true", help="Use guided NESMetropolis instead of ExactSum."
    )
    parser.add_argument("--protocol", type=str, default=None, help="Optional JSON stage schedule.")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume from.")
    parser.add_argument("--output", type=str, default=None, help="Checkpoint path to save on exit.")
    args = parser.parse_args()

    h1, g2, ecore, fci_e, fci_s2 = extract_h4_integrals(args.bond)
    target_s2 = (args.two_s / 2.0) * (args.two_s / 2.0 + 1.0)
    sector_ref = fci_e[np.abs(fci_s2 - target_s2) < 1e-4][: args.n_roots]

    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    two_sz = args.two_s  # Ms = S
    driver.initialize_system(4, target=driver.Q(4, two_sz))
    H = driver.get_qc_hamiltonian(h1e=h1, g2e=g2, ecore=ecore)

    stages = load_stages(args.protocol, args.n_steps)
    fp = schedule_fingerprint(
        bond=args.bond,
        two_s=args.two_s,
        n_roots=args.n_roots,
        n_orbital_sets=args.n_orbital_sets,
        use_mc=args.mc,
        stages=stages,
    )

    print(
        f"H4 (R={args.bond} A, STO-3G) | 2S={args.two_s}, 2Sz={two_sz} | "
        f"PySCF FCI target roots (Eh): {np.round(sector_ref, 6)}"
    )

    # Determine initial (or saved) preconditioner diag_shift so checkpoint identity matches strictly
    init_diag_shift = stages[0].diag_shift
    init_n_tuples = stages[0].n_tuples
    if args.resume is not None:
        resume_path = Path(args.resume)
        if not resume_path.is_file():
            raise FileNotFoundError(
                f"resume checkpoint not found: {resume_path}. Run once with --output to create it."
            )
        meta = load_checkpoint_metadata(resume_path)
        saved_prec = meta.get("excited", {}).get("preconditioner") or {}
        if saved_prec.get("diag_shift") is not None:
            init_diag_shift = float(saved_prec["diag_shift"])

    states = []
    for root in range(args.n_roots):
        torch.manual_seed(400 + root)
        states.append(
            SpinAdaptedNNBF(
                H.space,
                two_s=args.two_s,
                two_sz=two_sz,
                hidden_sizes=(16,),
                n_orbital_sets=args.n_orbital_sets,
                dtype=torch.float64,
            )
        )
    family = StateCollection(states)
    rule = CompositeRule((UniformExcitationRule(), ConstrainedRule()), probabilities=(0.8, 0.2))
    sampling = (
        NESMetropolis(
            guide=H.space.constrained_proposal,
            guide_strength=1e-2,
            rule=rule,
            guide_jump_prob=0.1,
            mode="guided",
            n_chains=32,
            n_discard=16,
        )
        if args.mc
        else ExactSum()
    )
    state = MultiState(
        H.space,
        model=family,
        sampling=sampling,
        n_samples=init_n_tuples,
        seed=42,
        memory=MemoryPolicy(budget_bytes=2 << 30),
    )
    solver = MinSR(diag_shift=init_diag_shift, solver="cholesky")
    engine = ExcitedVMC(
        H,
        state=state,
        objective=NES(energy_reduction="sum"),
        optimizer=torch.optim.SGD(family.parameters(), lr=stages[0].learning_rate),
        preconditioner=solver,
    )

    if args.resume is not None:
        load_checkpoint(engine, args.resume, fingerprint=fp)
        if not isinstance(engine.preconditioner, MinSR):
            raise RuntimeError("The staged protocol requires a MinSR checkpoint")
        solver = engine.preconditioner
        print(
            f"Resumed from {args.resume} at iteration={engine.iteration}, "
            f"n_samples={engine.state.n_samples}, diag_shift={solver.diag_shift}"
        )

    stage_boundaries = {0} | {s.until for s in stages[:-1]}
    target_iter = min(args.n_steps, stages[-1].until)
    if args.stop_at is not None:
        target_iter = min(target_iter, args.stop_at)
    while engine.iteration < target_iter:
        stg_idx, stg = stage_at(engine.iteration, stages)
        if engine.iteration in stage_boundaries:
            engine.state.n_samples = stg.n_tuples
            solver = replace(solver, diag_shift=stg.diag_shift)
            engine.preconditioner = solver
            for g in engine.optimizer.param_groups:
                g["lr"] = stg.learning_rate
            if engine.iteration > 0 and stg.warmup_sweeps > 0 and args.mc:
                w_info = engine.state.warmup_chains(stg.warmup_sweeps)
                print(
                    f"Stage {stg_idx} boundary warmup at iter={engine.iteration}: "
                    f"sweeps={w_info['sweeps_discarded']}, acc={w_info.get('acceptance_rate')}"
                )
        engine.step(diagnostics=(engine.iteration % 25 == 0 or engine.iteration + 1 == target_iter))

    if args.output is not None:
        save_checkpoint(engine, args.output, fingerprint=fp)
        print(f"Saved checkpoint to {args.output} at iteration={engine.iteration}")

    # Independent frozen evaluation with S^2 and one-body transition observable
    z_op = OneBodyOperator(H.space, np.diag([-1.5, -0.5, 0.5, 1.5]))
    est = estimate_subspace(
        H,
        states=family,
        sampling=ExactSum(),
        observables={"z_dipole": z_op},
        measure_spin=True,
    )
    if est.spin_squared is None or est.spin_variances is None:
        raise RuntimeError("The molecular evaluation requires spin and spin variance")
    errs_mEh = 1e3 * (est.energies.numpy() - sector_ref)
    print(f"NES Ritz energies (Eh): {np.round(est.energies.numpy(), 6)}")
    print(f"Error vs PySCF FCI (mEh): {np.round(errs_mEh, 4)}")
    print(f"Measured <S^2>: {np.round(est.spin_squared.numpy(), 6)} (target {target_s2})")
    print(f"Spin variance: {np.round(est.spin_variances.numpy(), 8)}")
    print(f"Transition |<i|z|j>|: {np.round(est.observables['z_dipole'].abs().numpy(), 4)}")

    # Route A sequential check for the first two roots
    if not args.mc and args.n_roots >= 2 and args.resume is None:
        beta = float(sector_ref[-1] - sector_ref[0]) + 1.0
        refs = []
        for root in range(args.n_roots):
            torch.manual_seed(500 + root)
            m = SpinAdaptedNNBF(
                H.space,
                two_s=args.two_s,
                two_sz=two_sz,
                hidden_sizes=(16,),
                n_orbital_sets=args.n_orbital_sets,
                dtype=torch.float64,
            )
            fam_a = StateCollection([m])
            st_a = MultiState(H.space, model=fam_a, sampling=ExactSum())
            ExcitedVMC(
                H,
                state=st_a,
                objective=OverlapPenalty(references=refs, beta=beta),
                optimizer=torch.optim.SGD(fam_a.parameters(), lr=0.15),
                preconditioner=MinSR(diag_shift=1e-3),
            ).run(n_steps=args.n_steps)
            refs.append(st_a.freeze(0))
        est_a = estimate_subspace(H, states=refs, sampling=ExactSum(), measure_spin=True)
        errs_a = 1e3 * (est_a.energies.numpy() - sector_ref)
        print(f"Route A Ritz energies (Eh): {np.round(est_a.energies.numpy(), 6)}")
        print(f"Route A error vs PySCF FCI (mEh): {np.round(errs_a, 4)}")


if __name__ == "__main__":
    main()
