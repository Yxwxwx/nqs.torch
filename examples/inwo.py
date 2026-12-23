"""Standalone Iterative Neural Wave Operator (iNWO) example on H4 / H2O active space.

Demonstrates:
  1. Constructing a minimal spin-complete reference T and analytic anchor Z^0.
  2. Cold-starting IterativeNeuralWaveOperator from B_0 = [T, Z^0].
  3. Running Cycle-1 lossless algebraic fold (X^+ = B_0 D^+ + G W^+) and Cycle >= 2
     finite-capacity student distillation (single deployable group of m SA-NNBF heads).
  4. Saving a self-contained deployable checkpoint and evaluating amplitudes & energies
     on fresh configurations without reading any historical checkpoint chain.

Requires only public nqs_torch APIs (PySCF is optional and used only if --molecule h2o).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import (
    INWOActionConfig,
    INWOCompressionConfig,
    INWOCorrectionConfig,
    INWOSamplingConfig,
    IterativeNeuralWaveOperator,
)
from nqs_torch.estimator import (
    NWOAnalyticAnchor,
    NWOReference,
    evaluate_inwo_action,
    evaluate_inwo_state,
)
from nqs_torch.local_energy import AnchorActionCache
from nqs_torch.models import StateCollection
from nqs_torch.models._ipi import spin_heads


def build_tiny_h4_example(device: torch.device) -> tuple[object, NWOReference, NWOAnalyticAnchor]:
    """Build a small 4-orbital, 4-electron (S=0) synthetic chemistry Hamiltonian (no PySCF)."""
    n_orb = 4
    h1 = torch.zeros((n_orb, n_orb), dtype=torch.float64)
    for i in range(n_orb):
        h1[i, i] = -1.2 + 0.55 * i
        if i + 1 < n_orb:
            h1[i, i + 1] = h1[i + 1, i] = -0.35
    h2 = torch.zeros((n_orb, n_orb, n_orb, n_orb), dtype=torch.float64)
    for i in range(n_orb):
        h2[i, i, i, i] = 0.65
        for j in range(n_orb):
            if i != j:
                h2[i, i, j, j] = 0.25
                h2[i, j, j, i] = 0.08
                h2[i, j, i, j] = 0.08
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(n_orb, target=driver.Q(4, 0))
    H = driver.get_qc_hamiltonian(h1e=h1.numpy(), g2e=h2.numpy(), ecore=0.5)
    # Minimal 2-configuration core (2 singlets) for demonstration.
    core_patterns = [(2, 2, 0, 0), (2, 1, 1, 0), (2, 0, 2, 0)]
    ref = NWOReference.from_patterns(H, core_patterns, two_s=0, device=device)
    block0 = ref.initial(n_roots=2, downshift=0.50)
    anchor = NWOAnalyticAnchor.build(H, ref, block0)
    return H, ref, anchor


def build_sa_nnbf_heads(
    space, n_roots: int, *, seed: int, width: int, sets: int, device: torch.device
) -> StateCollection:
    """Create ``n_roots`` independent SpinAdaptedNNBF heads with distinct seeds."""
    heads = [
        spin_heads(
            space,
            1,
            seed + 1009 * i,
            shared=False,
            width=width,
            sets=sets,
            device=device,
        ).states[0]
        for i in range(n_roots)
    ]
    return StateCollection(heads)


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone iNWO example")
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--save", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    H, ref, anchor = build_tiny_h4_example(device)
    heads = build_sa_nnbf_heads(H.space, n_roots=2, seed=args.seed, width=8, sets=1, device=device)

    solver = IterativeNeuralWaveOperator(
        hamiltonian=H,
        reference=ref,
        anchor=anchor,
        states=heads,
        n_roots=2,
        action=INWOActionConfig(method="exact", chunk_size=64),
        sampling=INWOSamplingConfig(mode="exact", allow_exact_enumeration=True, max_exact_dim=1000),
        correction=INWOCorrectionConfig(floor_Eh=0.05, ridge_trace_over_params=1e-2, micro_steps=2),
        compression=INWOCompressionConfig(min_keep=0.5, distill_steps=4),
        seed=args.seed,
        device=device,
    )
    solver.initialize(start="anchor")
    print(f"Init anchor energies (Eh): {solver.committed.energies_Eh.tolist()}")

    for rep in solver.run(max_cycles=args.cycles):
        print(
            f"attempt={rep.attempt} status={rep.status} folded={rep.folded_lossless} "
            f"N_gain={rep.N_trace_gain_mEh:+.3f} mEh energies={rep.student_energies_Eh}"
        )

    if args.save is not None:
        solver.save_checkpoint(args.save, deploy_only=True)
        print(f"Saved standalone deployable iNWO model to {args.save}")
        all_rows = ref.space.index.unrank(torch.arange(ref.space.index.dimension)).to(device)
        amp = evaluate_inwo_state(solver.committed, ref, anchor, all_rows)
        _, h_amp = evaluate_inwo_action(
            solver.committed,
            H,
            ref,
            anchor,
            AnchorActionCache.from_anchor(ref, anchor, device=device),
            all_rows,
            method="exact",
        )
        e_eval = ((amp.conj() * h_amp).real.sum(0) / (amp.conj() * amp).real.sum(0)).tolist()
        print(f"Verified deployed energies (Eh): {e_eval}")


if __name__ == "__main__":
    main()
