"""Unified CaseSpec and frozen manifest loader for Phase 2 (W9, W12, W23, Fe20).

Always reads ``downshift``, ``n_roots``, and digests from the frozen manifest instead of
hardcoding ``downshift=0.0`` or ``n_roots=4``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from nqs_torch import HamiltonianDriver
from nqs_torch.estimator import NWOAnalyticAnchor, NWOBlock, NWOReference
from nqs_torch.models import SpinAdaptedNNBF, StateCollection
from nqs_torch.models.spin import Couple, Spin, prepare_spin_expansion
from tools.validation.nwo_phase0.common import build_distinct_spin_heads
from tools.validation.nwo_phase1.prepare import load_reference_and_anchor, load_water_hamiltonian


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    input_dir: Path
    ncas: int
    nelec: tuple[int, int]
    two_s: int
    n_roots: int
    n_guard: int
    downshift: float
    rhf_row: tuple[int, ...]
    non_enumerative_required: bool
    representation: str
    spin_tree: tuple[int, int, int] | None
    hamiltonian_digest: str
    reference_digest: str
    anchor_digest: str
    block0_digest: str


def load_case_spec(input_dir: Path) -> tuple[CaseSpec, dict[str, Any]]:
    manifest_path = input_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing frozen manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    case_id = str(manifest["case_id"])
    ncas = int(manifest["ncas"])
    nelec_raw = manifest["nelec"]
    nelec = (int(nelec_raw[0]), int(nelec_raw[1]))
    two_s = int(manifest["two_s"])
    anc_meta = manifest.get("anchor_metadata") or {}
    n_roots = int(manifest.get("n_roots", anc_meta.get("n_roots", 4)))
    n_guard = int(manifest.get("n_guard", 2))
    downshift = float(manifest.get("initial_downshift_Eh", 0.0))
    if "rhf_row" in manifest:
        rhf_row = tuple(int(v) for v in manifest["rhf_row"])
    else:
        na, nb = nelec
        rhf_row = tuple((1 if i < na else 0) + (2 if i < nb else 0) for i in range(ncas))
    non_enum = bool(manifest.get("non_enumerative_required", ncas > 14))
    rep = str(manifest.get("representation", "hole" if sum(nelec) > ncas else "electron"))
    st_raw = manifest.get("spin_tree")
    spin_tree = None if st_raw is None else (int(st_raw[0]), int(st_raw[1]), int(st_raw[2]))
    spec = CaseSpec(
        case_id=case_id,
        input_dir=input_dir,
        ncas=ncas,
        nelec=nelec,
        two_s=two_s,
        n_roots=n_roots,
        n_guard=n_guard,
        downshift=downshift,
        rhf_row=rhf_row,
        non_enumerative_required=non_enum,
        representation=rep,
        spin_tree=spin_tree,
        hamiltonian_digest=str(manifest["hamiltonian_digest"]),
        reference_digest=str(manifest["reference_digest"]),
        anchor_digest=str(manifest["anchor_digest"]),
        block0_digest=str(manifest["block0_digest"]),
    )
    return spec, manifest


def load_case_hamiltonian(input_dir: Path) -> tuple[Any, dict[str, Any]]:
    return load_water_hamiltonian(input_dir / "input.npz")


def load_initial_block(
    ref: NWOReference,
    spec: CaseSpec,
    *,
    verify_digest: bool = True,
) -> NWOBlock:
    """Build v=0 initial NWOBlock using manifest ``n_roots`` and ``downshift`` and verify digest."""
    blk0 = ref.initial(n_roots=spec.n_roots, downshift=spec.downshift, version=0)
    if verify_digest and spec.block0_digest and blk0.digest != spec.block0_digest:
        raise ValueError(
            f"block0 digest mismatch for {spec.case_id}: built {blk0.digest} != manifest {spec.block0_digest} "
            f"(n_roots={spec.n_roots}, downshift={spec.downshift})"
        )
    return blk0


def load_case_bundle(
    input_dir: Path,
    *,
    device: str | torch.device = "cpu",
    verify_digests: bool = True,
) -> tuple[CaseSpec, dict[str, Any], Any, NWOReference, NWOAnalyticAnchor, NWOBlock]:
    """Load frozen CaseSpec, Hamiltonian, NWOReference, NWOAnalyticAnchor, and verified block0."""
    dev = torch.device(device)
    spec, manifest = load_case_spec(input_dir)
    H, _ = load_case_hamiltonian(input_dir)
    # Build and verify block0 on CPU so torch.linalg.eigh(A) matches frozen CPU prepare.py bit-for-bit.
    ref_cpu, anchor_cpu = load_reference_and_anchor(input_dir, H.space, device="cpu")
    if verify_digests:
        if ref_cpu.hamiltonian_digest != spec.hamiltonian_digest:
            raise ValueError(f"hamiltonian_digest mismatch for {spec.case_id}")
        if ref_cpu.digest != spec.reference_digest:
            raise ValueError(f"reference_digest mismatch for {spec.case_id}")
        if anchor_cpu.digest != spec.anchor_digest:
            raise ValueError(f"anchor_digest mismatch for {spec.case_id}")
    block0_cpu = load_initial_block(ref_cpu, spec, verify_digest=verify_digests)
    return spec, manifest, H, ref_cpu.to(dev), anchor_cpu.to(dev), block0_cpu.to(dev)


def build_case_spin_heads(
    space,
    spec: CaseSpec,
    seed: int,
    *,
    width: int = 32,
    sets: int = 3,
    device: str | torch.device = "cpu",
) -> StateCollection:
    """Build distinct SpinAdaptedNNBF heads matching CaseSpec (electron or hole representation)."""
    dev = torch.device(device)
    if spec.spin_tree is None and spec.representation == "electron":
        return build_distinct_spin_heads(
            space, spec.n_roots, seed, width=width, sets=sets, device=dev
        )
    if spec.spin_tree is None:
        raise ValueError(
            f"CaseSpec {spec.case_id} with representation={spec.representation} requires spin_tree"
        )
    left, right, two_s = spec.spin_tree
    tree = Couple(Spin(left), Spin(right), two_s)
    ms2 = spec.nelec[0] - spec.nelec[1]
    active_ms2 = -ms2 if spec.representation == "hole" else ms2
    plan = prepare_spin_expansion(
        tree.slots,
        two_s=two_s,
        two_sz=active_ms2,
        spin_tree=tree,
        decomposition="fourier",
        representation=spec.representation,
    )
    heads = []
    for k in range(spec.n_roots):
        torch.manual_seed(int(seed) * 1009 + k * 97 + 17)
        heads.append(
            SpinAdaptedNNBF(
                space,
                two_s=two_s,
                two_sz=ms2,
                spin_tree=tree,
                spin_expansion=plan,
                decomposition=plan.decomposition,
                representation=spec.representation,
                hidden_sizes=(int(width),),
                n_orbital_sets=int(sets),
                dtype=torch.float64,
                device=dev,
            )
        )
    return StateCollection(heads)


def build_fe2s2_hamiltonian_from_fcidump(
    fcidump_path: Path,
    *,
    expected_sha256: str
    | None = "95d8786af06eeea2107e19ffd98c66a6ca97fc8c9864175a4f6d64512b6f2df9",
) -> tuple[Any, np.ndarray, np.ndarray, float, dict[str, Any]]:
    """Load verified Li-Chan Fe2S2 CAS(30e, 20o) FCIDUMP into QCHamiltonian."""
    import hashlib

    from pyscf import ao2mo
    from pyscf.tools import fcidump

    sha = hashlib.sha256(fcidump_path.read_bytes()).hexdigest()
    if expected_sha256 is not None and sha != expected_sha256:
        raise RuntimeError(f"Fe2S2 FCIDUMP SHA256 mismatch: {sha} != {expected_sha256}")
    data = fcidump.read(str(fcidump_path))
    norb = int(data["NORB"])
    nelec = int(data["NELEC"])
    ms2 = int(data["MS2"])
    ecore = float(data["ECORE"])
    h1 = np.ascontiguousarray(np.asarray(data["H1"], dtype=np.float64))
    g2 = np.ascontiguousarray(ao2mo.restore(1, np.asarray(data["H2"], dtype=np.float64), norb))
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(norb, target=driver.Q(nelec, ms2))
    H = driver.get_qc_hamiltonian(h1e=h1, g2e=g2, ecore=ecore)
    det0 = torch.tensor([[3] * 15 + [0] * 5], dtype=torch.int64)
    diag0 = float(H.connections(det0).diagonal[0].item())
    return (
        H,
        h1,
        g2,
        ecore,
        {
            "sha256": sha,
            "norb": norb,
            "nelec": nelec,
            "ms2": ms2,
            "ecore": ecore,
            "det0_diag_Eh": diag0,
            "dimension": int(H.space.index.dimension),
        },
    )
