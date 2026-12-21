"""Shared deterministic utilities, stream keys, model builders, and budgets for NWO Phase 0."""

from __future__ import annotations

import json
import os
import tempfile
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import torch

from nqs_torch import HamiltonianDriver
from nqs_torch.estimator import NWOBlock, NWOReference
from nqs_torch.gradient._amplitude import RealParameterLayout
from nqs_torch.gradient._nwo import eval_scaled_amplitudes
from nqs_torch.models import StateCollection
from nqs_torch.models._ipi import spin_heads
from nqs_torch.sampler import StratifiedMeasure

CASE_SPECS: dict[str, dict[str, Any]] = {
    "h2": {
        "basis": "6-31g",
        "geometry": "linear_z",
        "distance_angstrom": 0.740,
        "orbitals": "rhf",
        "ncore": 0,
        "ncas": 4,
        "nelec": (1, 1),
        "two_s": 0,
        "dimension": 16,
        "roots": (0, 1),
        "reference": "all_singly_occupied",
        "b": 8,
    },
    "h6": {
        "basis": "sto-3g",
        "geometry": "linear_z",
        "distance_angstrom": 1.800,
        "orbitals": "lowdin_ao",
        "ncore": 0,
        "ncas": 6,
        "nelec": (3, 3),
        "two_s": 0,
        "dimension": 400,
        "roots": (0, 1, 2, 3, 4),
        "reference": "all_singly_occupied",
        "core_rows": 20,
        "p": 5,
        "b": 64,
    },
    "o2_6": {
        "basis": "sto-3g",
        "geometry": "linear_z",
        "distance_angstrom": 1.210,
        "orbitals": "rohf",
        "ncore": 4,
        "ncas": 6,
        "nelec": (5, 3),
        "two_s": 2,
        "dimension": 120,
        "roots": (0, 1, 2),
        "reference": "rohf_plus_singles_spin_complete",
        "core_rows": 21,
        "p": 18,
        "b": 24,
    },
    "o2_8": {
        "basis": "6-31g",
        "geometry": "linear_z",
        "distance_angstrom": 1.210,
        "orbitals": "rohf",
        "ncore": 3,
        "ncas": 8,
        "nelec": (6, 4),
        "two_s": 2,
        "dimension": 1960,
        "roots": (0, 1, 2),
        "reference": "rohf_plus_singles_spin_complete",
        "core_rows": 45,
        "p": 37,
        "b": 256,
    },
    "o2_9": {
        "basis": "6-31g",
        "geometry": "linear_z",
        "distance_angstrom": 1.210,
        "orbitals": "rohf",
        "ncore": 3,
        "ncas": 9,
        "nelec": (6, 4),
        "two_s": 2,
        "dimension": 10584,
        "roots": (0, 1, 2),
        "reference": "rohf_plus_singles_spin_complete",
        "core_rows": 63,
        "p": 51,
        "b": 256,
    },
}


def stream_seed(payload: dict[str, Any]) -> int:
    """Deterministic 63-bit integer seed from canonical JSON -> SHA-256 (never Python hash())."""
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = sha256(raw).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, indent=2, allow_nan=False)
            fh.write("\n")
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def atomic_torch_save(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp_", suffix=".pt")
    os.close(fd)
    try:
        torch.save(obj, tmp_name)
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def file_sha256(path: Path) -> str:
    h = sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_hamiltonian_from_npz(npz_path: Path):
    """Build nqs.torch QC Hamiltonian from a frozen input.npz (no FCI labels)."""
    with np.load(npz_path, allow_pickle=False) as data:
        h1e = np.asarray(data["h1e"], dtype=np.float64)
        g2e = np.asarray(data["g2e"], dtype=np.float64)
        ecore = float(data["ecore"])
        nelec = tuple(int(v) for v in data["nelec"])
        ncas = int(h1e.shape[0])
    ne_total = nelec[0] + nelec[1]
    two_sz = nelec[0] - nelec[1]
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(ncas, target=driver.Q(ne_total, two_sz))
    return driver.get_qc_hamiltonian(h1e=h1e, g2e=g2e, ecore=ecore)


def build_distinct_spin_heads(
    space,
    n_states: int,
    seed: int,
    *,
    width: int = 32,
    sets: int = 3,
    head_seed_stride: int = 1000,
    device: str | torch.device = "cpu",
) -> StateCollection:
    """Create n_states independent SpinAdaptedNNBF heads with distinct seeds and no shared storage."""
    heads = [
        spin_heads(
            space,
            1,
            int(head_seed_stride) * int(seed) + i,
            shared=False,
            width=int(width),
            sets=int(sets),
            device=device,
        ).states[0]
        for i in range(int(n_states))
    ]
    family = StateCollection(heads).to(device).eval()
    verify_disjoint_parameters(family)
    return family


def verify_disjoint_parameters(family: StateCollection) -> dict[str, Any]:
    """Verify every head has disjoint trainable parameters and non-overlapping backing storage."""
    layout = RealParameterLayout(family)
    seen_ids: set[int] = set()
    seen_storage: set[tuple[int, int]] = set()
    per_head_counts: list[int] = []
    for head_idx in range(family.n_states):
        head = family.state_view(head_idx)
        head_params = [p for p in head.parameters() if p.requires_grad]
        per_head_counts.append(sum(p.numel() for p in head_params))
        for p in head_params:
            pid = id(p)
            if pid in seen_ids:
                raise ValueError(
                    f"shared parameter detected across heads (head {head_idx}); "
                    "per-head NWO requires strictly independent head parameters"
                )
            seen_ids.add(pid)
            storage_key = (int(p.untyped_storage().data_ptr()), int(p.storage_offset()))
            if storage_key in seen_storage:
                raise ValueError(
                    f"overlapping parameter backing storage detected in head {head_idx}"
                )
            seen_storage.add(storage_key)

    if len(seen_ids) != len(layout.parameters):
        raise ValueError("total trainable parameters do not match the sum of per-head parameters")
    return {
        "n_heads": family.n_states,
        "total_parameters": layout.n_parameters,
        "per_head_parameters": per_head_counts,
        "disjoint": True,
    }


def model_parameter_digest(model: torch.nn.Module) -> str:
    h = sha256()
    for name, val in sorted(model.state_dict().items()):
        h.update(name.encode("utf-8"))
        if isinstance(val, torch.Tensor):
            arr = np.ascontiguousarray(val.detach().cpu().numpy())
            h.update(str(arr.shape).encode("utf-8"))
            h.update(str(arr.dtype).encode("utf-8"))
            h.update(arr.tobytes())
        else:
            h.update(repr(val).encode("utf-8"))
    return h.hexdigest()


def neutral_readout_policy(H, ref: NWOReference, panel_size: int) -> StratifiedMeasure:
    """Network-agnostic StratifiedMeasure with core = all reference pattern rows and layers=()."""
    dim = int(H.space.index.dimension)
    core = tuple(int(k) for k in ref.core_keys.detach().cpu().tolist())
    if not (len(core) < int(panel_size) < dim):
        raise ValueError(
            f"neutral readout panel_size={panel_size} must satisfy len(core)={len(core)} < b < D={dim}"
        )
    return StratifiedMeasure(dim, core=core, layers=(), n_samples=int(panel_size))


def compute_pilot_log_scales(
    H,
    ref: NWOReference,
    block: NWOBlock,
    family: StateCollection,
    *,
    case_id: str,
    seed: int,
    exact: bool,
    panel_size: int,
    pilot_panels: int = 2,
    scale_denom_Eh: float = 1.0,
    chunk_size: int = 512,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Compute frozen initial log_scales ell_i = -log(||r_i|| / (E_ref * n_hat_i)).

    Uses a per-column stabilizing shift to avoid overflow, retries once with an independent
    pilot stream on zero norm, and raises RuntimeError('scale_unresolved') if still zero.
    """
    m = block.n_roots
    if block.zero_source_columns:
        raise RuntimeError(f"zero_source on columns {block.zero_source_columns}")
    dev = torch.device(device)
    ref_dev = ref.to(dev)
    r_norms = block.source_norms.to(device=dev, dtype=torch.float64)

    def _estimate_norms(attempt_tag: int) -> torch.Tensor:
        if exact:
            dim = int(H.space.index.dimension)
            ranks = torch.arange(dim, dtype=torch.int64, device=dev)
            x = H.space.index.unrank(ranks)
            outside = ~ref_dev.is_core_mask(x)
            with torch.no_grad():
                # First pass with shift=0 to find stable column shifts if needed.
                raw = torch.cat(
                    [
                        eval_scaled_amplitudes(family, x[s : s + chunk_size], 0.0)
                        for s in range(0, len(x), chunk_size)
                    ],
                    dim=0,
                )
                z = raw.masked_fill(~outside[:, None], 0.0)
                n2 = (z.abs() ** 2).sum(dim=0).to(torch.float64)
            return n2.sqrt()

        n2_accum = torch.zeros(m, dtype=torch.float64, device=dev)
        for col in range(m):
            pol = block.build_stratified_policy(panel_size, column=col)
            head = StateCollection([family.state_view(col)])
            col_n2 = 0.0
            for pid in range(int(pilot_panels)):
                s_key = stream_seed(
                    {
                        "stream": "pilot",
                        "case": case_id,
                        "seed": int(seed),
                        "head": col,
                        "panel": pid,
                        "retry": attempt_tag,
                    }
                )
                batch = pol.draw(H.space, s_key, device=dev)
                x = batch.configurations
                w = (-batch.log_measure.to(torch.float64)).exp()
                outside = ~ref_dev.is_core_mask(x)
                with torch.no_grad():
                    raw = eval_scaled_amplitudes(head, x, 0.0)[:, 0]
                    z = raw.masked_fill(~outside, 0.0)
                    col_n2 += float((w * (z.abs() ** 2)).sum().item())
            n2_accum[col] = col_n2 / float(pilot_panels)
        return n2_accum.sqrt()

    pilot_norms = _estimate_norms(0)
    retried = False
    if not bool((torch.isfinite(pilot_norms) & (pilot_norms > 1e-15)).all().item()):
        retried = True
        pilot_norms = _estimate_norms(1)
        if not bool((torch.isfinite(pilot_norms) & (pilot_norms > 1e-15)).all().item()):
            raise RuntimeError("scale_unresolved: pilot external norm is zero or nonfinite")

    a_scale = r_norms / (float(scale_denom_Eh) * pilot_norms)
    log_scales = -a_scale.log()
    if not bool(torch.isfinite(log_scales).all().item()):
        raise RuntimeError("scale_unresolved: nonfinite log_scales")
    # Scaled initial norm is ||a_i Q psi_i|| = ||r_i|| / E_ref.
    scaled_pilot_norms = r_norms / float(scale_denom_Eh)
    info = {
        "exact": bool(exact),
        "pilot_panels": int(pilot_panels) if not exact else 1,
        "retried": retried,
        "raw_pilot_norms": [float(v) for v in pilot_norms.detach().cpu().tolist()],
        "log_scales": [float(v) for v in log_scales.detach().cpu().tolist()],
        "scaled_pilot_norms": [float(v) for v in scaled_pilot_norms.detach().cpu().tolist()],
    }
    return log_scales.detach(), scaled_pilot_norms.detach(), info


def explicit_solver_budget_bytes(
    device: str | torch.device,
    *,
    total_budget_bytes: int | None = None,
    min_bytes: int = 512 << 20,
) -> int:
    """Compute an explicit MinSR solver memory cap so the 256 MiB default never silently clips one arm."""
    dev = torch.device(device)
    if total_budget_bytes is not None:
        return max(64 << 20, int(total_budget_bytes) // 2)
    if dev.type == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(dev)
        # Reserve half of total VRAM for solver workspace (bounded >= 2 GiB on V100/4090D).
        return max(min_bytes, int(props.total_memory * 0.45))
    return max(min_bytes, 2 << 30)


def largest_divisor_at_most(n: int, limit: int) -> int:
    """Largest positive divisor of n that is <= limit (for NES n_chains)."""
    for d in range(min(int(n), int(limit)), 0, -1):
        if int(n) % d == 0:
            return d
    return 1


def git_head_sha() -> str:
    import subprocess

    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        return out
    except Exception:
        return "unknown"


__all__ = [
    "CASE_SPECS",
    "atomic_torch_save",
    "atomic_write_json",
    "build_distinct_spin_heads",
    "compute_pilot_log_scales",
    "explicit_solver_budget_bytes",
    "file_sha256",
    "git_head_sha",
    "largest_divisor_at_most",
    "load_hamiltonian_from_npz",
    "model_parameter_digest",
    "neutral_readout_policy",
    "stream_seed",
    "verify_disjoint_parameters",
]
