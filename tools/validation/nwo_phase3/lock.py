"""Phase 3 production lock creation, hashing, and strict runtime enforcement."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import torch

from tools.validation.nwo_phase0.common import atomic_write_json

LOCK_REQUIRED_FIELDS = (
    "actual_head",
    "resolved_config_sha256",
    "input_manifest_sha256",
    "training_code_sha256",
    "device_stack",
    "pilot_report",
    "dmrg_protocol",
    "evaluation_stream_commitment",
    "audit_design_sha256",
)


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(_canonical_json_bytes(obj)).hexdigest()


def current_git_head(repo_root: Path | None = None) -> str:
    cmd = ["git", "rev-parse", "HEAD"]
    out = subprocess.check_output(cmd, cwd=repo_root, text=True).strip()
    return out


def training_code_digest(repo_root: Path) -> str:
    """Hash core NWO Phase 3 training and audit source files."""
    files = [
        "src/nqs_torch/estimator/_nwo.py",
        "src/nqs_torch/estimator/_nwo_phase1.py",
        "src/nqs_torch/estimator/_nwo_sds.py",
        "src/nqs_torch/gradient/_nwo.py",
        "src/nqs_torch/local_energy/_action.py",
        "src/nqs_torch/sampler/_stratified.py",
        "tools/validation/nwo_phase3/prepare.py",
        "tools/validation/nwo_phase3/runner.py",
        "tools/validation/nwo_phase3/nes_runner.py",
        "tools/validation/nwo_phase3/audit.py",
        "tools/validation/nwo_phase3/lock.py",
    ]
    h = hashlib.sha256()
    for rel in files:
        p = repo_root / rel
        if p.exists():
            h.update(rel.encode("utf-8"))
            h.update(b"\0")
            h.update(p.read_bytes())
            h.update(b"\0")
    return h.hexdigest()


def device_stack_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
    }
    if torch.cuda.is_available():
        info["device_name"] = torch.cuda.get_device_name(0)
        info["device_count"] = int(torch.cuda.device_count())
    return info


def build_production_lock(
    *,
    lock_id: str,
    resolved_config: dict[str, Any],
    input_manifest_path: Path,
    pilot_report: dict[str, Any],
    calibration_report: dict[str, Any] | None,
    dmrg_protocol: dict[str, Any],
    repo_root: Path,
    out_path: Path,
) -> dict[str, Any]:
    """Create and persist a strict Phase 3 production lock."""
    if not input_manifest_path.exists():
        raise FileNotFoundError(f"Missing input manifest: {input_manifest_path}")
    input_manifest_sha = hashlib.sha256(input_manifest_path.read_bytes()).hexdigest()
    cfg = dict(resolved_config)
    cfg["status"] = "locked"
    resolved_cfg_sha = sha256_json(cfg)
    audit_design_sha = sha256_json(cfg["audit"])
    eval_commit = sha256_json(
        {
            "lock_id": lock_id,
            "paired_seeds": cfg["design"]["paired_seeds"],
            "arms": cfg["design"]["arms"],
            "audit_design_sha256": audit_design_sha,
            "primary_attempt": cfg["design"]["primary_attempt"],
        }
    )
    lock_payload = {
        "schema": "nwo-phase3-lock-v1",
        "lock_id": lock_id,
        "status": "locked",
        "actual_head": current_git_head(repo_root),
        "resolved_config": cfg,
        "resolved_config_sha256": resolved_cfg_sha,
        "input_manifest_path": str(input_manifest_path.resolve()),
        "input_manifest_sha256": input_manifest_sha,
        "training_code_sha256": training_code_digest(repo_root),
        "device_stack": device_stack_info(),
        "pilot_report": pilot_report,
        "calibration_report": calibration_report,
        "dmrg_protocol": dmrg_protocol,
        "evaluation_stream_commitment": eval_commit,
        "audit_design_sha256": audit_design_sha,
    }
    validate_lock(lock_payload, input_manifest_path=input_manifest_path, verify_code=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_path, lock_payload)
    return lock_payload


def validate_lock(
    lock_data: dict[str, Any],
    *,
    input_manifest_path: Path | None = None,
    repo_root: Path | None = None,
    verify_code: bool = False,
) -> dict[str, Any]:
    """Verify lock completeness, hashes, seed separation, and input identity."""
    if lock_data.get("schema") != "nwo-phase3-lock-v1" or lock_data.get("status") != "locked":
        raise ValueError("Invalid or unlocked Phase 3 lock file")
    for field in LOCK_REQUIRED_FIELDS:
        if field not in lock_data or lock_data[field] is None:
            raise ValueError(f"Lock missing required field: {field}")

    cfg = lock_data["resolved_config"]
    if sha256_json(cfg) != lock_data["resolved_config_sha256"]:
        raise ValueError("Lock resolved_config_sha256 mismatch (tampered or modified lock)")
    if sha256_json(cfg["audit"]) != lock_data["audit_design_sha256"]:
        raise ValueError("Lock audit_design_sha256 mismatch")

    z = cfg["design"]
    all_seeds = (
        list(z["paired_seeds"])
        + list(z["tuning_seeds"])
        + list(z["diagnostic_seeds"])
        + list(z["reserved_legacy"])
    )
    if len(all_seeds) != len(set(all_seeds)):
        raise ValueError("Seed overlap detected in lock design")
    if not set(range(601, 611)).issubset(set(z["reserved_legacy"])):
        raise ValueError("Legacy seeds 601-610 must remain reserved")

    if input_manifest_path is not None:
        actual_sha = hashlib.sha256(input_manifest_path.read_bytes()).hexdigest()
        if actual_sha != lock_data["input_manifest_sha256"]:
            raise ValueError(
                f"Input manifest SHA256 mismatch: {actual_sha} != {lock_data['input_manifest_sha256']}"
            )

    if verify_code and repo_root is not None:
        cur_code = training_code_digest(repo_root)
        if cur_code != lock_data["training_code_sha256"]:
            raise ValueError(
                f"Training code SHA256 mismatch: {cur_code} != {lock_data['training_code_sha256']}"
            )
    return lock_data


def load_and_verify_lock(
    lock_path: Path,
    *,
    arm: str | None = None,
    seed: int | None = None,
    repo_root: Path | None = None,
    verify_code: bool = False,
) -> dict[str, Any]:
    lock_data = json.loads(lock_path.read_text(encoding="utf-8"))
    manifest_p = Path(lock_data["input_manifest_path"])
    validate_lock(
        lock_data,
        input_manifest_path=manifest_p if manifest_p.exists() else None,
        repo_root=repo_root,
        verify_code=verify_code,
    )
    cfg = lock_data["resolved_config"]
    if arm is not None and arm not in cfg["design"]["arms"]:
        raise ValueError(f"Arm {arm!r} not in locked arms {cfg['design']['arms']}")
    if seed is not None:
        allowed = (
            set(cfg["design"]["paired_seeds"])
            | set(cfg["design"]["tuning_seeds"])
            | set(cfg["design"]["diagnostic_seeds"])
        )
        if int(seed) not in allowed:
            raise ValueError(f"Seed {seed} not in lock seed sets")
    return lock_data
