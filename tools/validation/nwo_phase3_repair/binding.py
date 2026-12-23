"""Bind a single short compensation block to an independently frozen A fit."""

import json

import numpy as np
import torch

from tools.validation.nwo_phase0.common import file_sha256, model_parameter_digest

from .balanced_ritz import assemble, assess


def bind(directory, pilot, meta):
    t = pilot.t
    doc = json.loads((directory / "audit.json").read_text())
    expected = dict(
        schema="nwo.repair.balanced_ritz.v1",
        arm=t.arm,
        seed=t.seed,
        case_id=t.spec.case_id,
        attempt=t.attempt,
        checkpoint_sha256=meta["input"],
        lock_sha256=meta["lock"],
        model_digest=model_parameter_digest(t.family),
        readout=pilot.readout,
        raw_sha256=file_sha256(directory / "raw.npz"),
    )
    for key, value in expected.items():
        if doc.get(key) != value:
            raise ValueError(f"wrong frozen A input {key}")
    if doc["flags"] or doc["result"]["modes"][t.arm]["status"] != "screen_only":
        raise ValueError("unresolved A cannot initialize a training block")
    np.testing.assert_array_equal(doc["log_scales"], t.log_scales.cpu().numpy())
    with np.load(directory / "raw.npz", allow_pickle=False) as z:
        a = z["coeff_" + t.arm]
        g, h = z["gram"], z["action_centered"]
        blocks = {key: z[key] for key in ("A", "S_ZZ", "S_ZF", "K_ZZ", "K_TD")}
    np.testing.assert_allclose(blocks["A"], t.reference.A.cpu().numpy(), atol=1e-10, rtol=1e-11)
    c = float(np.linalg.eigvalsh(blocks["A"])[0])
    check, diag = assess(blocks, g, h, c, pilot.readout)
    # Allow permutations and signs in a near-degenerate cluster but no subspace change.
    proj = np.linalg.lstsq(check, a, rcond=None)[0]
    np.testing.assert_allclose(check @ proj, a, atol=1e-8, rtol=1e-8)
    if np.linalg.cond(proj) > 1e6:
        raise ValueError("ill-conditioned A coordinates")

    def convert(gs, hs):
        s, k, rot, _ = assemble(blocks, gs.mean(0), hs.mean(0), c)
        # rot is unit upper triangular with one off-diagonal block.
        inv = 2 * np.eye(len(rot)) - rot
        return np.stack([inv.T @ s @ inv, inv.T @ (k - pilot.c * s) @ inv])

    halves = np.array_split(np.arange(len(g)), 2)
    panels = np.stack([convert(g[idx], h[idx]) for idx in halves])

    def to_dev(x):
        return torch.as_tensor(x, dtype=torch.float64, device=t.device)

    info = {
        "method": "frozen_balanced_A",
        "fit_attempt": 0,
        "A_digest": file_sha256(directory / "audit.json"),
        "A_raw_digest": expected["raw_sha256"],
        "A_diagnostics": diag,
    }
    return to_dev(a), to_dev(convert(g, h)), to_dev(panels), info


def restore_development(t, ck, lock_digest, cfg):
    if ck["summary"]["parent"]["lock"] != lock_digest:
        raise ValueError("wrong parent lock")
    for key, value in dict(
        seed=t.seed,
        arm=t.arm,
        case_id=t.spec.case_id,
        reference_digest=t.reference.digest,
        anchor_digest=t.anchor.digest,
        width=cfg["model"]["width"],
        sets=cfg["model"]["sets"],
    ).items():
        if ck[key] != value:
            raise ValueError(f"development checkpoint mismatch {key}")
    t.family.load_state_dict(ck["model_state_dict"])
    t.family.eval()
    if model_parameter_digest(t.family) != ck["model_digest"]:
        raise ValueError("wrong model digest")
    ell = ck["log_scales"].to(t.device)
    if ell.shape != t.log_scales.shape or not torch.isfinite(ell).all():
        raise ValueError("bad log scales")
    t.log_scales = ell
    t.attempt = int(ck["attempt"])
