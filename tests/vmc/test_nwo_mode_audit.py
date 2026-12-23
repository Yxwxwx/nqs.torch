"""Synthetic checks for the read-only projected-mode audit."""

import json

import numpy as np
import pytest

from tools.validation.nwo_phase3_repair.diagnose import _sha
from tools.validation.nwo_phase3_repair.mode_audit import audit, inspect_modes


def _fixture(leak=False):
    # p=2, Z=2, F=2. F1 overlaps one current root, Z1 can leak outside Y.
    s = np.tile(np.eye(6), (8, 1, 1))
    k = np.tile(np.diag([-3.0, -1.0, -1.6 if leak else 1.0, 2.0, -2.0, 3.0]), (8, 1, 1))
    a = np.vstack((np.eye(2), np.zeros((2, 2)), np.eye(2) * 0.5))
    return s, k, 2, a, np.array([-3.0, -1.2]), np.array([-3.0, -1.0]), np.array([0.0, 0.7, 2.0])


def test_projection_discriminates_captured_and_orthogonal_witness():
    a = inspect_modes(*_fixture())
    assert a["patterns"][0]["pattern"] == "negative_witness_mostly_in_Y"
    d = a["all_V"]
    assert d["D"]["comparison"]["proposed"]["negative_count_by_shift_root"] == [
        [0, 1],
        [0, 1],
        [0, 0],
    ]
    assert d["F"]["spectrum_Eh"] == pytest.approx([-2.0, 3.0])
    assert d["D"]["fraction_in_Y"][0] == pytest.approx(1.0)
    assert d["D_perp_Y"]["spectrum_Eh"] == pytest.approx([1.0, 2.0])
    assert d["full_ritz_with_guard_Eh"] == pytest.approx([-3.0, -2.0, -1.0])
    a = inspect_modes(*_fixture(True))
    assert a["patterns"][0]["pattern"] == "negative_witness_outside_Y"
    assert a["all_V"]["D_perp_Y"]["spectrum_Eh"][0] == pytest.approx(-1.6)
    assert a["patterns"][1]["pattern"] == "negative_witness_mostly_in_Y"
    assert a["patterns"][2]["pattern"] == "no_negative_mode_observed_in_halves"


def test_fixed_directions_do_not_reselect_on_validation_half():
    s, k, p, a, old, prop, shifts = _fixture()
    k[4:, :, :] = np.diag([-3.0, -1.0, 1.0, 2.0, 3.0, -2.0])
    report = inspect_modes(s, k, p, a, old, prop, shifts)
    assert report["patterns"][0]["pattern"] == "inconclusive"
    for fold in report["cross_fits"]:
        assert fold["D"]["spectrum_Eh"][0] == pytest.approx(-2.0)
        assert fold["D"]["held_fixed_vectors"]["rayleigh_Eh"][0] == pytest.approx(3.0)


def test_basis_change_and_target_rank():
    s, k, p, a, old, prop, shifts = _fixture(True)
    ref = inspect_modes(s, k, p, a, old, prop, shifts)
    lmat = np.eye(6)
    lmat[2:, 2:] = np.array([[1, 0, 0.3, -0.1], [0, 1, 0.7, 0.8], [0, 0, 0.02, 0.5], [0, 0, 0, 1]])
    b = np.linalg.solve(lmat, a)
    changed = inspect_modes(lmat.T @ s @ lmat, lmat.T @ k @ lmat, p, b, old, prop, shifts)
    for name in ("D", "D_perp_Y"):
        np.testing.assert_allclose(
            changed["all_V"][name]["spectrum_Eh"], ref["all_V"][name]["spectrum_Eh"], atol=1e-9
        )
    assert changed["patterns"] == ref["patterns"]
    a[p:, 1] = a[p:, 0]
    assert inspect_modes(s, k, p, a, old, prop, shifts)["status"] == "unresolved"


def test_held_out_rank_loss_never_truncated():
    s, k, p, a, old, prop, shifts = _fixture()
    s[4:, -1, -1] = 0
    result = inspect_modes(s, k, p, a, old, prop, shifts)
    assert result["status"] == "unresolved" and "patterns" not in result


def test_binding_and_raw_digest(tmp_path):
    s, k, p, a, old, prop, shifts = _fixture()
    root = tmp_path
    rawpath = root / "raw_moments.npz"
    bpath = root / "blocks.npz"
    np.savez(rawpath, S_V=s, K_V=k, E_old=old, E_proposed=prop, columns_tracked=a)
    np.savez(
        bpath,
        A=k[0, :p, :p],
        S_ZZ=np.eye(2),
        S_ZF=np.zeros((2, 2)),
        K_ZZ=k[0, p : p + 2, p : p + 2],
        K_TD=k[0, :p, p:],
    )
    who = {"model_digest": "example"}
    meta = {
        "identity": who,
        "exact_zz": True,
        "raw_moments_sha256": _sha(rawpath),
        "blocks_sha256": _sha(bpath),
    }
    info = {
        "schema": "nwo.repair.refresh_diagnostic.v1",
        "identity": who,
        "validation": {"groups": 8, "center_keys": list(range(8))},
        "E_old_Eh": old.tolist(),
        "E_proposed_Eh": prop.tolist(),
    }
    (root / "diagnose.json").write_text(json.dumps(info))
    (root / "blocks.json").write_text(json.dumps(meta))
    result = audit(root, root, shifts)
    assert result["original"]["patterns"] == result["orthogonal"]["patterns"]
    json.dumps(result, allow_nan=False)
    rawpath.write_bytes(rawpath.read_bytes() + b"!")
    with pytest.raises(ValueError, match="incompatible"):
        audit(root, root, shifts)
