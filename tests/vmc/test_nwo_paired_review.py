"""Synthetic archive review tests. No GPU, PySCF or external inputs."""

import hashlib
import json

import numpy as np
import pytest

from tools.validation.nwo_phase3_repair.paired_review import errors, moments, review

REF = np.array([-116.6056088, -116.5456422, -116.5434713])


def _inputs(root):
    lock = root / "lock.json"
    lock.write_text(json.dumps({"lock_id": "dev1"}))
    ref = root / "ref.json"
    ref.write_text(json.dumps({"energies_Eh": REF.tolist()}))
    return root, lock, ref


def _audit(root, tag, repeat, shift, status="ok", fixed=False, arm="nes"):
    top = root / "rescore" / tag
    top.mkdir(parents=True)
    ident = dict(
        case_id="Fe20",
        arm=arm,
        seed=731,
        attempt=4000,
        model_digest="a" * 64,
        source_schema="nwo.phase3.nes_checkpoint.v1"
        if arm == "nes"
        else "nwo.phase3.checkpoint.v1",
        lock_id="dev1",
        lock_sha256=hashlib.sha256((root / "lock.json").read_bytes()).hexdigest(),
        checkpoint_sha256="b" * 64,
        freeze_selection=fixed,
        joint_a2=False,
        pool=4,
        outer=32,
        groups=4,
        weak_draws=16,
        threshold_Eh=0.02,
        forward_chunk=32,
        device="cuda",
        repeat=repeat,
    )
    block = {"status": status}
    if shift is not None:
        e = REF + [0.0, shift, 0.0]
        d = np.ones((4, 3))
        d[0] = 3
        block.update(
            B_energies_Eh=e.tolist(),
            B_group_denominators=d.tolist(),
            B_group_numerators=(d * e).tolist(),
        )
    summary = {}
    for law in ("pooled", "original"):
        item = dict(
            ident,
            law=law,
            log_scales=[0] * 3,
            same_coefficients_as_original=True,
            panels={"B": [{"center_key": i + repeat * 12} for i in range(4)]},
            result=block if arm == "nes" else {"modes": {arm: block}},
        )
        (top / law).mkdir()
        (top / law / "audit.json").write_text(json.dumps(item))
        if fixed:
            np.savez(top / law / "raw.npz", **{"coeff_" + arm: np.eye(3)})
        summary[law] = block
    (top / "comparison.json").write_text(json.dumps(dict(ident, comparison=summary)))
    return top


def test_gap_covariance_and_ratio_replay():
    e = REF + [0, 0.001, -0.001]
    d = np.ones((5, 3))
    n = e + np.arange(5)[:, None] * 0.01
    row = moments(n, d)
    assert max(row["conditional_gap_se_mEh"]) < 1e-9
    np.testing.assert_allclose(row["E_Eh"], e + 0.02, atol=1e-11, rtol=0)
    assert errors([-116.491, -116.487, -116.489], REF)["d_gap_mEh"] == pytest.approx(60.1375)
    d[1:, 0] = 0
    assert moments(n, d)["conditional_gap_se_mEh"] is None
    d[0, 1] = -1
    with pytest.raises(ValueError):
        moments(n, d)


def test_unresolved_not_silently_filtered_and_mean_error_not_commuted(tmp_path):
    inputs = _inputs(tmp_path)
    _audit(tmp_path, "r0", 0, 0.03)
    _audit(tmp_path, "r1", 1, -0.03, status="unresolved")
    report = review(*inputs)
    assert not report["rejected"]
    assert len(report["aggregates"]) == 2
    for row in report["aggregates"]:
        assert row["status_counts"] == {"ok": 1, "unresolved": 1}
        assert "non_ok_included" in row["warnings"]
        assert row["error_of_mean_E"]["d_gap_mEh"] < 1e-9
        assert row["mean_of_repeat_errors"]["d_gap_mEh"] == pytest.approx(30.0)
        assert not row["ranking_allowed"]
    assert report["rows"][0]["max_group_share"] == 0.5


def test_fixed_columns_and_missing_repeats(tmp_path):
    inputs = _inputs(tmp_path)
    for i in range(2):
        top = _audit(tmp_path, str(i), i, 0.0, fixed=True, arm="sds")
    report = review(*inputs)
    assert "fixed_gauge_ratio_of_all_group_sums" in report["aggregates"][0]
    np.savez(top / "pooled" / "raw.npz", coeff_sds=2 * np.eye(3))
    row = next(r for r in review(*inputs)["aggregates"] if r["law"] == "pooled")
    assert "fixed_columns_not_verified" in row["warnings"]
    _audit(tmp_path, "r2", 2, None, status="unresolved", fixed=True, arm="sds")
    for row in review(*inputs)["aggregates"]:
        assert "missing_B_no_subset_average" in row["warnings"]
        assert "mean_E_Eh" not in row


def test_repeat_and_wrong_lock(tmp_path):
    inputs = _inputs(tmp_path)
    _audit(tmp_path, "a", 1, 0.1)
    _audit(tmp_path, "b", 1, 0.1)
    for row in review(*inputs)["aggregates"]:
        assert "duplicate_stream_or_repeat" in row["warnings"]
        assert "mean_E_Eh" not in row
    inputs[1].write_text(json.dumps({"lock_id": "replaced"}))
    assert len(review(*inputs)["rejected"]) == 2
    assert not review(*inputs)["aggregates"]


def test_trace_schema_and_mislinked_judge(tmp_path):
    from tools.validation.nwo_phase3_repair.paired_review import _branch, branch_budgets

    run = tmp_path / "trace4_pre500"
    run.mkdir()
    judge = tmp_path / "judge_trace4_pre500"
    lock = "2" * 64
    summary = {
        "args": {"arm": "sds", "seed": 731},
        "source_attempt": 500,
        "correction_attempts": 4,
        "parent": {"input": "1" * 64, "lock": lock},
        "model_digest": "9" * 64,
        "seconds_excluding_load_io": 10.0,
    }
    (run / "summary.json").write_text(json.dumps(summary))
    (run / "development.pt").write_bytes(b"placeholder")
    ident = {
        "attempt": 504,
        "lock_sha256": lock,
        "arm": "sds",
        "seed": 731,
        "model_digest": summary["model_digest"],
        "checkpoint_sha256": hashlib.sha256(b"placeholder").hexdigest(),
    }
    branch = _branch(judge, ident)
    assert branch["status"] == "linked" and branch["start"] == 500 and branch["steps"] == 4
    fake = _branch(judge, {**ident, "checkpoint_sha256": "0" * 64})
    assert fake["status"] == "unverified"
    assert branch_budgets([{**ident, "branch": fake}]) == []
    assert not branch_budgets([{**ident, "branch": branch}])[0]["wall_match_verified"]
