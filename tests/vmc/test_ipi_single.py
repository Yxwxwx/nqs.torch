"""Independent Phase V checks that do not need the development archives."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tools.validation.ipi_phase5.confirm import jackknife
from tools.validation.ipi_phase5.formal import validate
from tools.validation.ipi_phase5.model import Orbitals
from tools.validation.ipi_phase5.path import Panel
from tools.validation.ipi_phase5.run import sha, write
from tools.validation.ipi_phase5.step import signed
from tools.validation.ipi_phase5.transport import Settings, Transport

R = torch.float64


def test_signed_inverse_keeps_negative_and_nonsymmetric_terms():
    gen = torch.Generator().manual_seed(512)
    x = torch.randn(7, 3, generator=gen, dtype=R)
    rhs = torch.randn(7, generator=gen, dtype=R)
    for sampled in (False, True):
        m = torch.diag(torch.tensor([-1.0, 2.0, 4.0], dtype=R))
        if sampled:
            m[2, 0] = 1.1
        action = x @ torch.linalg.solve(x.T @ x, m)
        step, _, info = signed(x, action, rhs, not sampled, 1e-6)
        torch.testing.assert_close(step, torch.linalg.solve(m, -x.T @ rhs), rtol=1e-9, atol=1e-10)
        assert info["retained_defect"] < 1e-10
        if sampled:
            assert info["skew"] > 0.1
        else:
            assert info["negative"] == 1
        assert info["slope_half"] == pytest.approx(info["inside"] + info["outside"] + info["cross"])


def test_signed_orbit_compression_counts_original_draws():
    path = SimpleNamespace(
        canonical=lambda ids: (ids % 3, np.where(ids == 2, 0, np.where(ids > 3, -1, 1)))
    )
    panel = Panel(path, np.array([0, 0, 1, 2, 4]), np.array([3.0, 1.0, 2.0, 7.0, 9.0]), "cpu")
    assert panel.ids.tolist() == [0, 1]
    assert panel.weight.tolist() == [4.0, 11.0]
    assert panel.stats["draws"] == 5 and panel.stats["forced_nodes"] == 1


def test_delete_group_ratio_is_paired():
    ratio, se = jackknife([(0.0, 1.0), (3.0, 2.0), (5.0, 1.0)])
    assert ratio == 2
    assert se == pytest.approx(np.sqrt(2 * np.var([8 / 3, 2.5, 1.0])))


def test_spin_expansion_has_no_inverse_at_nodes():
    model = Orbitals()
    a = torch.tensor([[1, 0, 1, 0, 1, 0], [0, 1, 0, 1, 0, 1]])
    b = 1 - a
    with torch.no_grad():
        model.orbitals.weight.zero_()
        model.orbitals.bias.copy_(torch.eye(6, dtype=R).repeat(2, 1).flatten())
    value = model(a, b, torch.zeros_like(a))
    torch.testing.assert_close(value, model(b, a, torch.zeros_like(a)))
    assert torch.isfinite(
        torch.cat(
            [g.flatten() for g in torch.autograd.grad(value.sum(), tuple(model.parameters()))]
        )
    ).all()


class _State:
    def __init__(self):
        self.data = torch.tensor([0.0], dtype=R)

    def install(self, p):
        self.data = p.clone()

    def parameters_flat(self):
        return self.data.clone()


def test_rejected_second_half_cannot_commit_or_reuse_stream(monkeypatch):
    model = _State()
    engine = Transport(None, model, Settings(attempts=2), 99, lambda *a, **k: None, lambda: None)
    seen = []

    def segment(p, start, end):
        seen.append((engine.attempt, start, end, p.item()))
        model.install(p + 1)
        return p + 1, dict(ok=len(seen) not in (3, 4), rho=0.001, moved=1, overlap=0.99)

    monkeypatch.setattr(engine, "segment", segment)
    initial = dict(p=model.parameters_flat(), tau=0.0, attempt=0, h=0.125, risk=True, streak=0)
    result = engine.run(initial, lambda *a: None)
    assert result["tau"] == 0 and result["h"] == 0.03125 and model.data.item() == 0
    assert seen == [(0, 0, 0.125, 0), (0, 0, 0.0625, 0), (0, 0.0625, 0.125, 1), (1, 0, 0.0625, 0)]


def test_manifest_detects_content_changes(tmp_path):
    f = tmp_path / "matrix.csv"
    f.write_text("trial")
    lock = tmp_path / "lock.json"
    write(lock, {"files": {str(f): sha(f)}})
    digest = sha(lock)
    validate(lock, digest)
    f.write_text("another trial")
    with pytest.raises(ValueError, match="input changed"):
        validate(lock, digest)
    with pytest.raises(ValueError, match="manifest hash"):
        validate(lock, "wrong")


def test_loading_foreign_csf_basis_does_not_rotate_local_hamiltonian():
    from tools.validation.ipi_phase5.model import Vibronic

    path = SimpleNamespace(
        sign=1,
        u=np.zeros(400),
        f=np.ones(1),
        Y=np.ones((1, 5)),
        Z=np.eye(400, 2),
        ph=np.arange(400),
        rev=np.arange(400),
        parity=np.ones(1),
        occ=np.zeros((1, 6), dtype=np.int64),
        envelope=np.ones(1),
    )
    model = Vibronic(path, 3)
    before = path.Z.copy()
    saved = model.state_dict()
    saved["csf"] = saved["csf"].flip(1)
    model.load_state_dict(saved)
    np.testing.assert_array_equal(path.Z, before)
    np.testing.assert_array_equal(model.csf.numpy(), before[:, ::-1])
    with pytest.raises(ValueError, match="three electrons"):
        model(torch.zeros((1, 12), dtype=torch.long))


def test_exact_conjugate_sector_versus_canonical_rows():
    from pathlib import Path

    from tools.validation.ipi_phase5.path import Path as PPP

    if not Path("plan/ipi-phase4/SHA256SUMS").exists():
        pytest.skip("optional Phase IV molecular input bundle")
    rng = np.random.default_rng(721)
    for target in ("gs", "opt1"):
        raw, centered = PPP(target, False, 1), PPP(target, True, 1)
        all_ids = np.arange(raw.width)
        assert (raw.rows(all_ids, 1) - centered.rows(all_ids, 1)).nnz == 0
        panel = Panel.exact(centered, "cpu").connect(0.625)
        reps, phase = centered.canonical(all_ids)
        x = rng.normal(size=raw.width)
        physical = x[reps] * phase
        expected = centered.rows(all_ids, 0.625) @ physical
        actual = panel.action(torch.from_numpy(x[panel.union])).numpy()
        np.testing.assert_allclose(actual, expected[panel.ids], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(expected[phase == 0], 0, atol=1e-12)
