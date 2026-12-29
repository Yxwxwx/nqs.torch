"""Real product plans against independent block and fermionic spin operators."""

from math import comb, sqrt

import numpy as np
import pytest
import torch

from nqs_torch.models import SpinAdaptedNNBF
from nqs_torch.models.spin import Couple, Spin, SpinExpansion, prepare_spin_expansion

from ._dense import _independent_spin_square
from ._spin import _sector, _sz


def _plan(a, b, s, m, **options):
    return prepare_spin_expansion(
        a + b,
        spin_tree=Couple(Spin(a), Spin(b), s),
        two_s=s,
        two_sz=m,
        decomposition="spin_quadrature",
        **options,
    )


def _spin_basis(a, b, s, m):
    # S² in the orthonormal product of two symmetric spin multiplets.
    beta = (a + b - m) // 2
    left = np.arange(max(0, beta - b), min(a, beta) + 1)
    right = beta - left
    d = (a * (a + 2) + b * (b + 2)) / 4 + 2 * (a / 2 - left) * (b / 2 - right)
    off = np.sqrt((a - left) * (left + 1) * right * (b - right + 1))[:-1]
    op = np.diag(d) + np.diag(off, 1) + np.diag(off, -1)
    e, v = np.linalg.eigh(op)
    target = s * (s + 2) / 4
    idx = np.argmin(abs(e - target))
    assert abs(e[idx] - target) < 3e-13
    return op, v[:, idx] * np.sign(v[0, idx]), zip(left.tolist(), right.tolist(), strict=True)


def test_real_quadrature_reconstructs_extremal_and_minimum_spin_multiplets():
    cases = [(21, 18, 3, 3), (20, 19, 3, -3), (3, 6, 3, -1), (0, 0, 0, 0)]
    for s in range(0, 11, 2):
        cases.extend((5, 5, s, m) for m in {-s, s})
        cases.extend((5 + s // 2, 5 - s // 2, s, m) for m in range(-s, s + 1, 2))
    for a, b, s, m in cases:
        p = _plan(a, b, s, m)
        assert p.factors.dtype == p.coefficients.dtype == torch.float64
        assert len(p.coefficients) == (a + b - s) // 4 + 1
        op, expected, sectors = _spin_basis(a, b, s, m)
        values = []
        embedded = []
        for i, j in sectors:
            string = [1] * i + [0] * (a - i) + [1] * j + [0] * (b - j)
            value = p.coefficients @ p.factors[:, range(a + b), string].prod(1)
            mass = sqrt(comb(a, i) * comb(b, j))
            values.append(float(value) * mass)
            if abs(m) == s:
                # Project the two equal singlet blocks onto all-beta or all-alpha auxiliaries.
                width = (a + b + s) // 2
                r = i + (width - a if m >= 0 else 0)
                embedded.append((-1) ** r * mass / comb(width, r))
        actual = np.asarray(values)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=5e-14)
        if embedded:
            projected = np.asarray(embedded) * np.sign(embedded[0]) / np.linalg.norm(embedded)
            np.testing.assert_allclose(actual, projected, rtol=0, atol=5e-14)
        np.testing.assert_allclose(op @ actual, s * (s + 2) / 4 * actual, rtol=0, atol=3e-12)


def test_quadrature_keeps_singlet_plan_and_rejects_invalid_spin_or_budget():
    old = prepare_spin_expansion(10, two_s=0, two_sz=0, decomposition="singlet_quadrature")
    assert old.fingerprint == _plan(5, 5, 0, 0).fingerprint
    with pytest.raises(ValueError, match="minimum"):
        _plan(5, 5, 4, 0)
    with pytest.raises(ValueError, match="symmetric"):
        prepare_spin_expansion(
            4,
            two_s=2,
            two_sz=2,
            decomposition="spin_quadrature",
            spin_tree=Couple(Couple(Spin(1), Spin(1), 0), Spin(2), 2),
        )
    with pytest.raises(MemoryError, match="3 terms"):
        _plan(5, 5, 2, 2, max_spin_terms=2)
    with pytest.raises(MemoryError):
        _plan(7, 3, 4, -2, memory_budget_bytes=1)


def test_prefixed_spin_expansion_rejects_incomplete_state():
    model = SpinAdaptedNNBF(_sz(5, 6, 2), two_s=2, decomposition="spin_quadrature")
    state: dict[str, object] = dict(model.state_dict(prefix="head."))
    plan = SpinExpansion.from_state_dict(state, prefix="head.")
    assert plan.representation == "hole" and plan.two_sz == -2
    with pytest.raises(ValueError, match="metadata"):
        SpinExpansion.from_state_dict({**state, "head._extra_state": {}}, prefix="head.")
    with pytest.raises(ValueError, match="tensor"):
        SpinExpansion.from_state_dict({**state, "head._spin_weights": None}, prefix="head.")
    with pytest.raises(ValueError, match="incomplete imaginary"):
        SpinExpansion.from_state_dict(
            {**state, "head._spin_weights_imag": torch.zeros_like(plan.coefficients)},
            prefix="head.",
        )
    corrupt = model.state_dict()
    corrupt["_extra_state"]["spin_loss"] = float("nan")
    with pytest.raises(ValueError, match="spin_loss"):
        model.load_state_dict(corrupt)
    del state["head._spin_factors"]
    with pytest.raises(KeyError, match="_spin_factors"):
        SpinExpansion.from_state_dict(state, prefix="head.")


@pytest.mark.distributed
def test_spin_quadrature_fock_phase_gradient_and_checkpoint(distributed_device):
    torch.manual_seed(392)
    for ne, m in ((6, 2), (8, 2), (8, 0)):
        space = _sz(7, ne, m)
        x = _sector(space).to(distributed_device)
        tree = Couple(Spin(3), Spin(3), 2) if m else None

        def model(method, plan=None):
            return SpinAdaptedNNBF(
                space,
                two_s=2,
                two_sz=m,
                spin_tree=tree,
                decomposition=method,
                hidden_sizes=(12,),
                n_orbital_sets=2,
                spin_expansion=plan,
            ).to(distributed_device)

        fast = model("spin_quadrature")
        reference = model("fourier")
        assert fast.backbone is not None and reference.backbone is not None
        reference.backbone.load_state_dict(fast.backbone.state_dict())
        assert fast.n_spin_terms == 2 and fast.two_sz_effective == (m if ne == 6 else -m)
        assert fast.spin_loss < 1e-24

        def run(net):
            y = net.amplitude(x).real
            return y, torch.autograd.grad(y.sum(), tuple(net.parameters()))

        result = run(fast)
        torch.testing.assert_close(result, run(reference), rtol=1e-9, atol=1e-12)
        state_vector = result[0].detach().cpu().numpy()
        residual = _independent_spin_square(x.cpu(), 7) @ state_vector - 2 * state_vector
        assert np.linalg.norm(residual) < 2e-11 * np.linalg.norm(state_vector)
        state = fast.state_dict()
        loaded = model("spin_quadrature", SpinExpansion.from_state_dict(state))
        loaded.load_state_dict(state)
        with torch.no_grad():
            torch.testing.assert_close(loaded.amplitude(x), result[0], rtol=1e-9, atol=1e-12)
