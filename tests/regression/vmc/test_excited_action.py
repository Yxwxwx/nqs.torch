"""Cross-state operator actions and sample-space updates at nodes."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
import torch
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch._precision.failure import NumericalValueError
from nqs_torch.gradient import det_action, node_safe_det, row_replacement_det_action
from nqs_torch.hilbert import Q, Space
from nqs_torch.local_energy import apply_operator, apply_operator_pair
from nqs_torch.models import StateCollection
from nqs_torch.objective import NES, OverlapPenalty
from nqs_torch.optimizer import MinSR, solve_natural_gradient
from nqs_torch.sampler import ExactSum, NESMetropolis, TupleBatch
from nqs_torch.vqs import MultiState
from tests._fixtures.dense import _DenseOp, _TableState
from tests._fixtures.excited import _make_hubbard_3orb


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_direct_multicolumn_action_uses_node_safe_complex_weights(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(3, target=driver.Q(1, 1))
    h1 = np.array([[0.3, 0.05, 0], [0.05, -0.2, 0], [0, 0, 0.1]])
    H = driver.get_qc_hamiltonian(h1e=h1, g2e=np.zeros((3,) * 4), ecore=0.7)
    configs = H.space.index.unrank(torch.arange(3)).to(device)
    raw = np.array([[0, 1j], [1, -2j], [-0.5j, 1]])
    family = StateCollection([_TableState(H.space, col.real, col.imag) for col in raw.T]).to(device)
    scales = torch.tensor([[0.0, 0.5], [0.1, -0.3], [-0.2, 0.2]], device=device)
    # Each connected row has only one weak event. Importance sampling is exact even for one draw.
    with torch.no_grad():
        expected = apply_operator(H, family, configs, log_scale=scales, execution="torch")
        got = apply_operator(
            H,
            family,
            configs,
            log_scale=scales,
            method="direct",
            threshold=0.1,
            n_draws=3,
            generator=torch.Generator(device=device).manual_seed(17),
        )
    torch.testing.assert_close(got, expected, atol=1e-14, rtol=1e-13)


@pytest.mark.parametrize("estimator", ["tuple", "marginal"])
def test_born_minsr_fits_either_blocks_or_tangent_products(monkeypatch, estimator):
    rng = np.random.default_rng(92)
    dimension = 128
    n_tuples, n_states = (32, 4) if estimator == "tuple" else (8, 2)
    space = Space([[Q(groups=())] * dimension])
    x = space.index.unrank(torch.arange(n_tuples * n_states)).reshape(n_tuples, n_states, 1)
    H = _DenseOp(space, np.diag(rng.normal(size=dimension)))
    models = [
        _TableState(space, rng.normal(size=dimension), rng.normal(size=dimension))
        for _ in range(n_states)
    ]
    state = MultiState(
        space,
        model=StateCollection(models),
        sampling=NESMetropolis(mode="born"),
        chunk_size=n_states * 2,
        n_samples=n_tuples,
    )
    state.set_fixed_batch(TupleBatch(x, torch.zeros(n_tuples, dtype=torch.float64)))
    objective = NES(energy_reduction="mean", born_estimator=estimator)
    evaluation = objective.evaluate(H, state, need_tangent=True)
    tangent = evaluation.tangent
    assert tangent is not None and tangent.design_blocks_fn is not None
    assert evaluation.target is not None
    design = tangent.design_matrix()
    panels = tuple(tangent.design_blocks_fn(dimension))
    assert all(part.shape[1] == dimension for part in panels)
    torch.testing.assert_close(torch.cat(panels, dim=1), design)

    def solve(solver):
        return solve_natural_gradient(
            solver, tangent=tangent, force=evaluation.force, target=evaluation.target
        )

    gram = design @ design.T
    gram.diagonal().add_(0.1)
    expected = design.T @ torch.linalg.solve(gram, evaluation.target)
    torch.testing.assert_close(solve(MinSR(diag_shift=0.1)).direction, expected)
    tangent.release_cache()

    def unexpected_design():
        pytest.fail("bounded MinSR materialized the complete design")

    monkeypatch.setattr(tangent, "design_fn", unexpected_design)
    monkeypatch.setattr(tangent, "replicated_gram_fn", None)
    for solver in (
        MinSR(diag_shift=0.1, memory_budget_bytes=500_000),
        MinSR(diag_shift=0.1, memory_budget_bytes=160_000 if estimator == "tuple" else 255_000),
        MinSR(diag_shift=0.1, memory_budget_bytes=100_000, solver="cg", tolerance=1e-10),
    ):
        actual = solve(solver)
        torch.testing.assert_close(actual.direction, expected, atol=1e-9, rtol=1e-9)
        assert actual.residual < 1e-9


def test_cross_state_action_and_nodes():
    rng = np.random.default_rng(202)
    H = _make_hubbard_3orb()
    space = H.space
    x_all = space.index.unrank(torch.arange(space.index.dimension))
    d = len(x_all)

    space_axis = Space([[Q(groups=())] * 2])
    x_axis = torch.tensor([[0], [1]], dtype=torch.int64)
    phase = 3e-13
    raw = np.array([[2.0, np.exp(1j * phase)], [1.0j, -4.0 + 0j]])
    family_axis = StateCollection([_TableState(space_axis, col.real, col.imag) for col in raw.T])
    scales = torch.tensor(np.log([2.0, 4.0]))
    with pytest.raises(ValueError, match="ambiguous"):
        family_axis.amplitude(x_axis, log_scale=scales)
    with pytest.raises(ValueError, match="ambiguous"):
        apply_operator(_DenseOp(space_axis, np.eye(2)), family_axis, x_axis, log_scale=scales)
    h_axis = np.array([[1.0, 0.5], [0.5, 2.0]])
    for chunk in (1, 2, 3, 32):
        with torch.no_grad():
            got = apply_operator(
                _DenseOp(space_axis, h_axis),
                family_axis,
                x_axis,
                log_scale=scales[None],
                chunk_size=chunk,
            )
        np.testing.assert_allclose(got.numpy(), (h_axis @ raw) / [2.0, 4.0], rtol=1e-14, atol=1e-15)
        duplicate = family_axis.amplitude(x_axis[:1].expand(2, 1), log_scale=scales[None])
        torch.testing.assert_close(duplicate[0], duplicate[1], atol=0, rtol=0)
    torch.testing.assert_close(
        family_axis.amplitude(x_axis, log_scale=scales[:, None]),
        torch.tensor(raw / np.array([[2.0], [4.0]])),
    )

    class _ScalarScale(nn.Module):
        base: torch.Tensor

        def __init__(self):
            super().__init__()
            self.offset = nn.Parameter(torch.zeros(2, dtype=torch.float64))
            self.register_buffer("base", torch.tensor([-800.0, 800.0], dtype=torch.float64))

        def forward(self, x):
            return (self.base + self.offset)[x[:, 0]]

        def amplitude(self, x, *, log_scale=0.0):
            assert torch.as_tensor(log_scale).ndim == 0
            return (self(x) - log_scale).exp()

    scalar_model = _ScalarScale()
    extreme_action = apply_operator(
        _DenseOp(space_axis, np.diag([-1.0, 2.0])),
        StateCollection([scalar_model]),
        x_axis,
        log_scale=scalar_model.base[:, None],
        chunk_size=2,
    )
    expected = torch.tensor([-1.0, 2.0], dtype=torch.float64)
    torch.testing.assert_close(extreme_action[:, 0].real, expected)
    (grad_scalar,) = torch.autograd.grad(extreme_action.real.sum(), scalar_model.offset)
    torch.testing.assert_close(grad_scalar, expected)

    coefficient = torch.tensor([-1e-300], dtype=torch.float64)
    combination = StateCollection([scalar_model]).linear_combination(coefficient)
    expected_amp = -(800.0 + coefficient.abs().log()).exp()
    mixed_amp = combination.amplitude(x_axis[1:])
    torch.testing.assert_close(mixed_amp, expected_amp)
    (mixed_grad,) = torch.autograd.grad(mixed_amp.sum(), scalar_model.offset)
    torch.testing.assert_close(
        mixed_grad, torch.cat((torch.zeros_like(expected_amp), expected_amp))
    )

    class _TinyPhase(nn.Module):
        def forward(self, x):
            imag = x.to(torch.float64)[:, 0] * 3e-13
            return torch.complex(torch.zeros_like(imag), imag)

    with torch.no_grad():
        actual = apply_operator(_DenseOp(space_axis, np.eye(2)), _TinyPhase(), x_axis)
    torch.testing.assert_close(
        actual.imag, torch.tensor([0.0, 3e-13], dtype=torch.float64), atol=1e-25, rtol=1e-14
    )

    # Subcase U2.1: Raw multi-column action with single-entry zero (Phi_{0,0}=0) vs independent H.to_dense()
    c_re = rng.normal(size=(d, 3))
    c_im = rng.normal(size=(d, 3))
    c_re[0, 0] = 0.0
    c_im[0, 0] = 0.0
    fam = StateCollection([_TableState(space, c_re[:, a], c_im[:, a]) for a in range(3)])
    H_mat = H.to_scipy_csr().toarray()
    with torch.no_grad():
        B_exact = apply_operator(H, fam, x_all).numpy()
        assert float(np.max(np.abs(B_exact - H_mat @ (c_re + 1j * c_im)))) < 1e-13, (
            "[U2.1] raw action"
        )

        # Semistochastic action conditional expectation unbiasedness + zero double-counting
        gen = torch.Generator().manual_seed(77)
        acc = np.zeros_like(B_exact)
        n_rep = 400
        for _ in range(n_rep):
            b1, b2 = apply_operator_pair(H, fam, x_all, threshold=1.5, n_draws=16, generator=gen)
            acc += 0.5 * (b1.numpy() + b2.numpy())
        semi_err = float(np.max(np.abs(acc / n_rep - B_exact)))
        assert semi_err < 0.15, f"[U2.1] semistochastic action biased: {semi_err}"

        # P0-1 regression: NaN in forward/amplitude must raise NumericalValueError, never silently return 0
        class _NanAmpModel(nn.Module):
            def forward(self, x):
                return torch.full((len(x),), float("nan"), dtype=torch.float64, device=x.device)

            def amplitude(self, x, *, log_scale=0.0):
                return torch.full((len(x),), float("nan"), dtype=torch.float64, device=x.device)

        with pytest.raises(NumericalValueError, match="NaN|nonfinite"):
            apply_operator(H, _NanAmpModel(), x_all[:2])

        # P0-2 regression: repeated center rows with extreme per-row log_scale [-800, +800] must not overflow
        space_ext = Space([[Q(groups=())] * 2])
        H_ext = _DenseOp(space_ext, np.diag([1.0, 1.0]))

        class _ExtremeScaleModel(nn.Module):
            def forward(self, x):
                return torch.where(x[:, 0] == 0, 800.0, -800.0).to(torch.float64)

        x_dup = torch.tensor([[0], [1], [1]], dtype=torch.int64)
        sc_dup = torch.tensor([800.0, -800.0, -800.0], dtype=torch.float64)
        act_dup = apply_operator(H_ext, _ExtremeScaleModel(), x_dup, log_scale=sc_dup)
        torch.testing.assert_close(
            act_dup.real, torch.ones(3, dtype=torch.float64), atol=1e-12, rtol=1e-12
        )

    # Subcase U2.2: Cofactor JVP/VJP adjoint identity & det_action vs row_replacement at singular & near-zero
    for k in (1, 2, 3, 4):
        for kind in ("regular", "rank_k_minus_1", "near_zero"):
            M_np = rng.normal(size=(2, k, k)) + 1j * rng.normal(size=(2, k, k))
            if kind == "rank_k_minus_1":
                if k == 1:
                    M_np[:] = 0.0
                else:
                    M_np[0, -1] = 0.4 * M_np[0, 0] - 0.3j * M_np[0, 0]
            elif kind == "near_zero":
                if k == 1:
                    M_np[:] = 1e-12
                else:
                    M_np[0, -1] = M_np[0, 0] + 1e-11
            B_np = rng.normal(size=(2, k, k)) + 1j * rng.normal(size=(2, k, k))
            M = torch.tensor(M_np, dtype=torch.complex128, requires_grad=True)
            B = torch.tensor(B_np, dtype=torch.complex128)
            # Independent NumPy row replacements give the directional action.
            np_ref = np.zeros(2, dtype=np.complex128)
            for bi in range(2):
                for ri in range(k):
                    repl = M_np[bi].copy()
                    repl[ri, :] = B_np[bi, ri, :]
                    np_ref[bi] += np.linalg.det(repl)
            action = det_action(M.detach(), B)
            assert isinstance(action, torch.Tensor)
            if k == 1 and kind == "rank_k_minus_1":
                with_stats, stats = det_action(M.detach(), B, return_diagnostics=True)
                torch.testing.assert_close(with_stats, action, rtol=0, atol=0)
                assert stats == {"n_singular_fallback": 0, "n_zero_det": 2}
            assert float(np.max(np.abs(action.numpy() - np_ref))) < 1e-10, (
                f"[U2.2] det_action vs independent np.linalg.det mismatch K={k} {kind}"
            )
            assert (
                float((action - row_replacement_det_action(M.detach(), B)).abs().max().item())
                < 1e-10
            ), f"[U2.2] det_action mismatch K={k} {kind}"
            u = torch.tensor(
                rng.normal(size=(2, k, k)) + 1j * rng.normal(size=(2, k, k)), dtype=torch.complex128
            )
            v = torch.tensor(
                rng.normal(size=(2,)) + 1j * rng.normal(size=(2,)), dtype=torch.complex128
            )
            jv = torch.func.jvp(node_safe_det, (M.detach(),), (u,))[1]
            (vj,) = torch.autograd.grad(node_safe_det(M), M, grad_outputs=v)
            assert (
                abs(
                    float((v.conj() * jv).real.sum().item())
                    - float((vj.conj() * u).real.sum().item())
                )
                < 1e-11
            ), f"[U2.2] complex cofactor adjoint mismatch K={k} {kind}"

    dup = torch.tensor(
        [[1, 1, 1, 1], [1, 1, 1, 1], [1, 2, 3, 4], [5, 2, 1, 7]],
        dtype=torch.float64,
        requires_grad=True,
    )
    value = node_safe_det(dup)
    assert value == 0
    (gradient,) = torch.autograd.grad(value, dup)
    assert gradient[0].norm() > 0
    torch.testing.assert_close(gradient[0], -gradient[1], atol=1e-13, rtol=1e-13)

    # Subcase U2.3: Appendix A global determinant node counterexample
    space3 = Space([[Q(groups=())] * 3])
    H3 = _DenseOp(space3, np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]))

    class _NodePair(nn.Module):
        n_states = 2

        def __init__(self):
            super().__init__()
            self.space = space3
            self.theta = nn.Parameter(torch.tensor(0.0, dtype=torch.float64))

        def amplitude(self, x, *, log_scale=0.0):
            idx = x[:, 0]
            out = torch.zeros((len(x), 2), dtype=torch.float64, device=x.device)
            out[:, 0] = (idx == 0).to(torch.float64)
            out[:, 1] = (idx == 1).to(torch.float64) + self.theta * (idx == 2).to(torch.float64)
            sc = torch.as_tensor(log_scale, dtype=torch.float64, device=x.device)
            return out * (-(sc[None, :] if sc.ndim == 1 and len(sc) == 2 else sc)).exp()

        def forward(self, x):
            amp = self.amplitude(x)
            return torch.complex(amp.abs().log(), (amp < 0).to(torch.float64) * torch.pi)

    node_mod = _NodePair()
    x_tup = torch.tensor(
        [[[a], [b]] for a, b in itertools.product(range(3), repeat=2)], dtype=torch.int64
    )
    with torch.no_grad():
        om = node_safe_det(node_mod.amplitude(x_tup.reshape(-1, 1)).reshape(9, 2, 2))
        u_meas = om.square() + 0.1 / 9.0
        q_w = u_meas / u_meas.sum()
    st_g = MultiState(
        space3,
        model=node_mod,
        sampling=NESMetropolis(guide_strength=0.1, mode="guided", n_chains=4, n_discard=0),
        n_samples=9,
    )
    st_g.set_fixed_batch(TupleBatch(x_tup, u_meas.log(), weights=q_w))
    ev_g = NES().evaluate(H3, st_g, need_tangent=True)
    assert abs(ev_g.force.item() - 2.0) < 1e-12, f"[U2.3] guided node grad={ev_g.force.item()}"

    nz = om.abs() > 0
    st_b = MultiState(
        space3,
        model=node_mod,
        sampling=NESMetropolis(mode="born", n_chains=4, n_discard=0),
        n_samples=int(nz.sum().item()),
    )
    st_b.set_fixed_batch(TupleBatch(x_tup[nz], om[nz].square().log()))
    ev_b = NES().evaluate(H3, st_b)
    assert abs(ev_b.force.item()) < 1e-12, (
        "[U2.3] naive Born restricted to support should miss node grad"
    )

    # Subcase U2.4: Differentiating a node without .amplitude raises ValueError (no silent zero grad)
    class _NoAmpNode(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = nn.Parameter(torch.tensor(0.0, dtype=torch.float64))

        def forward(self, x):
            idx = x[:, 0]
            val = torch.where(idx == 0, torch.ones_like(self.p), self.p)
            return val.abs().log()

    st_noamp = MultiState(space3, model=StateCollection([_NoAmpNode()]), sampling=ExactSum())
    with pytest.raises(ValueError, match="amplitude"):
        OverlapPenalty().evaluate(H3, st_noamp)

    # Subcase U2.5 (197a218 protection): scale_amplitude negative-exponent backward, JVP, and vmap
    from nqs_torch._wavefunction import scale_amplitude

    limits = torch.tensor([torch.finfo(torch.float64).max, 5e-324, 0.0], dtype=torch.float64)
    shrink = torch.tensor(-0.6, dtype=torch.float64)
    expected_limits = limits * math.exp(-0.6)
    at_limits = scale_amplitude(limits.clone().requires_grad_(), shrink)
    torch.testing.assert_close(at_limits, expected_limits, atol=0, rtol=2e-15)
    zero = torch.zeros_like(limits, requires_grad=True)
    (cotangent,) = torch.autograd.grad(scale_amplitude(zero, shrink), zero, grad_outputs=limits)
    torch.testing.assert_close(cotangent, expected_limits, atol=0, rtol=2e-15)
    tangent = torch.func.jvp(lambda z: scale_amplitude(z, shrink), (zero.detach(),), (limits,))[1]
    torch.testing.assert_close(tangent, expected_limits, atol=0, rtol=2e-15)

    for exp_val in (-5.0, -50.0, 12.0):
        x_in = torch.tensor([1.5 + 0.5j, -0.7 + 0.2j], dtype=torch.complex128, requires_grad=True)
        sc_t = torch.tensor([exp_val, exp_val - 1.3], dtype=torch.float64, requires_grad=True)
        y_sc = scale_amplitude(x_in, sc_t)
        expected = x_in.detach() * sc_t.exp()
        torch.testing.assert_close(y_sc.detach(), expected, atol=1e-14, rtol=1e-13)
        cot = torch.tensor([0.3 - 0.4j, 0.8 + 0.1j], dtype=torch.complex128)
        g_x, g_scale = torch.autograd.grad(y_sc, (x_in, sc_t), grad_outputs=cot)
        torch.testing.assert_close(g_x, cot * sc_t.exp(), atol=1e-14, rtol=1e-13)
        torch.testing.assert_close(g_scale, (expected.conj() * cot).real, atol=1e-14, rtol=1e-13)
        u_dir = torch.tensor([0.2 + 0.7j, -0.5 + 0.3j], dtype=torch.complex128)
        jv_sc = torch.func.jvp(lambda z: scale_amplitude(z, sc_t), (x_in.detach(),), (u_dir,))[1]
        torch.testing.assert_close(jv_sc, u_dir * sc_t.exp(), atol=1e-14, rtol=1e-13)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_vmapped_scale_retains_parameter_gradients_at_fixed_and_moving_gauges(device):
    from nqs_torch._wavefunction import scale_amplitude

    x = torch.tensor([1 + 2j, 0, -1j], dtype=torch.complex128, device=device, requires_grad=True)
    scales = torch.tensor([0.2, -0.8, 0.1], dtype=torch.float64, device=device)
    cotangent = torch.tensor([2 - 1j, 3 + 1j, -4j], dtype=x.dtype, device=device)
    mapped = torch.vmap(scale_amplitude)
    for trainable in (False, True):
        shift = scales.requires_grad_(trainable)
        result = mapped(x, shift)
        expected = x * scales.exp()
        torch.testing.assert_close(result, expected, atol=2e-15, rtol=2e-15)
        args = (x, shift) if trainable else (x,)
        for derivative, reference in zip(
            torch.autograd.grad(result, args, cotangent),
            torch.autograd.grad(expected, args, cotangent),
            strict=True,
        ):
            torch.testing.assert_close(derivative, reference, atol=2e-15, rtol=2e-15)
    tangent = torch.func.jvp(mapped, (x, scales), (cotangent, -scales))[1]
    torch.testing.assert_close(
        tangent, (cotangent - x * scales) * scales.exp(), atol=3e-15, rtol=2e-15
    )
