"""Focused U1-U9 regression suite for general excited-state and multi-state VMC."""

from __future__ import annotations

import itertools
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch._precision.failure import NumericalFailure, NumericalValueError
from nqs_torch.checkpoint import load_checkpoint, load_model_state, save_checkpoint
from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import ExcitedVMC
from nqs_torch.estimator import (
    OneBodyOperator,
    estimate_subspace,
    solve_generalized_ritz,
    subspace_principal_angles,
)
from nqs_torch.gradient import (
    det_action,
    node_safe_det,
    row_replacement_det_action,
)
from nqs_torch.hamiltonian import Connections
from nqs_torch.hilbert import Q, Space
from nqs_torch.local_energy import apply_operator, apply_operator_pair
from nqs_torch.memory import MemoryPolicy
from nqs_torch.models import (
    NNBF,
    FrozenState,
    ProductWavefunction,
    SharedBackboneStates,
    SpinAdaptedNNBF,
    StateCollection,
    TensorNetworkWavefunction,
    Transformer,
    multistate_capabilities,
)
from nqs_torch.objective import (
    NES,
    AdaptiveBetaSchedule,
    OverlapPenalty,
    SubspaceProjectorPenalty,
)
from nqs_torch.optimizer import SR, MatrixFreeSR, MinSR, solve_natural_gradient
from nqs_torch.sampler import (
    ExactSum,
    GuidedMixture,
    NESMetropolis,
    TupleBatch,
)
from nqs_torch.vqs import MultiState


def _make_hubbard_3orb():
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(3, target=driver.Q(2, 0))
    h1 = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, -1.0], [0.0, -1.0, 0.0]])
    g2 = np.zeros((3,) * 4)
    i = np.arange(3)
    g2[i, i, i, i] = 2.0
    return driver.get_qc_hamiltonian(h1e=h1, g2e=g2)


class _TableState(nn.Module):
    """Complete finite-space complex amplitude table for independent math oracles."""

    def __init__(self, space, real_init, imag_init=None):
        super().__init__()
        self.space = space
        self.re = nn.Parameter(torch.as_tensor(real_init, dtype=torch.float64).clone())
        self.im = (
            nn.Parameter(torch.as_tensor(imag_init, dtype=torch.float64).clone())
            if imag_init is not None
            else None
        )

    def _raw(self, x):
        idx = self.space.index.rank(x)
        return self.re[idx] if self.im is None else torch.complex(self.re[idx], self.im[idx])

    def amplitude(self, x, *, log_scale=0.0):
        val = self._raw(x)
        scale = torch.as_tensor(log_scale, dtype=torch.float64, device=x.device)
        return val * (-scale).exp()

    def forward(self, x):
        val = self._raw(x)
        mag = val.abs()
        phase = val.angle() if val.is_complex() else (val < 0).to(torch.float64) * torch.pi
        return torch.complex(mag.log(), torch.where(mag == 0, 0.0, phase))


class _DenseOp:
    """Small exact dense Hermitian or non-Hermitian matrix operator on a finite Space."""

    def __init__(self, space, matrix):
        self.space = space
        arr = np.asarray(matrix)
        self.dtype = torch.complex128 if np.iscomplexobj(arr) else torch.float64
        self._mat = torch.as_tensor(arr, dtype=self.dtype)

    def connections(self, x, *, execution="auto"):
        idx = self.space.index.rank(x)
        d = self._mat.shape[0]
        all_s = self.space.index.unrank(torch.arange(d, device=x.device))
        diags = self._mat[idx, idx]
        r_states, r_vals, counts = [], [], []
        for r in idx.tolist():
            row = self._mat[r]
            cols = ((torch.arange(d) != r) & (row != 0)).nonzero(as_tuple=False).squeeze(-1)
            counts.append(len(cols))
            if len(cols):
                r_states.append(all_s[cols])
                r_vals.append(row[cols])
        offsets = torch.zeros(len(idx) + 1, dtype=torch.int64, device=x.device)
        if len(idx):
            offsets[1:] = torch.tensor(counts, dtype=torch.int64).cumsum(0)
        states = (
            torch.cat(r_states, dim=0)
            if r_states
            else torch.empty((0, x.shape[1]), dtype=torch.int64, device=x.device)
        )
        vals = (
            torch.cat(r_vals, dim=0)
            if r_vals
            else torch.empty(0, dtype=self.dtype, device=x.device)
        )
        return Connections(diagonal=diags, row_offsets=offsets, states=states, values=vals)


class _SharedMultiHead(nn.Module):
    """Ordinary PyTorch module with a shared trunk and K complex heads."""

    def __init__(self, space, n_states, hidden=12, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.space = space
        self.n_states = n_states
        n_sites = len(space.dims)
        d_loc = max(space.dims)
        self.d_loc = d_loc
        self.trunk = nn.Sequential(
            nn.Linear(n_sites * d_loc, hidden, dtype=torch.float64),
            nn.Tanh(),
        )
        self.head = nn.Linear(hidden, 2 * n_states, dtype=torch.float64)

    def forward(self, x):
        feat = torch.nn.functional.one_hot(x, self.d_loc).to(torch.float64).flatten(1)
        out = self.head(self.trunk(feat)).reshape(len(x), self.n_states, 2)
        return torch.complex(out[..., 0], out[..., 1])


class _PlainCorrelator(nn.Module):
    """Ordinary nn.Module correlator returning complex log amplitudes [B]."""

    def __init__(self, n_sites=3, d_loc=4, hidden=8, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.d_loc = d_loc
        self.net = nn.Sequential(
            nn.Linear(n_sites * d_loc, hidden, dtype=torch.float64),
            nn.Tanh(),
            nn.Linear(hidden, 2, dtype=torch.float64),
        )

    def forward(self, x):
        feat = torch.nn.functional.one_hot(x, self.d_loc).to(torch.float64).flatten(1)
        la, ph = self.net(feat).unbind(-1)
        return torch.complex(la, ph)


def _fd_grad(obj, H, state, eps=1e-6):
    ev = obj.evaluate(H, state, need_tangent=False)
    layout = ev.layout
    base = layout.pack_parameters()
    fd = torch.zeros_like(base)
    for idx in range(len(base)):
        for sign, coef in ((+1.0, 1.0), (-1.0, -1.0)):
            vec = base.clone()
            vec[idx] += sign * eps
            with torch.no_grad():
                for p, v in zip(layout.parameters, layout.unflatten(vec), strict=True):
                    p.copy_(v)
            fd[idx] += coef * obj.evaluate(H, state, need_tangent=False).loss.item() / (2 * eps)
    with torch.no_grad():
        for p, v in zip(layout.parameters, layout.unflatten(base), strict=True):
            p.copy_(v)
    return ev, fd


def _independent_spin_square(x, n_sites):
    def step(bits, mode, create):
        if bool(bits & (1 << mode)) == create:
            return None
        return bits ^ (1 << mode), (-1) ** ((bits & ((1 << mode) - 1)).bit_count())

    def ladder(bits, up):
        out = {}
        for orb in range(n_sites):
            a, b = 2 * orb, 2 * orb + 1
            ann, cre = (b, a) if up else (a, b)
            first = step(bits, ann, False)
            if first is not None:
                second = step(first[0], cre, True)
                if second is not None:
                    out[second[0]] = first[1] * second[1]
        return out

    bitstrings = [sum(n << (2 * j) for j, n in enumerate(row)) for row in x.tolist()]
    pos = {b: i for i, b in enumerate(bitstrings)}
    mat = np.zeros((len(x), len(x)))
    for i, (row, b) in enumerate(zip(x.tolist(), bitstrings, strict=True)):
        mz = sum((n & 1) - (n >> 1) for n in row) / 2
        mat[i, i] = mz**2
        for up in (True, False):
            for mid, c1 in ladder(b, up).items():
                for dst, c2 in ladder(mid, not up).items():
                    mat[pos[dst], i] += 0.5 * c1 * c2
    return mat


# ---------------------------------------------------------------------------
# U1: Objective math, gauge invariance, K=1, and explicit SR/MinSR/MatrixFree
# ---------------------------------------------------------------------------
def test_excited_objective_math():
    rng = np.random.default_rng(101)
    space = Space([[Q(groups=())] * 4])
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H_np = 0.5 * (A + A.conj().T)
    H = _DenseOp(space, H_np)

    # Subcase U1.1: Route A complex source FD, gauge invariance, and explicit penalty in SR/MinSR/MF
    r0 = _TableState(space, rng.normal(size=4), rng.normal(size=4))
    r1 = _TableState(space, rng.normal(size=4), rng.normal(size=4))
    psi = _TableState(space, rng.normal(size=4), rng.normal(size=4))
    f0 = StateCollection([r0]).clone_frozen(0)
    f1 = StateCollection([r1]).clone_frozen(0)
    st_a = MultiState(space, model=StateCollection([psi]), sampling=ExactSum())

    for label, obj in (
        ("state_sum", OverlapPenalty(references=[f0, f1], beta=[1.5, 2.2])),
        ("subspace_projector", SubspaceProjectorPenalty(references=[f0, f1], beta=1.9)),
    ):
        ev, fd = _fd_grad(obj, H, st_a)
        assert float((ev.force - fd).abs().max().item()) < 1e-7, f"[U1.1:{label}] FD mismatch"
        ev_t = obj.evaluate(H, st_a, need_tangent=True)
        X = ev_t.tangent.design_matrix()
        assert float((X.T @ ev_t.target - ev_t.force).abs().max().item()) < 1e-11, (
            f"[U1.1:{label}] X^T y != g"
        )
        lam = 1e-2
        d_sr = solve_natural_gradient(
            SR(diag_shift=lam), force=ev_t.force, tangent=ev_t.tangent, target=ev_t.target
        )
        d_min = solve_natural_gradient(
            MinSR(diag_shift=lam), force=ev_t.force, tangent=ev_t.tangent, target=ev_t.target
        )
        d_mf = solve_natural_gradient(
            MatrixFreeSR(diag_shift=lam, tolerance=1e-12, max_steps=200),
            force=ev_t.force,
            tangent=ev_t.tangent,
            target=ev_t.target,
        )
        assert float((d_sr.direction - d_min.direction).norm().item()) < 1e-10, (
            f"[U1.1:{label}] SR!=MinSR"
        )
        assert float((d_sr.direction - d_mf.direction).norm().item()) < 1e-9, (
            f"[U1.1:{label}] SR!=MF"
        )
        ev_zero = OverlapPenalty(references=[], beta=0.0).evaluate(H, st_a, need_tangent=True)
        d_zero = solve_natural_gradient(
            MinSR(diag_shift=lam),
            force=ev_zero.force,
            tangent=ev_zero.tangent,
            target=ev_zero.target,
        )
        assert float((d_min.direction - d_zero.direction).norm().item()) > 1e-3, (
            f"[U1.1:{label}] penalty was dropped by MinSR"
        )

    # Complex phase & amplitude scaling invariance of reference
    c_scale = 2.9 * np.exp(1j * 0.87)
    vec0 = r0.re.detach().numpy() + 1j * r0.im.detach().numpy()
    f0_scaled = StateCollection(
        [_TableState(space, (c_scale * vec0).real, (c_scale * vec0).imag)]
    ).clone_frozen(0)
    ev1 = OverlapPenalty(references=[f0], beta=2.0).evaluate(H, st_a)
    ev2 = OverlapPenalty(references=[f0_scaled], beta=2.0).evaluate(H, st_a)
    assert abs(ev1.loss.item() - ev2.loss.item()) < 1e-13, (
        "[U1.1] reference phase/scale not invariant"
    )
    assert float((ev1.force - ev2.force).abs().max().item()) < 1e-13

    # Subcase U1.2: NES K=1 degeneration equals Route A (beta=0)
    ev_a0 = OverlapPenalty(references=[], beta=0.0).evaluate(H, st_a, need_tangent=True)
    ev_b1 = NES(energy_reduction="sum").evaluate(H, st_a, need_tangent=True)
    assert abs(ev_a0.loss.item() - ev_b1.loss.item()) < 1e-13, "[U1.2] K=1 loss mismatch"
    assert float((ev_a0.force - ev_b1.force).abs().max().item()) < 1e-12, (
        "[U1.2] K=1 force mismatch"
    )
    G_a0 = ev_a0.tangent.design_matrix().T @ ev_a0.tangent.design_matrix()
    G_b1 = ev_b1.tangent.design_matrix().T @ ev_b1.tangent.design_matrix()
    assert float((G_a0 - G_b1).abs().max().item()) < 1e-12, "[U1.2] K=1 metric mismatch"

    # Subcase U1.3: NES K=2,3 sum vs mean scaling, FD, and tuple expectation identity E[Phi^{-1} B] = S^{-1} H
    fam2 = StateCollection(
        [_TableState(space, rng.normal(size=4), rng.normal(size=4)) for _ in range(2)]
    )
    st2 = MultiState(space, model=fam2, sampling=ExactSum())
    ev_sum, fd_sum = _fd_grad(NES(energy_reduction="sum"), H, st2)
    ev_mean = NES(energy_reduction="mean").evaluate(H, st2, need_tangent=True)
    ev_sum_t = NES(energy_reduction="sum").evaluate(H, st2, need_tangent=True)
    assert float((ev_sum.force - fd_sum).abs().max().item()) < 1e-7, "[U1.3] NES FD mismatch"
    assert abs(ev_sum.loss.item() - 2.0 * ev_mean.loss.item()) < 1e-12, "[U1.3] mean reduction loss"
    assert float((ev_sum.force - 2.0 * ev_mean.force).abs().max().item()) < 1e-12, (
        "[U1.3] mean force"
    )
    G_sum = ev_sum_t.tangent.design_matrix().T @ ev_sum_t.tangent.design_matrix()
    G_mean = ev_mean.tangent.design_matrix().T @ ev_mean.tangent.design_matrix()
    assert float((G_sum - 2.0 * G_mean).abs().max().item()) < 1e-12, "[U1.3] mean metric scaling"

    # Tuple expectation identity E_det[Phi^{-1} B] == S^{-1} H
    x_all = space.index.unrank(torch.arange(4))
    with torch.no_grad():
        Psi = fam2.amplitude(x_all)
        HPsi = apply_operator(H, fam2, x_all)
        S_ex = Psi.mH @ Psi
        H_ex = Psi.mH @ HPsi
        all_t = torch.tensor([[i, j] for i in range(4) for j in range(4)], dtype=torch.int64)
        Phi_t, B_t = Psi[all_t], HPsi[all_t]
        w_t = node_safe_det(Phi_t).abs().square()
        nz = w_t > 1e-24
        mean_L = (
            (w_t[nz] / w_t[nz].sum())[:, None, None] * torch.linalg.solve(Phi_t[nz], B_t[nz])
        ).sum(dim=0)
        assert float((mean_L - torch.linalg.solve(S_ex, H_ex)).abs().max().item()) < 1e-12, (
            "[U1.3] tuple expectation identity failed"
        )


# ---------------------------------------------------------------------------
# U2: Cross-state raw H action, semistochastic unbiasedness, and discrete nodes
# ---------------------------------------------------------------------------
def test_cross_state_action_and_nodes():
    rng = np.random.default_rng(202)
    H = _make_hubbard_3orb()
    space = H.space
    x_all = space.index.unrank(torch.arange(space.index.dimension))
    d = len(x_all)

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
            # Independent NumPy np.linalg.det row-replacement reference (not sharing _svd_det_and_cofactors)
            np_ref = np.zeros(2, dtype=np.complex128)
            for bi in range(2):
                for ri in range(k):
                    repl = M_np[bi].copy()
                    repl[ri, :] = B_np[bi, ri, :]
                    np_ref[bi] += np.linalg.det(repl)
            assert float(np.max(np.abs(det_action(M.detach(), B).numpy() - np_ref))) < 1e-10, (
                f"[U2.2] det_action vs independent np.linalg.det mismatch K={k} {kind}"
            )
            assert (
                float(
                    (det_action(M.detach(), B) - row_replacement_det_action(M.detach(), B))
                    .abs()
                    .max()
                    .item()
                )
                < 1e-10
            ), f"[U2.2] det_action mismatch K={k} {kind}"
            u = torch.tensor(
                rng.normal(size=(2, k, k)) + 1j * rng.normal(size=(2, k, k)), dtype=torch.complex128
            )
            v = torch.tensor(
                rng.normal(size=(2,)) + 1j * rng.normal(size=(2,)), dtype=torch.complex128
            )
            _, jv = torch.func.jvp(node_safe_det, (M.detach(),), (u,))
            (vj,) = torch.autograd.grad(node_safe_det(M), M, grad_outputs=v)
            assert (
                abs(
                    float((v.conj() * jv).real.sum().item())
                    - float((vj.conj() * u).real.sum().item())
                )
                < 1e-11
            ), f"[U2.2] complex cofactor adjoint mismatch K={k} {kind}"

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


# ---------------------------------------------------------------------------
# U3: Sampling measures, non-uniform guide, AR support counterexample, MH balance
# ---------------------------------------------------------------------------
def test_sampling_measures():
    H = _make_hubbard_3orb()
    space = H.space
    x_all = space.index.unrank(torch.arange(space.index.dimension))

    # Subcase U3.1: Constrained proposal is full-support and generally non-uniform (sum exp(log_q) == 1)
    guide = space.constrained_proposal
    log_q = guide.log_probability(x_all)
    assert torch.isfinite(log_q).all(), "[U3.1] guide must have full support"
    assert abs(float(log_q.exp().sum().item()) - 1.0) < 1e-12, "[U3.1] guide probs must sum to 1"
    assert float((log_q.max() - log_q.min()).item()) > 1e-3, (
        "[U3.1] expected non-uniform constrained proposal"
    )

    # Subcase U3.2: AR product support counterexample Phi = [[0, 1], [1, 0]] + AR-MH & AR-mixture
    p1 = np.array([0.0, 1.0])
    p2 = np.array([1.0, 0.0])
    assert abs(np.linalg.det(np.array([[0.0, 1.0], [1.0, 0.0]]))) == 1.0
    assert p1[0] * p2[1] == 0.0, "[U3.2] product of per-head Born misses off-diagonal support"
    r_mix = 0.45 * p1 + 0.45 * p2 + 0.1 * np.array([0.5, 0.5])
    assert r_mix[0] * r_mix[1] > 0.0

    torch.manual_seed(31)
    t0 = Transformer(
        space,
        d_model=8,
        n_heads=2,
        n_layers=1,
        dim_feedforward=16,
        complex_phase=True,
        dtype=torch.float64,
    )
    t1 = Transformer(
        space,
        d_model=8,
        n_heads=2,
        n_layers=1,
        dim_feedforward=16,
        complex_phase=True,
        dtype=torch.float64,
    )
    ar_fam = StateCollection([t0, t1])
    gm = GuidedMixture(guide=guide, guide_strength=0.05, mode="ar_mixture")
    gen = torch.Generator().manual_seed(17)
    mb, _ = gm.sample_measure(space, ar_fam, n_samples=256, generator=gen)
    assert gm.diagnostics["mode"] == "ar_mixture" and torch.isfinite(mb.log_measure).all()

    nes_ar = NESMetropolis(guide=guide, guide_strength=0.05, mode="ar_mh", n_chains=16, n_discard=4)
    tb_ar, _ = nes_ar.sample_tuples(space, ar_fam, n_tuples=64, generator=gen)
    assert tb_ar.configurations.shape == (64, 2, 3) and nes_ar.diagnostics["mode"] == "ar_mh"

    # Importance mode exposes explicit ESS and weight tails
    nes_imp = NESMetropolis(guide=guide, guide_strength=0.05, mode="importance")
    tb_imp, _ = nes_imp.sample_tuples(space, ar_fam, n_tuples=128, generator=gen)
    assert nes_imp.diagnostics["mode"] == "importance" and nes_imp.diagnostics["importance_ess"] > 0

    # Subcase U3.2b (P0-5): FrozenState(log_scale_offset!=0) preserves exact AR density sum==1,
    # and NESMetropolis(mode='ar_mh', guide_strength=0.0) is rejected
    fr_t0 = FrozenState(t0, log_scale_offset=2.5)
    gm_off = GuidedMixture(guide=guide, guide_strength=0.05, mode="ar_mixture")
    # Evaluate exact AR mixture density over ALL basis states and check sum_x q(x) == 1
    raw_comps_off = [fr_t0.model, t1]
    from nqs_torch.sampler._multistate import _eval_log_abs_components
    from nqs_torch.wavefunction import log_born_normalizer

    mb_off, _ = gm_off.sample_measure(space, [fr_t0, t1], n_samples=16, generator=gen)
    la_all = _eval_log_abs_components(raw_comps_off, mb_off.configurations, 64)
    lns = [
        0.0 if (ln := log_born_normalizer(rc, space=space)) is None else float(ln.item())
        for rc in raw_comps_off
    ]
    probs_off = torch.tensor([1.0, 1.0, 0.05], dtype=torch.float64)
    probs_off = probs_off / probs_off.sum()
    expected_lm = torch.logsumexp(
        torch.stack(
            [
                probs_off[0].log() + 2.0 * la_all[:, 0] - lns[0],
                probs_off[1].log() + 2.0 * la_all[:, 1] - lns[1],
                probs_off[2].log() + guide.log_probability(mb_off.configurations).to(torch.float64),
            ],
            dim=1,
        ),
        dim=1,
    )
    torch.testing.assert_close(mb_off.log_measure, expected_lm, atol=1e-12, rtol=1e-12)
    with pytest.raises(ValueError, match="guide_strength > 0"):
        NESMetropolis(guide=guide, guide_strength=0.0, mode="ar_mh")

    # Subcase U3.3: Detailed balance / stationary check for GuidedMixture(metropolis) & TupleBatch.coalesce
    m0 = NNBF(space, hidden_sizes=(6,), n_determinants=1, complex_phase=True, dtype=torch.float64)
    est_ex = estimate_subspace(H, states=[m0], sampling=ExactSum())
    est_mc = estimate_subspace(
        H,
        states=[m0],
        sampling=GuidedMixture(
            guide=guide, guide_strength=1e-2, mode="metropolis", n_chains=32, n_discard=16
        ),
        n_samples=2048,
        seed=55,
    )
    assert abs(est_mc.energies[0].item() - est_ex.energies[0].item()) < 0.08, (
        f"[U3.3] GuidedMixture stationary energy mismatch: {est_mc.energies[0].item()} vs {est_ex.energies[0].item()}"
    )

    # TupleBatch coalesce preserves weighted global sums identically
    dup_x = torch.cat([tb_imp.configurations[:4], tb_imp.configurations[:4]], dim=0)
    dup_lm = torch.cat([tb_imp.log_measure[:4], tb_imp.log_measure[:4]], dim=0)
    tb_dup = TupleBatch(dup_x, dup_lm)
    tb_coal = tb_dup.coalesce()
    assert tb_coal.counts is not None and int(tb_coal.counts.sum().item()) == 8
    assert abs(float(tb_coal.normalized_weights().sum().item()) - 1.0) < 1e-14


# ---------------------------------------------------------------------------
# U4: All three ansatz families + ordinary nn.Module + shared-head on same electronic H
# ---------------------------------------------------------------------------
def test_three_ansatz_excited_workflows():
    H = _make_hubbard_3orb()
    ed = H.diagonalize(k=3, representation="dense").eigenvalues.numpy()
    beta_toy = float(ed[-1] - ed[0]) + 0.5

    def make_model(kind, seed):
        torch.manual_seed(seed)
        if kind == "physical":
            return NNBF(
                H.space,
                hidden_sizes=(8,),
                n_determinants=2,
                complex_phase=True,
                dtype=torch.float64,
            )
        if kind == "transformer":
            return Transformer(
                H.space,
                d_model=16,
                n_heads=2,
                n_layers=1,
                dim_feedforward=32,
                complex_phase=True,
                dtype=torch.float64,
            )
        if kind == "plain_module":
            return _PlainCorrelator(n_sites=3, d_loc=4, hidden=12, seed=seed)
        if kind == "tn_hybrid":
            qtn = pytest.importorskip("quimb.tensor")
            rng = np.random.default_rng(seed)
            tn = qtn.TensorNetwork(
                [
                    qtn.Tensor(rng.normal(size=(4, 2)), inds=("s0", "b0")),
                    qtn.Tensor(rng.normal(size=(2, 4, 2)), inds=("b0", "s1", "b1")),
                    qtn.Tensor(rng.normal(size=(2, 4)), inds=("b1", "s2")),
                ]
            )
            base = TensorNetworkWavefunction(
                H.space,
                tn,
                site_inds=("s0", "s1", "s2"),
                trainable=True,
                memory_budget_bytes=128 << 20,
            )
            return ProductWavefunction(
                base, _PlainCorrelator(n_sites=3, d_loc=4, hidden=8, seed=seed + 10)
            )
        raise ValueError(kind)

    for kind in ("physical", "transformer", "plain_module", "tn_hybrid"):
        # Route A FullSum (2 roots) + frozen independent evaluation
        refs = []
        for root in range(2):
            fam = StateCollection([make_model(kind, 10 + root)])
            st = MultiState(H.space, model=fam, sampling=ExactSum())
            ExcitedVMC(
                H,
                state=st,
                objective=OverlapPenalty(references=refs, beta=beta_toy),
                optimizer=torch.optim.Adam(fam.parameters(), lr=0.03),
            ).run(n_steps=120)
            refs.append(st.freeze(0))
        est_a = estimate_subspace(H, states=refs, sampling=ExactSum())
        assert float(np.max(np.abs(est_a.energies.numpy() - ed[:2]))) < 0.08, (
            f"[U4:{kind}:A] {est_a.energies}"
        )

        # Route B FullSum (2 roots jointly) + frozen evaluation
        fam_b = StateCollection([make_model(kind, 200 + r) for r in range(2)])
        st_b = MultiState(H.space, model=fam_b, sampling=ExactSum())
        ExcitedVMC(
            H, state=st_b, objective=NES(), optimizer=torch.optim.Adam(fam_b.parameters(), lr=0.02)
        ).run(n_steps=200)
        est_b = estimate_subspace(H, states=fam_b, sampling=ExactSum())
        assert float(np.max(np.abs(est_b.energies.numpy() - ed[:2]))) < 0.08, (
            f"[U4:{kind}:B] {est_b.energies}"
        )

        # Route B MC smoke step on the exact same driver
        st_mc = MultiState(
            H.space,
            model=fam_b,
            sampling=NESMetropolis(
                guide=H.space.constrained_proposal,
                guide_strength=1e-2,
                mode="guided",
                n_chains=8,
                n_discard=4,
            ),
            n_samples=32,
            seed=9,
        )
        step_mc = ExcitedVMC(
            H, state=st_mc, objective=NES(), optimizer=torch.optim.Adam(fam_b.parameters(), lr=1e-3)
        ).step()
        assert np.isfinite(step_mc.loss), f"[U4:{kind}:MC] nonfinite loss"

    # Shared-head multi-state model (parameters registered once!)
    shared = SharedBackboneStates(_SharedMultiHead(H.space, n_states=2, seed=42), n_states=2)
    assert multistate_capabilities(shared).has_shared_parameters
    st_sh = MultiState(H.space, model=shared, sampling=ExactSum())
    ExcitedVMC(
        H, state=st_sh, objective=NES(), optimizer=torch.optim.Adam(shared.parameters(), lr=0.03)
    ).run(n_steps=120)
    est_sh = estimate_subspace(H, states=shared, sampling=ExactSum())
    assert float(np.max(np.abs(est_sh.energies.numpy() - ed[:2]))) < 0.08, (
        f"[U4:shared_head] {est_sh.energies}"
    )


# ---------------------------------------------------------------------------
# U5: SpinAdaptedNNBF n_orbital_sets=D, S^2 diagnostics, Fourier vs CP, spin purity
# ---------------------------------------------------------------------------
def test_spin_and_orbital_sets():
    H = _make_hubbard_3orb()
    space = H.space
    x_all = space.index.unrank(torch.arange(space.index.dimension))
    s2_ref = _independent_spin_square(x_all, 3)

    # Subcase U5.1: D=1 compatibility & D=2,3 exact sum + complex phase + FD + exact S^2 residual
    torch.manual_seed(51)
    sa_d1 = SpinAdaptedNNBF(
        space, two_s=0, hidden_sizes=(8,), n_orbital_sets=1, dtype=torch.float64
    )
    assert sa_d1.n_orbital_sets == 1 and "n_orbital_sets" not in sa_d1._identity

    # Custom complex backbone returning [B, D, sites, columns] verifying exact sum over D single-set models
    class _ComplexMultiSetBackbone(nn.Module):
        def __init__(self, sites, cols, d_sets):
            super().__init__()
            self.re = nn.Parameter(torch.randn(d_sets, sites, cols, dtype=torch.float64))
            self.im = nn.Parameter(torch.randn(d_sets, sites, cols, dtype=torch.float64))

        def forward(self, occ):
            base = torch.complex(self.re, self.im)
            return base[None] * (1.0 + 0.15 * occ[:, None, :, None])

    bb = _ComplexMultiSetBackbone(3, 2, 3)
    sa_d3 = SpinAdaptedNNBF(space, two_s=0, n_orbital_sets=3, backbone=bb, dtype=torch.float64)
    assert sa_d3.n_orbital_sets == 3 and sa_d3._identity["n_orbital_sets"] == 3

    # Verify sum of 3 individual D=1 models equals sa_d3 to machine precision
    amps_d3 = sa_d3.amplitude(x_all, log_scale=0.0)
    sum_single = torch.zeros_like(amps_d3)
    for d_idx in range(3):

        class _SliceBB(nn.Module):
            def __init__(self, re_d, im_d):
                super().__init__()
                self.re = nn.Parameter(re_d.detach().clone())
                self.im = nn.Parameter(im_d.detach().clone())

            def forward(self, occ):
                return torch.complex(self.re, self.im)[None] * (1.0 + 0.15 * occ[:, :, None])

        sa_1 = SpinAdaptedNNBF(
            space, two_s=0, n_orbital_sets=1, backbone=_SliceBB(bb.re[d_idx], bb.im[d_idx])
        )
        sum_single = sum_single + sa_1.amplitude(x_all, log_scale=0.0)
    assert float((amps_d3 - sum_single).abs().max().item()) < 1e-13, "[U5.1] D-set sum mismatch"

    # Spin purity S=0 exact residual r_S = ||(S^2 - 0) psi|| / ||psi|| < 1e-13
    psi_np = amps_d3.detach().numpy()
    r_s = np.linalg.norm(s2_ref @ psi_np) / np.linalg.norm(psi_np)
    assert r_s < 1e-13, f"[U5.1] SpinAdaptedNNBF D=3 spin residual={r_s}"

    # Verify JVP and VJP against finite difference on D=3 SpinAdaptedNNBF
    u_re = torch.randn_like(bb.re)
    u_im = torch.randn_like(bb.im)
    v_cot = torch.complex(
        torch.randn(len(x_all), dtype=torch.float64), torch.randn(len(x_all), dtype=torch.float64)
    )
    val = sa_d3.amplitude(x_all, log_scale=0.0)
    g_re, g_im = torch.autograd.grad(val, (bb.re, bb.im), grad_outputs=v_cot)
    eps = 1e-6
    with torch.no_grad():
        bb.re.add_(eps * u_re)
        bb.im.add_(eps * u_im)
        vp = sa_d3.amplitude(x_all, log_scale=0.0)
        bb.re.sub_(2 * eps * u_re)
        bb.im.sub_(2 * eps * u_im)
        vm = sa_d3.amplitude(x_all, log_scale=0.0)
        bb.re.add_(eps * u_re)
        bb.im.add_(eps * u_im)
    fd_dir = (vp - vm) / (2 * eps)
    lhs = float((v_cot.conj() * fd_dir).real.sum().item())
    rhs = float(((g_re * u_re).sum() + (g_im * u_im).sum()).item())
    assert abs(lhs - rhs) < 1e-6, f"[U5.1] D=3 VJP/FD mismatch: {lhs} vs {rhs}"

    # Subcase U5.2: Built-in D=2 SpinAdaptedNNBF in NES (K=2 states, D_orb=2 independent of K!)
    sa_fam = StateCollection(
        [
            SpinAdaptedNNBF(
                space, two_s=0, hidden_sizes=(12,), n_orbital_sets=2, dtype=torch.float64
            )
            for _ in range(2)
        ]
    )
    st_sa = MultiState(space, model=sa_fam, sampling=ExactSum())
    ExcitedVMC(
        H, state=st_sa, objective=NES(), optimizer=torch.optim.Adam(sa_fam.parameters(), lr=0.03)
    ).run(n_steps=40)
    est_sa = estimate_subspace(H, states=sa_fam, sampling=ExactSum(), measure_spin=True)
    assert float(est_sa.spin_squared.abs().max().item()) < 1e-12, (
        f"[U5.2] SA singlet S^2={est_sa.spin_squared}"
    )
    assert float(est_sa.spin_variances.abs().max().item()) < 1e-12

    # Subcase U5.3: Fixed Ms != pure S on Transformer & spin-dependent correlator; total-occ correlator preserves S
    torch.manual_seed(53)
    tr = Transformer(
        space,
        d_model=8,
        n_heads=2,
        n_layers=1,
        dim_feedforward=16,
        complex_phase=True,
        dtype=torch.float64,
    )
    est_tr = estimate_subspace(H, states=[tr], sampling=ExactSum(), measure_spin=True)
    assert est_tr.spin_squared[0].item() > 1e-3, (
        "[U5.3] random Transformer in Ms=0 is not spin-pure"
    )

    class _TotalOccCorrelator(nn.Module):
        def forward(self, x):
            n_tot = ((x & 1) + (x >> 1)).to(torch.float64)
            return 0.2 * (n_tot * torch.tensor([1.0, -0.5, 0.3], dtype=torch.float64)).sum(dim=1)

    sa_corr = ProductWavefunction(sa_d1, _TotalOccCorrelator())
    est_corr = estimate_subspace(H, states=[sa_corr], sampling=ExactSum(), measure_spin=True)
    assert abs(est_corr.spin_squared[0].item()) < 1e-12, (
        "[U5.3] total-occ correlator must preserve S^2"
    )

    # Subcase U5.4: Projected-CP reports spin_loss separately from measured S^2 residual
    sa_cp = SpinAdaptedNNBF(
        space,
        two_s=0,
        hidden_sizes=(8,),
        n_orbital_sets=2,
        decomposition="projected_cp",
        spin_rank=2,
        spin_tol=1e-4,
    )
    est_cp = estimate_subspace(H, states=[sa_cp], sampling=ExactSum(), measure_spin=True)
    assert sa_cp.spin_loss >= 0.0 and torch.isfinite(est_cp.spin_squared).all()


# ---------------------------------------------------------------------------
# U6: Distributed multi-state (fixed global samples, uneven/empty rank, solver, failure)
# ---------------------------------------------------------------------------
def _dist_worker(rank, world_size, store_path, out_queue):
    from datetime import timedelta

    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    store = dist.FileStore(store_path, world_size)
    dist.init_process_group(
        "gloo", store=store, rank=rank, world_size=world_size, timeout=timedelta(seconds=20)
    )
    try:
        parallel = SampleParallel(dist.group.WORLD)
        H = _make_hubbard_3orb()
        space = H.space
        torch.manual_seed(601)
        m0 = NNBF(
            space, hidden_sizes=(6,), n_determinants=1, complex_phase=True, dtype=torch.float64
        )
        torch.manual_seed(602)
        m1 = NNBF(
            space, hidden_sizes=(6,), n_determinants=1, complex_phase=True, dtype=torch.float64
        )
        fam = StateCollection([m0, m1])

        # Fixed global tuples with UNEVEN / EMPTY rank (rank 2 gets 0 tuples!)
        x_all = space.index.unrank(torch.arange(space.index.dimension))
        global_tuples = torch.stack(
            [torch.stack([x_all[i], x_all[(i + 1) % len(x_all)]], dim=0) for i in range(6)],
            dim=0,
        )
        global_lm = torch.linspace(-1.0, 0.5, 6, dtype=torch.float64)
        slices = [(0, 4), (4, 6), (6, 6)]  # rank 2 is EMPTY!
        lo, hi = slices[rank]
        local_tb = TupleBatch(global_tuples[lo:hi], global_lm[lo:hi])

        st_dist = MultiState(
            space,
            model=fam,
            sampling=NESMetropolis(guide_strength=1e-2, mode="guided", n_chains=4, n_discard=0),
            n_samples=6,
            parallel=parallel,
        )
        st_dist.set_fixed_batch(local_tb)
        ev_d = NES().evaluate(H, st_dist, need_tangent=True)
        sol_d = solve_natural_gradient(
            MinSR(
                diag_shift=1e-2, gram_storage="sharded", solver="cg", tolerance=1e-11, max_steps=200
            ),
            force=ev_d.force,
            tangent=ev_d.tangent,
            target=ev_d.target,
            parallel=parallel,
        )

        # Distributed FullSum subspace estimation across ranks (including uneven partition)
        est_d = estimate_subspace(H, states=fam, sampling=ExactSum(), parallel=parallel)

        # P0-3a/b regression: live sampler + ExcitedVMC.step with EMPTY rank (3 ranks, n_samples=2 -> rank 2 gets 0)
        torch.manual_seed(603)
        fam_empty = StateCollection(
            [
                NNBF(
                    space,
                    hidden_sizes=(6,),
                    n_determinants=1,
                    complex_phase=True,
                    dtype=torch.float64,
                )
                for _ in range(2)
            ]
        )
        st_live_empty = MultiState(
            space,
            model=fam_empty,
            sampling=NESMetropolis(guide_strength=1e-2, mode="guided", n_chains=2, n_discard=1),
            n_samples=2,
            seed=615,
            parallel=parallel,
        )
        step_empty = ExcitedVMC(
            H,
            state=st_live_empty,
            objective=NES(),
            optimizer=torch.optim.SGD(fam_empty.parameters(), lr=1e-4),
        ).step(diagnostics=True)

        # P0-3d regression: real-valued distributed estimate_subspace with custom real observable + empty rank
        m_real = NNBF(
            space, hidden_sizes=(4,), n_determinants=1, complex_phase=False, dtype=torch.float64
        )
        obs_real = OneBodyOperator(space, np.diag([1.0, -0.5, 0.25]))
        est_real_empty = estimate_subspace(
            H,
            states=[m_real],
            sampling=GuidedMixture(guide_strength=1e-2, mode="metropolis", n_chains=2, n_discard=1),
            n_samples=2,
            seed=616,
            observables={"diag": obs_real},
            parallel=parallel,
        )

        # P0-3c regression: single-rank singular Phi in pure Born raises coordinated NumericalValueError across ALL ranks
        sing_tup = torch.stack([x_all[0], x_all[0]], dim=0)[
            None, :, :
        ]  # identical rows -> det == 0
        reg_tup = torch.stack([x_all[0], x_all[1]], dim=0)[None, :, :]
        tb_sing = TupleBatch(
            sing_tup if rank == 0 else reg_tup, torch.zeros(1, dtype=torch.float64)
        )
        st_born_err = MultiState(
            space,
            model=fam,
            sampling=NESMetropolis(mode="born", n_chains=2, n_discard=0),
            n_samples=3,
            parallel=parallel,
        )
        st_born_err.set_fixed_batch(tb_sing)
        born_caught = False
        try:
            ExcitedVMC(
                H,
                state=st_born_err,
                objective=NES(),
                optimizer=torch.optim.SGD(fam.parameters(), lr=1e-4),
            ).step(diagnostics=False)
        except NumericalFailure:
            born_caught = True

        if rank == 0:
            # Single-rank reference on the exact same global batch
            st_ref = MultiState(
                space,
                model=fam,
                sampling=NESMetropolis(guide_strength=1e-2, mode="guided", n_chains=4, n_discard=0),
                n_samples=6,
            )
            st_ref.set_fixed_batch(TupleBatch(global_tuples, global_lm))
            ev_r = NES().evaluate(H, st_ref, need_tangent=True)
            sol_r = solve_natural_gradient(
                MinSR(diag_shift=1e-2, solver="cholesky"),
                force=ev_r.force,
                tangent=ev_r.tangent,
                target=ev_r.target,
            )
            est_r = estimate_subspace(H, states=fam, sampling=ExactSum())
            out_queue.put(
                {
                    "loss_diff": abs(ev_d.loss.item() - ev_r.loss.item()),
                    "force_diff": float((ev_d.force - ev_r.force).abs().max().item()),
                    "dir_diff": float((sol_d.direction - sol_r.direction).abs().max().item()),
                    "ritz_diff": float((est_d.energies - est_r.energies).abs().max().item()),
                    "empty_step_finite": bool(np.isfinite(step_empty.loss)),
                    "real_obs_finite": bool(
                        torch.isfinite(est_real_empty.observables["diag"]).all()
                    ),
                    "born_caught": born_caught,
                }
            )
    finally:
        dist.destroy_process_group()


def test_distributed_multistate(tmp_path: Path):
    store_path = str(tmp_path / "gloo_store")
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(_dist_worker, args=(3, store_path, q), nprocs=3, join=True)
    res = q.get(timeout=10)
    assert res["loss_diff"] < 1e-12, f"[U6] distributed loss diff={res['loss_diff']}"
    assert res["force_diff"] < 1e-11, f"[U6] distributed force diff={res['force_diff']}"
    assert res["dir_diff"] < 1e-8, f"[U6] distributed sharded MinSR diff={res['dir_diff']}"
    assert res["ritz_diff"] < 1e-12, f"[U6] distributed Ritz diff={res['ritz_diff']}"
    assert res["empty_step_finite"], "[U6] empty-rank live ExcitedVMC.step failed"
    assert res["real_obs_finite"], "[U6] real observable with empty rank failed"
    assert res["born_caught"], "[U6] single-rank singular Born failure not coordinated"


# ---------------------------------------------------------------------------
# U7: Frozen shared-trunk immutability, rollback retry, and checkpoint resume
# ---------------------------------------------------------------------------
def test_frozen_states_and_restart(tmp_path: Path):
    H = _make_hubbard_3orb()
    space = H.space
    x_probe = space.index.unrank(torch.arange(space.index.dimension))

    # Subcase U7.1: Shared-trunk freezing produces disjoint storage & invariant probe values
    shared_net = _SharedMultiHead(space, n_states=2, seed=71)
    sh_family = SharedBackboneStates(shared_net, n_states=2)
    st_sh = MultiState(space, model=sh_family, sampling=ExactSum())
    frozen_0 = st_sh.freeze(0)
    assert not frozen_0.shares_storage_with(sh_family), (
        "[U7.1] frozen snapshot must not share storage"
    )
    vals_before = frozen_0(x_probe).clone()
    # Mutate live shared trunk via training
    ExcitedVMC(
        H, state=st_sh, objective=NES(), optimizer=torch.optim.Adam(sh_family.parameters(), lr=0.05)
    ).run(n_steps=10)
    vals_after = frozen_0(x_probe)
    assert torch.equal(vals_before, vals_after), (
        "[U7.1] training live trunk changed frozen lower state!"
    )
    # Tampering with a frozen parameter triggers immutability error
    with torch.no_grad():
        next(frozen_0.parameters()).add_(1.0)
    with pytest.raises(RuntimeError, match="mutated"):
        frozen_0(x_probe)

    # P0-4 regression: plain mutable nn.Module reference (not FrozenState) must be rejected
    with pytest.raises(ValueError, match="frozen|shares mutable storage"):
        OverlapPenalty(references=[sh_family.state_view(0)], beta=1.0).evaluate(
            H,
            MultiState(
                space, model=StateCollection([sh_family.state_view(1)]), sampling=ExactSum()
            ),
        )

    # Subcase U7.2: Transactional rollback restores parameters, RNG, and beta schedule on NumericalFailure
    # and advances RNG distinctly across >=2 retries (P1-2)
    torch.manual_seed(72)
    m_rb = NNBF(space, hidden_sizes=(6,), n_determinants=1, complex_phase=True, dtype=torch.float64)
    fam_rb = StateCollection([m_rb])
    st_rb = MultiState(space, model=fam_rb, sampling=ExactSum(), seed=13)
    sched = AdaptiveBetaSchedule(initial_beta=1.0, window=1, overlap_threshold=0.01)
    base_obj = OverlapPenalty(references=[], beta=1.0, beta_schedule=sched)

    class _FailTwice:
        def __init__(self, inner):
            self.inner = inner
            self.beta_schedule = inner.beta_schedule
            self.references = inner.references
            self.calls = 0
            self.seen_rng_draws: list[float] = []

        def evaluate(self, H_, st_, *, need_tangent=False):
            self.calls += 1
            self.seen_rng_draws.append(float(torch.rand(1, generator=st_.sampler_rng).item()))
            if self.calls <= 2:
                # Corrupt parameters & schedule before raising NumericalValueError
                with torch.no_grad():
                    next(st_.model.parameters()).add_(99.0)
                self.beta_schedule.observe(0.9)
                raise NumericalValueError("simulated transient failure")
            return self.inner.evaluate(H_, st_, need_tangent=need_tangent)

    p0_orig = next(fam_rb.parameters()).detach().clone()
    fail_obj = _FailTwice(base_obj)
    drv_rb = ExcitedVMC(
        H,
        state=st_rb,
        objective=fail_obj,
        optimizer=torch.optim.SGD(fam_rb.parameters(), lr=0.01),
        max_retries=2,
    )
    step_rb = drv_rb.step()
    assert np.isfinite(step_rb.loss) and abs(sched.current_beta - 1.0) < 1e-12
    assert len(set(fail_obj.seen_rng_draws)) == 3, (
        "[U7.2] retries must use strictly distinct RNG states"
    )
    assert float((next(fam_rb.parameters()).detach() - p0_orig).abs().max().item()) < 1.0, (
        "[U7.2] rollback failed"
    )

    # Subcase U7.3: Checkpoint save/load exact continuation for Route B (NES + TupleSamplerState)
    def build_nes_run(seed=73):
        torch.manual_seed(seed)
        fam = StateCollection(
            [
                NNBF(
                    space,
                    hidden_sizes=(6,),
                    n_determinants=1,
                    complex_phase=True,
                    dtype=torch.float64,
                )
                for _ in range(2)
            ]
        )
        st = MultiState(
            space,
            model=fam,
            sampling=NESMetropolis(
                guide=space.constrained_proposal,
                guide_strength=1e-2,
                mode="guided",
                n_chains=8,
                n_discard=4,
            ),
            n_samples=32,
            seed=99,
        )
        opt = torch.optim.Adam(fam.parameters(), lr=0.01)
        return ExcitedVMC(H, state=st, objective=NES(), optimizer=opt)

    drv_full = build_nes_run()
    torch.manual_seed(555)
    drv_full.run(n_steps=6)

    drv_split = build_nes_run()
    torch.manual_seed(555)
    drv_split.run(n_steps=3)
    chk_path = tmp_path / "excited_nes.chk"
    save_checkpoint(drv_split, chk_path, fingerprint="hubbard3-nes-v1")
    assert isinstance(load_model_state(chk_path), dict)

    drv_resumed = build_nes_run(seed=999)  # intentionally different initial weights!
    with pytest.raises(ValueError, match="fingerprint"):
        load_checkpoint(drv_resumed, chk_path, fingerprint="wrong-fp")
    load_checkpoint(drv_resumed, chk_path, fingerprint="hubbard3-nes-v1")
    drv_resumed.run(n_steps=3)

    for p_full, p_res in zip(
        drv_full.state.model.parameters(), drv_resumed.state.model.parameters(), strict=True
    ):
        torch.testing.assert_close(p_res, p_full, atol=1e-12, rtol=1e-12)

    # P1-4 regression: Route A checkpoint round-trip + mismatch rejection on beta / guide_strength
    ref_a = FrozenState(
        NNBF(space, hidden_sizes=(6,), n_determinants=1, complex_phase=True, dtype=torch.float64)
    )

    def build_route_a(beta=2.0, gs=1e-2, seed=74):
        torch.manual_seed(seed)
        m = NNBF(
            space, hidden_sizes=(6,), n_determinants=1, complex_phase=True, dtype=torch.float64
        )
        st = MultiState(
            space,
            model=m,
            sampling=GuidedMixture(
                guide=space.constrained_proposal,
                guide_strength=gs,
                mode="metropolis",
                n_chains=8,
                n_discard=4,
            ),
            n_samples=32,
            seed=101,
        )
        return ExcitedVMC(
            H,
            state=st,
            objective=OverlapPenalty(references=[ref_a], beta=beta),
            optimizer=torch.optim.Adam(m.parameters(), lr=0.01),
        )

    drv_a1 = build_route_a()
    drv_a1.run(n_steps=2)
    chk_a = tmp_path / "excited_route_a.chk"
    save_checkpoint(drv_a1, chk_a, fingerprint="hubbard3-route-a")
    with pytest.raises(ValueError):
        load_checkpoint(build_route_a(beta=5.0), chk_a, fingerprint="hubbard3-route-a")
    with pytest.raises(ValueError):
        load_checkpoint(build_route_a(gs=5e-2), chk_a, fingerprint="hubbard3-route-a")
    drv_a_ok = build_route_a(seed=888)
    load_checkpoint(drv_a_ok, chk_a, fingerprint="hubbard3-route-a")


# ---------------------------------------------------------------------------
# U8: Ritz whitening, rank deficiency, non-Hermitian NES matrix, transitions, degeneracy
# ---------------------------------------------------------------------------
def test_ritz_transitions_and_degeneracy():
    H = _make_hubbard_3orb()
    space = H.space
    rng = np.random.default_rng(808)

    # Subcase U8.1: Rank deficiency detection and negative Gram eigenvalue rejection
    S_def = torch.tensor([[1.0, 1.0], [1.0, 1.0]], dtype=torch.float64)
    H_def = torch.tensor([[2.0, 2.0], [2.0, 2.0]], dtype=torch.float64)
    with pytest.raises(ValueError, match="rank-deficient"):
        solve_generalized_ritz(S_def, H_def, require_full_rank=True)
    res_def = solve_generalized_ritz(S_def, H_def, require_full_rank=False)
    assert res_def.rank_deficient and res_def.effective_rank == 1

    S_neg = torch.tensor([[1.0, 0.0], [0.0, -0.5]], dtype=torch.float64)
    with pytest.raises(ValueError, match="negative eigenvalue"):
        solve_generalized_ritz(S_neg, torch.eye(2, dtype=torch.float64))

    # Subcase U8.2: Non-Hermitian NES direct matrix preserves complex eigenvalues (no silent .real)
    S_nh = torch.eye(2, dtype=torch.complex128)
    H_nh = torch.tensor([[1.0, 1.0], [-1.0, 1.0]], dtype=torch.complex128)
    res_nh = solve_generalized_ritz(S_nh, H_nh, compute_nes_direct=True)
    assert res_nh.anti_hermitian_H_norm > 1.0
    assert res_nh.nes_direct_eigenvalues is not None
    assert float(res_nh.nes_direct_eigenvalues.imag.abs().max().item()) > 0.5, (
        "[U8.2] complex NES direct eigenvalues were silently truncated"
    )

    # Subcase U8.3: Complex transition observable invariance under common scale Z_u & non-unitary basis transform
    d = space.index.dimension
    psi_cols = rng.normal(size=(d, 3)) + 1j * rng.normal(size=(d, 3))
    fam1 = StateCollection(
        [_TableState(space, psi_cols[:, a].real, psi_cols[:, a].imag) for a in range(3)]
    )
    M_nonu = np.array([[1.2, 0.3j, -0.4], [-0.2, 0.9, 0.5], [0.1j, -0.3, 1.4]])
    psi_tr = psi_cols @ M_nonu
    fam2 = StateCollection(
        [_TableState(space, psi_tr[:, a].real, psi_tr[:, a].imag) for a in range(3)]
    )

    h1_obs = np.array([[0.2, 0.4 + 0.3j, 0.0], [0.4 - 0.3j, -0.1, 0.5], [0.0, 0.5, 0.3]])
    ob = OneBodyOperator(space, h1_obs)
    est1 = estimate_subspace(H, states=fam1, sampling=ExactSum(), observables={"dipole": ob})
    est2 = estimate_subspace(H, states=fam2, sampling=ExactSum(), observables={"dipole": ob})
    assert float((est1.energies - est2.energies).abs().max().item()) < 1e-11
    # Transition magnitudes |O^{Ritz}_{ab}| are gauge-invariant under arbitrary root phases!
    assert (
        float(
            (est1.observables["dipole"].abs() - est2.observables["dipole"].abs()).abs().max().item()
        )
        < 1e-11
    )
    assert est1.orthonormality_error < 1e-12

    # Subcase U8.4: Degenerate subspace principal angles
    U_true = torch.eye(4, dtype=torch.complex128)[:, :2]
    rot = torch.tensor([[0.6, 0.8j], [-0.8, 0.6j]], dtype=torch.complex128)
    U_rot = U_true @ rot
    angles, dist_p = subspace_principal_angles(U_true, U_rot)
    assert float(angles.max().item()) < 1e-12 and dist_p < 1e-12


# ---------------------------------------------------------------------------
# U9: MemoryPolicy pre-planning, early OOM guard, fallback capabilities, cache invalidation
# ---------------------------------------------------------------------------
def test_memory_and_execution_paths():
    H = _make_hubbard_3orb()
    space = H.space

    # Subcase U9.1: Oversized ExactSum fails BEFORE allocation (e.g. O2 16e/18o scale)
    drv_big = HamiltonianDriver()
    drv_big.set_symmetry_groups("U1Fermi", "U1")
    drv_big.initialize_system(18, target=drv_big.Q(16, 2))
    big_space = Space(
        [(drv_big.Q(0, 0), drv_big.Q(1, 1), drv_big.Q(1, -1), drv_big.Q(2, 0))] * 18,
        target=drv_big.Q(16, 2),
    )
    with pytest.raises(MemoryError, match="exceeds the enumeration budget"):
        ExactSum(max_states=100_000, memory_budget_bytes=1 << 24).configurations(
            big_space, device=torch.device("cpu")
        )

    # Subcase U9.2: Tiny MemoryPolicy budget fails early in plan_memory; moderate budget succeeds & deduplicates storage
    shared_m = NNBF(
        space, hidden_sizes=(8,), n_determinants=2, complex_phase=True, dtype=torch.float64
    )
    fam_dup = StateCollection([shared_m, shared_m])
    st_tiny = MultiState(
        space,
        model=fam_dup,
        sampling=NESMetropolis(guide_strength=1e-2, mode="guided", n_chains=4, n_discard=0),
        n_samples=16,
        memory=MemoryPolicy(budget_bytes=64),
    )
    with pytest.raises(MemoryError, match="budget"):
        st_tiny.plan_memory(H)

    st_ok = MultiState(
        space,
        model=fam_dup,
        sampling=NESMetropolis(guide_strength=1e-2, mode="guided", n_chains=4, n_discard=0),
        n_samples=16,
        memory=MemoryPolicy(budget_bytes=64 << 20),
    )
    plan_dup = st_ok.plan_memory(H)
    st_single = MultiState(
        space,
        model=StateCollection([shared_m]),
        sampling=ExactSum(),
        memory=MemoryPolicy(budget_bytes=64 << 20),
    )
    plan_single = st_single.plan_memory(H)
    assert plan_dup["resident_bytes"] == plan_single["resident_bytes"], (
        "[U9.2] resident backing storage must be deduplicated for shared parameters"
    )

    # Subcase U9.3: ProductWavefunction(Transformer, Correlator) does NOT inherit AR normalization
    tr = Transformer(
        space,
        d_model=8,
        n_heads=2,
        n_layers=1,
        dim_feedforward=16,
        complex_phase=True,
        dtype=torch.float64,
    )
    prod = ProductWavefunction(tr, _PlainCorrelator(seed=91))
    assert multistate_capabilities(tr).all_ar_normalized is True
    assert multistate_capabilities(prod).all_ar_normalized is False, (
        "[U9.3] ProductWavefunction with correlator must NOT claim AR normalization"
    )
    with pytest.raises(TypeError, match="AR"):
        GuidedMixture(mode="ar_mixture").sample_measure(
            space, prod, n_samples=8, generator=torch.Generator().manual_seed(1)
        )

    # Subcase U9.4: Cache/version signature invalidates stale AmplitudeTangentOperator on external mutation (P1-1),
    # and tight MinSR design budget fails BEFORE allocating X (P1-3)
    fam_v = StateCollection([NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64)])
    sig0 = fam_v.version_signature()
    st_v = MultiState(space, model=fam_v, sampling=ExactSum())
    ev_v = OverlapPenalty().evaluate(H, st_v, need_tangent=True)
    assert ev_v.tangent is not None
    # P1-3: tiny explicit MinSR budget fails before materializing design matrix
    with pytest.raises(MemoryError, match="design matrix"):
        solve_natural_gradient(
            MinSR(diag_shift=1e-2, memory_budget_bytes=16),
            force=ev_v.force,
            tangent=ev_v.tangent,
            target=ev_v.target,
        )
    # Build cache, then mutate parameter externally -> both design_matrix() and matvec() must raise RuntimeError
    _ = ev_v.tangent.design_matrix()
    with torch.no_grad():
        next(fam_v.parameters()).add_(1e-3)
    sig1 = fam_v.version_signature()
    assert sig0 != sig1, "[U9.4] version_signature must detect external parameter edits"
    with pytest.raises(RuntimeError, match="stale"):
        ev_v.tangent.design_matrix()
    with pytest.raises(RuntimeError, match="stale"):
        ev_v.tangent.matvec(torch.ones_like(ev_v.force))

    # P1-5: AmplitudeTangentOperator adjoint(jvp(v)) == matvec(v) when metric_scale != 1.0 (NES energy_reduction='mean')
    fam_m = StateCollection(
        [
            NNBF(
                space, hidden_sizes=(6,), n_determinants=1, complex_phase=True, dtype=torch.float64
            )
            for _ in range(2)
        ]
    )
    ev_mean = NES(energy_reduction="mean").evaluate(
        H, MultiState(space, model=fam_m, sampling=ExactSum()), need_tangent=True
    )
    v_probe = torch.ones_like(ev_mean.force)
    torch.testing.assert_close(
        ev_mean.tangent.adjoint(ev_mean.tangent.jvp(v_probe)),
        ev_mean.tangent.matvec(v_probe),
        atol=1e-12,
        rtol=1e-12,
    )
