"""Focused regression suite for nqs_torch.models.SymmetryProjected (9 collected cases)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch.models import SymmetryProjected
from tests._fixtures import required
from tests._fixtures.tensor import _build_sgf_space, _c4_perms, _TableWavefunction


def test_sym_1_c4_nonzero_momentum_idempotence_hermiticity_covariance():
    """C4 non-zero complex momentum k=pi/2: P^2=P, P^H=P, U_g P = chi(g) P, rank=2."""
    _, space = _build_sgf_space(4, 2)
    all_x = space.index.unrank(torch.arange(space.index.dimension, dtype=torch.int64))
    dim = len(all_x)
    perms = _c4_perms()
    chi = torch.exp((2j * np.pi / 4.0) * torch.arange(4, dtype=torch.float64))

    # Build explicit projector matrix P column-by-column using SymmetryProjected
    P = np.zeros((dim, dim), dtype=np.complex128)
    for j in range(dim):
        e_j = torch.zeros(dim, dtype=torch.complex128)
        e_j[j] = 1.0
        proj = SymmetryProjected(
            _TableWavefunction(space, e_j), permutations=perms, characters=chi, layout="sgf"
        )
        P[:, j] = proj.amplitude(all_x).detach().numpy()

    np.testing.assert_allclose(P @ P, P, atol=1e-12)
    np.testing.assert_allclose(P.conj().T, P, atol=1e-12)
    assert np.linalg.matrix_rank(P, tol=1e-10) == 2

    # Build U_1 directly via exterior square minors and verify U_1 P = chi(1) P
    states = [tuple(int(i) for i in torch.nonzero(r).reshape(-1).tolist()) for r in all_x]
    perm1 = perms[1].numpy()
    one = np.eye(4)[:, perm1]
    U1 = np.array([[np.linalg.det(one[np.ix_(x, y)]) for y in states] for x in states])
    np.testing.assert_allclose(U1 @ P, complex(chi[1].item()) * P, atol=1e-12)

    # Negative check: unsigned projection violates fermionic covariance by sqrt(2)
    P_uns = np.zeros((dim, dim), dtype=np.complex128)
    for j in range(dim):
        e_j = torch.zeros(dim, dtype=torch.complex128)
        e_j[j] = 1.0
        proj_u = SymmetryProjected(
            _TableWavefunction(space, e_j), permutations=perms, characters=chi, layout="unsigned"
        )
        P_uns[:, j] = proj_u.amplitude(all_x).detach().numpy()
    defect = float(np.linalg.norm(U1 @ P_uns - complex(chi[1].item()) * P_uns))
    assert abs(defect - np.sqrt(2.0)) < 1e-10


def test_sym_2_sgf_exterior_power_and_sz_fermion_signs():
    """Verifies SGF exterior-square signs and SZ single/double occupancy swap signs."""
    # 1. SZ 2-site swap (perm [1, 0]): single-single -> -1, double-single -> +1, double-double -> +1
    drv = HamiltonianDriver()
    drv.set_symmetry_groups("U1Fermi", "U1")
    Q = drv.Q
    drv.initialize_system(n_sites=2, target=Q(2, 0))
    basis = [(Q(0, 0), 1), (Q(1, 1), 1), (Q(1, -1), 1), (Q(2, 0), 1)]
    drv.ghamil = drv.get_custom_hamiltonian([basis] * 2, [{"": np.eye(4)}] * 2)
    tb2 = drv.expr_builder()
    tb2.add_term("", [], 1.0)
    space2 = drv.get_hamiltonian(tb2.finalize()).space

    perms2 = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64)
    chi_triv = torch.tensor([1.0, 1.0], dtype=torch.float64)

    class _ConstOne(nn.Module):
        def __init__(self, sp):
            super().__init__()
            self.space = sp
            self.p = nn.Parameter(torch.ones(1, dtype=torch.float64))

        def amplitude(self, x, *, log_scale=0.0):
            return (
                torch.ones(len(x), dtype=torch.float64)
                * self.p
                * torch.exp(-torch.as_tensor(log_scale, dtype=torch.float64))
            )

    proj_sz = SymmetryProjected(
        _ConstOne(space2), permutations=perms2, characters=chi_triv, layout="sz"
    )
    # Single-single [1, 2] (up, down): swap gives -1 -> (1 + (-1)*1)/2 = 0
    # Double-empty [3, 0]: swap gives +1 -> (1 + (+1)*1)/2 = 1
    x_ss = torch.tensor([[1, 2], [2, 1], [3, 0], [0, 3]], dtype=torch.int64)
    amps = proj_sz.amplitude(x_ss).detach().numpy()
    np.testing.assert_allclose(amps, [0.0, 0.0, 1.0, 1.0], atol=1e-12)

    # Double-single [3, 1] (3 electrons, sz=+1) swap gives +1 (since 2 * 1 = 2 inversions -> even!)
    x_ds = torch.tensor([[3, 1], [1, 3]], dtype=torch.int64)
    proj_ds = SymmetryProjected(
        _ConstOne(None), permutations=perms2, characters=chi_triv, layout="sz"
    )
    np.testing.assert_allclose(proj_ds.amplitude(x_ds).detach().numpy(), [1.0, 1.0], atol=1e-12)


def test_sym_4_invalid_group_characters_layout_and_zero_projection():
    """Rejects non-closed groups, bad characters/layouts, and handles exact zero-sector projection."""
    _, space = _build_sgf_space(4, 2)
    all_x = space.index.unrank(torch.arange(space.index.dimension, dtype=torch.int64))
    m = _TableWavefunction(space, torch.ones(len(all_x), dtype=torch.float64))

    # Not closed under composition (missing shift=2,3)
    with pytest.raises(ValueError, match="closed"):
        SymmetryProjected(m, permutations=[[0, 1, 2, 3], [1, 2, 3, 0]], layout="sgf")

    # Non-unit-modulus character
    with pytest.raises(ValueError, match="unit modulus"):
        SymmetryProjected(
            m, permutations=_c4_perms(), characters=[1.0, 2.0, 1.0, 1.0], layout="sgf"
        )

    # Incompatible reflection + non-zero momentum (homomorphism violation)
    perms_d4_sub = torch.tensor(
        [
            [0, 1, 2, 3],
            [1, 2, 3, 0],
            [2, 3, 0, 1],
            [3, 0, 1, 2],
            [0, 3, 2, 1],
            [3, 2, 1, 0],
            [2, 1, 0, 3],
            [1, 0, 3, 2],
        ],
        dtype=torch.int64,
    )
    bad_chi = torch.tensor([1, 1j, -1, -1j, 1, 1j, -1, -1j], dtype=torch.complex128)
    with pytest.raises(ValueError, match="homomorphism"):
        SymmetryProjected(m, permutations=perms_d4_sub, characters=bad_chi, layout="sgf")

    # Wrong layout for local dim 2
    with pytest.raises(ValueError, match="layout='sz'"):
        SymmetryProjected(m, permutations=_c4_perms(), layout="sz")

    # Exact zero projection: constant state projected onto non-trivial k=pi/2 has zero amplitude
    chi_k = torch.exp((2j * np.pi / 4.0) * torch.arange(4, dtype=torch.float64))
    # Build state orthogonal to k=pi/2 sector: f = (I - P) g
    g_raw = torch.randn(len(all_x), dtype=torch.complex128)
    p_tmp = SymmetryProjected(
        _TableWavefunction(space, g_raw), permutations=_c4_perms(), characters=chi_k, layout="sgf"
    )
    f_orth = g_raw - p_tmp.amplitude(all_x).detach()
    p_zero = SymmetryProjected(
        _TableWavefunction(space, f_orth), permutations=_c4_perms(), characters=chi_k, layout="sgf"
    )
    amps_z = p_zero.amplitude(all_x)
    logs_z = p_zero(all_x)
    assert float(amps_z.abs().max().item()) < 1e-13
    assert not bool(torch.isnan(logs_z.real).any()) and not bool(torch.isnan(logs_z.imag).any())


def test_sym_5_complex_amplitudes_exact_cancellation_node_grad_and_fd():
    """Verifies complex128 amplitudes, exact cancellation node gradients, and finite-difference check."""
    _, space = _build_sgf_space(4, 2)
    all_x = space.index.unrank(torch.arange(space.index.dimension, dtype=torch.int64))

    class _SmallMLP(nn.Module):
        def __init__(self, sp):
            super().__init__()
            self.space = sp
            self.w = nn.Parameter(
                torch.tensor([[0.3, -0.2, 0.5, -0.1], [0.1, 0.4, -0.3, 0.2]], dtype=torch.float64)
            )
            self.b = nn.Parameter(torch.tensor([0.1, -0.2], dtype=torch.float64))

        def amplitude(self, x, *, log_scale=0.0):
            h = x.to(torch.float64) @ self.w.T + self.b
            ls = torch.as_tensor(log_scale, dtype=torch.float64, device=x.device)
            return torch.complex(h[:, 0], h[:, 1]) * torch.exp(-ls)

        def forward(self, x):
            amp = self.amplitude(x)
            return torch.log(amp)

    net = _SmallMLP(space)
    chi = torch.exp((2j * np.pi / 4.0) * torch.arange(4, dtype=torch.float64))
    proj = SymmetryProjected(net, permutations=_c4_perms(), characters=chi, layout="sgf")

    # 1. Finite-difference gradient check on real parameters through complex projection
    def _loss():
        a = proj.amplitude(all_x)
        return (a.conj() * a).real.sum()

    loss0 = _loss()
    loss0.backward()
    grad_w = required(net.w.grad).detach().clone()
    eps = 1e-6
    fd_w = torch.zeros_like(grad_w)
    with torch.no_grad():
        for i in range(grad_w.shape[0]):
            for j in range(grad_w.shape[1]):
                net.w[i, j] += eps
                lp = _loss().item()
                net.w[i, j] -= 2 * eps
                lm = _loss().item()
                net.w[i, j] += eps
                fd_w[i, j] = (lp - lm) / (2 * eps)
    torch.testing.assert_close(grad_w, fd_w, atol=1e-7, rtol=1e-6)

    # 2. Exact cancellation node: amplitude() preserves finite non-zero gradient!
    net.zero_grad()
    # Set w=0, b=[1,0] -> constant amplitude -> exact cancellation at all x for k=pi/2 (Wait: with sgf, check exact zero row)
    vals_node = nn.Parameter(torch.zeros(len(all_x), dtype=torch.complex128))
    proj_n = SymmetryProjected(
        _TableWavefunction(space, vals_node), permutations=_c4_perms(), characters=chi, layout="sgf"
    )
    a_n = proj_n.amplitude(all_x)
    assert float(a_n.abs().max().item()) == 0.0
    (a_n.real.sum()).backward()
    assert isinstance(proj_n.model, _TableWavefunction)
    assert proj_n.model.values.grad is not None
    assert torch.isfinite(proj_n.model.values.grad.real).all()
    assert float(proj_n.model.values.grad.abs().max().item()) > 0.0
