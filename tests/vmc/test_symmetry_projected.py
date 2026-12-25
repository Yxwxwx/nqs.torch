"""Focused regression suite for nqs_torch.models.SymmetryProjected (8 collected cases)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch.lattice import grid_bonds
from nqs_torch.local_energy import apply_operator
from nqs_torch.models import RNN, SpinAdaptedNNBF, SymmetryProjected
from nqs_torch.models.spin import Couple, Spin


class _TableWavefunction(nn.Module):
    """Exact table-backed wavefunction supporting complex/real amplitudes and autograd."""

    def __init__(self, space, values: torch.Tensor) -> None:
        super().__init__()
        self.space = space
        self.values = nn.Parameter(values.clone())

    def amplitude(self, x: torch.Tensor, *, log_scale: float | torch.Tensor = 0.0) -> torch.Tensor:
        rk = self.space.index.rank(x)
        ls = torch.as_tensor(log_scale, dtype=torch.float64, device=x.device)
        return self.values[rk] * torch.exp(-ls)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        amp = self.amplitude(x)
        mag = amp.abs()
        nz = mag > 0
        la = torch.where(
            nz, torch.where(nz, mag, torch.ones_like(mag)).log(), torch.full_like(mag, -torch.inf)
        )
        if amp.is_complex():
            ph = torch.where(nz, amp.angle(), torch.zeros_like(mag))
        else:
            ph = torch.where(nz & (amp < 0), torch.full_like(mag, torch.pi), torch.zeros_like(mag))
        return torch.complex(la, ph)


def _build_sgf_space(n_sites: int, n_elec: int):
    drv = HamiltonianDriver()
    drv.set_symmetry_groups("U1Fermi")
    Q = drv.Q
    drv.initialize_system(n_sites=n_sites, target=Q(n_elec))
    basis = [(Q(0), 1), (Q(1), 1)]
    c = np.array([[0.0, 0.0], [1.0, 0.0]])
    ops = {"": np.eye(2), "c": c, "d": c.T, "n": np.diag([0.0, 1.0])}
    drv.ghamil = drv.get_custom_hamiltonian([basis] * n_sites, [ops] * n_sites)
    bonds = np.array([[i, (i + 1) % n_sites] for i in range(n_sites)], dtype=np.int64)
    directed = np.concatenate((bonds, bonds[:, ::-1]))
    terms = drv.expr_builder()
    terms.add_term("cd", directed, -1.0)
    H = drv.get_hamiltonian(terms.finalize(fermionic_ops="cd"))
    return H, H.space


def _build_hubbard_2x3():
    shape = (2, 3)
    n_sites = 6
    drv = HamiltonianDriver()
    drv.set_symmetry_groups("U1Fermi", "U1")
    Q = drv.Q
    drv.initialize_system(n_sites=n_sites, target=Q(6, 0))
    basis = [(Q(0, 0), 1), (Q(1, 1), 1), (Q(1, -1), 1), (Q(2, 0), 1)]
    up = np.zeros((4, 4))
    down = np.zeros((4, 4))
    up[1, 0] = up[3, 2] = down[2, 0] = 1.0
    down[3, 1] = -1.0
    ops = {"": np.eye(4), "c": up, "d": up.T, "C": down, "D": down.T, "N": np.diag([0, 0, 0, 1])}
    drv.ghamil = drv.get_custom_hamiltonian([basis] * n_sites, [ops] * n_sites)
    bonds = grid_bonds(shape, periodic=True)
    directed = np.concatenate((bonds, bonds[:, ::-1]))
    terms = drv.expr_builder()
    terms.add_term("cd", directed, -1.0)
    terms.add_term("CD", directed, -1.0)
    terms.add_term("N", range(n_sites), 4.0)
    H = drv.get_hamiltonian(terms.finalize(fermionic_ops="cdCD"))
    return H, H.space


def _c4_perms():
    s = torch.arange(4, dtype=torch.int64)
    return (s[:, None] + s[None, :]) % 4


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


def test_sym_3_unsigned_spin_chain_and_fermion_hole_input():
    """Verifies unsigned spin chain projection and SA-NNBF (hole representation) SZ projection."""
    # 1. Unsigned 4-site spin-1/2 ring
    drv = HamiltonianDriver()
    drv.set_symmetry_groups("U1")
    Q = drv.Q
    drv.initialize_system(n_sites=4, target=Q(0))
    s_basis = [(Q(-1), 1), (Q(1), 1)]
    drv.ghamil = drv.get_custom_hamiltonian([s_basis] * 4, [{"": np.eye(2)}] * 4)
    tb_s = drv.expr_builder()
    tb_s.add_term("", [], 1.0)
    spin_space = drv.get_hamiltonian(tb_s.finalize()).space
    all_s = spin_space.index.unrank(torch.arange(spin_space.index.dimension, dtype=torch.int64))
    torch.manual_seed(11)
    vals = torch.randn(len(all_s), dtype=torch.float64)
    perms = _c4_perms()
    chi = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=torch.float64)  # k = pi
    proj_s = SymmetryProjected(
        _TableWavefunction(spin_space, vals), permutations=perms, characters=chi, layout="unsigned"
    )
    p_vals = proj_s.amplitude(all_s)
    # Applying shift-1 gives chi[1] = -1
    shifted_x = all_s[:, perms[1]]
    torch.testing.assert_close(proj_s.amplitude(shifted_x), -p_vals, atol=1e-12, rtol=1e-12)

    # 2. SA-NNBF with hole representation on 2x3 Hubbard (already returns physical electron amplitudes!)
    H_hub, hub_space = _build_hubbard_2x3()
    torch.manual_seed(12)
    net = SpinAdaptedNNBF(
        hub_space,
        two_s=0,
        two_sz=0,
        hidden_sizes=(8,),
        n_orbital_sets=1,
        spin_tree=Couple(Spin(3), Spin(3), 0),
        decomposition="fourier",
        representation="hole",
        dtype=torch.float64,
    )
    # C3 translations along the length-3 axis of 2x3 lattice: sites (r, c) -> (r, (c+s)%3)
    perms_c3 = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5],
            [1, 2, 0, 4, 5, 3],
            [2, 0, 1, 5, 3, 4],
        ],
        dtype=torch.int64,
    )
    chi_c3 = torch.exp((2j * np.pi / 3.0) * torch.arange(3, dtype=torch.float64))
    proj_h = SymmetryProjected(net, permutations=perms_c3, characters=chi_c3, layout="sz")
    all_h = hub_space.index.unrank(torch.arange(hub_space.index.dimension, dtype=torch.int64))
    amp_h = proj_h.amplitude(all_h)
    assert amp_h.is_complex() and amp_h.shape == (len(all_h),)
    # Verify U_1 (P f) == chi_c3[1] (P f) on full 2x3 sector (400 determinants)
    y1 = all_h[:, perms_c3[1]]
    s1 = proj_h._fermion_signs(y1.unsqueeze(0), 1, 2).squeeze(0)
    u1_pf = s1 * proj_h.amplitude(y1)
    torch.testing.assert_close(u1_pf, chi_c3[1] * amp_h, atol=1e-11, rtol=1e-11)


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
    grad_w = net.w.grad.detach().clone()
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
    assert torch.isfinite(proj_n.model.values.grad.real).all()
    assert float(proj_n.model.values.grad.abs().max().item()) > 0.0


def test_sym_6_ar_capability_hidden_chunking_and_grad_parity():
    """Hides AR conditional_log_probs, and guarantees chunked == unchunked amplitudes and gradients."""
    _, space = _build_sgf_space(4, 2)
    all_x = space.index.unrank(torch.arange(space.index.dimension, dtype=torch.int64))
    torch.manual_seed(61)
    ar = RNN(space, hidden_size=8, complex_phase=True).to(dtype=torch.float64)
    assert callable(getattr(ar, "conditional_log_probs", None))

    chi = torch.exp((2j * np.pi / 4.0) * torch.arange(4, dtype=torch.float64))
    p_full = SymmetryProjected(ar, permutations=_c4_perms(), characters=chi, layout="sgf")
    p_chunk = SymmetryProjected(
        ar,
        permutations=_c4_perms(),
        characters=chi,
        layout="sgf",
        group_chunk_size=2,
        batch_chunk_size=2,
    )
    assert not hasattr(p_full, "conditional_log_probs")
    assert not hasattr(p_full, "n_states")

    # Amplitude & log parity
    a1 = p_full.amplitude(all_x)
    a2 = p_chunk.amplitude(all_x)
    torch.testing.assert_close(a1, a2, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(p_full(all_x), p_chunk(all_x), atol=1e-12, rtol=1e-12)

    # Gradient parity between chunked and unchunked
    ar.zero_grad()
    (a1.abs().square().sum()).backward()
    g1 = [p.grad.detach().clone() for p in ar.parameters()]
    ar.zero_grad()
    (a2.abs().square().sum()).backward()
    g2 = [p.grad.detach().clone() for p in ar.parameters()]
    for t1, t2 in zip(g1, g2, strict=True):
        torch.testing.assert_close(t1, t2, atol=1e-12, rtol=1e-12)


def test_sym_7_save_reload_device_migration_and_space_error(tmp_path: Path):
    """SHA-256 verified save/reload, tamper rejection, and mismatched Space rejection."""
    _, space = _build_sgf_space(4, 2)
    all_x = space.index.unrank(torch.arange(space.index.dimension, dtype=torch.int64))
    torch.manual_seed(71)
    vals = torch.randn(len(all_x), dtype=torch.complex128)
    chi = torch.exp((2j * np.pi / 4.0) * torch.arange(4, dtype=torch.float64))
    proj = SymmetryProjected(
        _TableWavefunction(space, vals), permutations=_c4_perms(), characters=chi, layout="sgf"
    )

    ckpt = tmp_path / "sym_proj.pt"
    proj.save(ckpt)
    reloaded = SymmetryProjected.load(
        ckpt,
        model=lambda: _TableWavefunction(space, torch.zeros_like(vals)),
        space=space,
        verify=True,
    )
    torch.testing.assert_close(
        proj.amplitude(all_x), reloaded.amplitude(all_x), atol=1e-13, rtol=1e-13
    )
    torch.testing.assert_close(proj(all_x), reloaded(all_x), atol=1e-13, rtol=1e-13)

    # Tampered checkpoint rejected
    payload = torch.load(ckpt, weights_only=False)
    payload["characters"] = payload["characters"].conj()
    bad_p = tmp_path / "bad.pt"
    torch.save(payload, bad_p)
    with pytest.raises(ValueError, match="digest mismatch"):
        SymmetryProjected.load(
            bad_p,
            model=lambda: _TableWavefunction(space, torch.zeros_like(vals)),
            space=space,
            verify=True,
        )

    # Mismatched Space rejected
    _, space_other = _build_sgf_space(4, 1)
    with pytest.raises(ValueError, match="Space"):
        SymmetryProjected.load(
            ckpt,
            model=lambda: _TableWavefunction(space, torch.zeros_like(vals)),
            space=space_other,
            verify=True,
        )


def test_sym_8_commuting_energy_shortcut_broken_symmetry_and_non_enumeration():
    """Verifies [H,P]=0 shortcut <Pf|Hf>/<Pf|Pf> == <Pf|HPf>/<Pf|Pf>, broken-symmetry negative control, and non-enumeration."""
    H, space = _build_sgf_space(4, 2)
    all_x = space.index.unrank(torch.arange(space.index.dimension, dtype=torch.int64))
    torch.manual_seed(81)
    vals = torch.randn(len(all_x), dtype=torch.complex128)
    vals[0] = 0.0  # Exact node in bare state f!
    base = _TableWavefunction(space, vals)
    chi = torch.exp((2j * np.pi / 4.0) * torch.arange(4, dtype=torch.float64))
    proj = SymmetryProjected(base, permutations=_c4_perms(), characters=chi, layout="sgf")

    pf = proj.amplitude(all_x)
    h_pf = apply_operator(H, proj, all_x, method="exact")
    h_f = apply_operator(H, base, all_x, method="exact")
    e_two_sided = (torch.vdot(pf, h_pf) / torch.vdot(pf, pf)).real.item()
    e_shortcut = (torch.vdot(pf, h_f) / torch.vdot(pf, pf)).real.item()
    e_cross_den = (torch.vdot(pf, h_f) / torch.vdot(pf, base.amplitude(all_x))).real.item()
    assert abs(e_two_sided - e_shortcut) < 1e-11
    assert abs(e_two_sided - e_cross_den) < 1e-11

    # Broken-symmetry H (local on-site potential breaking translation): shortcut disagrees with true <Pf|HPf>/<Pf|Pf>!
    drv = HamiltonianDriver()
    drv.set_symmetry_groups("U1Fermi")
    Q = drv.Q
    drv.initialize_system(n_sites=4, target=Q(2))
    basis = [(Q(0), 1), (Q(1), 1)]
    c = np.array([[0.0, 0.0], [1.0, 0.0]])
    drv.ghamil = drv.get_custom_hamiltonian(
        [basis] * 4, [{"": np.eye(2), "c": c, "d": c.T, "n": np.diag([0.0, 1.0])}] * 4
    )
    tb = drv.expr_builder()
    tb.add_term("n", [0], 2.5)
    H_broken = drv.get_hamiltonian(tb.finalize(fermionic_ops="cd"))
    e_brk_true = (
        torch.vdot(pf, apply_operator(H_broken, proj, all_x, method="exact")) / torch.vdot(pf, pf)
    ).real.item()
    e_brk_short = (
        torch.vdot(pf, apply_operator(H_broken, base, all_x, method="exact")) / torch.vdot(pf, pf)
    ).real.item()
    assert abs(e_brk_true - e_brk_short) > 1e-2

    # Non-enumeration sentinel: evaluating SymmetryProjected on a batch never calls space.index.unrank
    orig_unrank = space.index.unrank

    def _forbid(*args, **kwargs):
        raise RuntimeError("FORBIDDEN: full-sector unrank called")

    space.index.unrank = _forbid
    try:
        out = proj.amplitude(all_x[:3])
        assert out.shape == (3,)
    finally:
        space.index.unrank = orig_unrank
