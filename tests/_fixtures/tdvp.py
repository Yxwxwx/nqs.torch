"""Independent spin and fermion Hamiltonians and TDVP trial states."""

import numpy as np
import torch
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch.hilbert import Space


def _pauli_spin_driver(n_sites: int):
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1")
    driver.initialize_system(n_sites)
    q0 = driver.Q(0)
    eye = np.eye(2, dtype=np.complex128)
    sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sy = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    site_basis = [[(q0, 2)]] * n_sites
    site_ops = [{"": eye, "X": sx, "Y": sy, "Z": sz}] * n_sites
    driver.ghamil = driver.get_custom_hamiltonian(site_basis, site_ops)
    return driver


def _build_ising(n_sites: int, edges, *, j_zz: float, h_x: float, h_z: float = 0.0):
    driver = _pauli_spin_driver(n_sites)
    b = driver.expr_builder()
    for i, j in edges:
        b.add_term("ZZ", [i, j], j_zz)
    if h_x != 0.0:
        for i in range(n_sites):
            b.add_term("X", [i], h_x)
    if h_z != 0.0:
        for i in range(n_sites):
            b.add_term("Z", [i], h_z)
    return driver.get_hamiltonian(b.finalize())


def _build_single_spin_op(bx: float, by: float, bz: float, shift: float = 0.0):
    driver = _pauli_spin_driver(1)
    b = driver.expr_builder()
    if bx != 0.0:
        b.add_term("X", [0], bx)
    if by != 0.0:
        b.add_term("Y", [0], by)
    if bz != 0.0:
        b.add_term("Z", [0], bz)
    if shift != 0.0:
        b.add_term("", [], shift)
    return driver.get_hamiltonian(b.finalize())


def _build_hofstadter_obc(nx: int, ny: int, n_fermions: int, *, t=1.0, alpha=0.25, V=2.0, hv=0.0):
    n_sites = nx * ny
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi")
    driver.initialize_system(n_sites, target=driver.Q(n_fermions))
    q0, q1 = driver.Q(0), driver.Q(1)
    eye = np.eye(2, dtype=np.complex128)
    c_dag = (q1, np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128))
    c_ann = (-q1, np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128))
    n_op = (q0, np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128))
    site_basis = [[(q0, 1), (q1, 1)]] * n_sites
    site_ops = [{"": eye, "C": c_dag, "D": c_ann, "N": n_op}] * n_sites
    driver.ghamil = driver.get_custom_hamiltonian(site_basis, site_ops)
    b = driver.expr_builder()
    for x in range(nx):
        for y in range(ny):
            i = ny * x + y
            if x + 1 < nx:
                j = ny * (x + 1) + y
                b.add_term("CD", [j, i], -t)
                b.add_term("CD", [i, j], -t)
                if V != 0.0:
                    b.add_term("NN", [i, j], V)
            if y + 1 < ny:
                j = ny * x + (y + 1)
                phase = np.exp(2j * np.pi * alpha * x)
                b.add_term("CD", [j, i], -t * phase)
                b.add_term("CD", [i, j], -t * np.conj(phase))
                if V != 0.0:
                    b.add_term("NN", [i, j], V)
    if hv != 0.0:
        b.add_term("N", [0], hv)
    return driver.get_hamiltonian(b.finalize())


def _kronecker_matrix(n_sites: int, terms):
    """Independent NumPy Kronecker-product oracle for Pauli Hamiltonians."""
    ops = {
        "I": np.eye(2, dtype=np.complex128),
        "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
        "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
    }
    dim = 1 << n_sites
    H = np.zeros((dim, dim), dtype=np.complex128)
    for coeff, paulis in terms:
        mat = np.array([[1.0 + 0j]])
        for s in range(n_sites):
            mat = np.kron(mat, ops[paulis.get(s, "I")])
        H += coeff * mat
    return H


class LogStateVector(nn.Module):
    """Exact complete complex state ansatz parameterized by log-amplitude and phase."""

    def __init__(self, space: Space, init_psi: torch.Tensor):
        super().__init__()
        self.space = space
        psi = init_psi.to(torch.complex128)
        psi = psi / psi.norm()
        self.log_amp = nn.Parameter(psi.abs().clamp_min(1e-15).log().to(torch.float64))
        self.phase = nn.Parameter(psi.angle().to(torch.float64))

    def forward(self, x):
        idx = self.space.index.rank(x)
        return torch.complex(self.log_amp[idx], self.phase[idx])

    def amplitude(self, x, *, log_scale=0.0):
        idx = self.space.index.rank(x)
        scale = torch.as_tensor(log_scale, dtype=torch.float64, device=x.device)
        return torch.polar((self.log_amp[idx] - scale).exp(), self.phase[idx])


class HolomorphicComplexRBM(nn.Module):
    """Complex RBM parameterized by paired real/imag coordinates (holomorphic in z = x + i y)."""

    def __init__(self, n_sites: int, n_hidden: int, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.n_sites = n_sites
        self.n_hidden = n_hidden
        self.w_re = nn.Parameter(
            0.15 * torch.randn(n_hidden, n_sites, generator=g, dtype=torch.float64)
        )
        self.w_im = nn.Parameter(
            0.15 * torch.randn(n_hidden, n_sites, generator=g, dtype=torch.float64)
        )
        self.b_re = nn.Parameter(0.1 * torch.randn(n_hidden, generator=g, dtype=torch.float64))
        self.b_im = nn.Parameter(0.1 * torch.randn(n_hidden, generator=g, dtype=torch.float64))
        self.a_re = nn.Parameter(0.1 * torch.randn(n_sites, generator=g, dtype=torch.float64))
        self.a_im = nn.Parameter(0.1 * torch.randn(n_sites, generator=g, dtype=torch.float64))

    def forward(self, x):
        spins = (1.0 - 2.0 * x.to(torch.float64)).to(torch.complex128)
        W = torch.complex(self.w_re, self.w_im)
        b = torch.complex(self.b_re, self.b_im)
        a = torch.complex(self.a_re, self.a_im)
        theta = spins @ W.T + b[None, :]
        # Stable complex log(2 cosh(z)) = z + log(1 + exp(-2z)) for Re(z)>=0 else -z + log(1 + exp(2z))
        pos = theta.real >= 0
        signed = torch.where(pos, theta, -theta)
        log_2cosh = signed + torch.log1p(torch.exp(-2.0 * signed))
        return spins @ a + log_2cosh.sum(dim=-1)


class FrozenBackboneAnsatz(nn.Module):
    """Ordinary nn.Module with a frozen real trunk and trainable complex output head."""

    def __init__(self, n_sites: int, hidden: int = 8, seed: int = 7):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.trunk = nn.Linear(n_sites, hidden, dtype=torch.float64)
        self.head_re = nn.Linear(hidden, 1, dtype=torch.float64)
        self.head_im = nn.Linear(hidden, 1, dtype=torch.float64)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(0.2 * torch.randn(p.shape, generator=g, dtype=torch.float64))

    def forward(self, x):
        s = 1.0 - 2.0 * x.to(torch.float64)
        h = torch.tanh(self.trunk(s))
        return torch.complex(self.head_re(h).squeeze(-1), self.head_im(h).squeeze(-1))
