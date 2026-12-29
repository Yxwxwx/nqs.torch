"""Finite-space references shared by the VMC component tests."""

import numpy as np
import torch
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch.hamiltonian import Connections
from nqs_torch.hilbert import Q, Space


def single_site(matrix):
    driver = HamiltonianDriver()
    driver.set_symmetry_groups()
    driver.initialize_system(1)
    n = len(matrix)
    driver.ghamil = driver.get_custom_hamiltonian(
        [[(driver.Q(), n)]], [{"": np.eye(n), "A": matrix.numpy()}]
    )
    b = driver.expr_builder().add_term("A", [0], 1)
    return driver.get_hamiltonian(b.finalize())


def spin_h(length, *, x=1.0, zz=-0.4):
    driver = HamiltonianDriver()
    driver.set_symmetry_groups()
    driver.initialize_system(length)
    ops = {"": np.eye(2), "X": np.array([[0.0, 1.0], [1.0, 0.0]]), "Z": np.diag([1.0, -1.0])}
    driver.ghamil = driver.get_custom_hamiltonian([[(driver.Q(), 2)]] * length, [ops] * length)
    terms = driver.expr_builder().add_term("X", range(length), x)
    if zz and length > 1:
        terms.add_term("ZZ", [k for i in range(length - 1) for k in (i, i + 1)], zz)
    return driver.get_hamiltonian(terms.finalize())


class _TableState(nn.Module):
    """Complete finite-space complex amplitude table for independent math oracles."""

    real_amplitudes: bool

    def __init__(self, space, real_init, imag_init=None):
        super().__init__()
        self.space = space
        self.re = nn.Parameter(torch.as_tensor(real_init, dtype=torch.float64).clone())
        self.im = (
            nn.Parameter(torch.as_tensor(imag_init, dtype=torch.float64).clone())
            if imag_init is not None
            else None
        )

    @classmethod
    def from_vector(cls, space, vec: torch.Tensor):
        state = cls(space, vec.real, vec.imag if vec.is_complex() else None)
        state.real_amplitudes = not vec.is_complex()
        return state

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

    @classmethod
    def one_site(cls, matrix: torch.Tensor):
        return cls(Space([[Q(groups=())] * len(matrix)]), matrix)

    def connections(self, x, *, execution="auto") -> Connections:
        idx = self.space.index.rank(x)
        matrix = self._mat.to(x.device)
        indices = torch.arange(matrix.shape[0], device=x.device)
        all_s = self.space.index.unrank(indices)
        diags = matrix[idx, idx]
        r_states, r_vals, counts = [], [], []
        for r in idx.tolist():
            row = matrix[r]
            cols = ((indices != r) & (row != 0)).nonzero(as_tuple=False).squeeze(-1)
            counts.append(len(cols))
            if len(cols):
                r_states.append(all_s[cols])
                r_vals.append(row[cols])
        offsets = torch.zeros(len(idx) + 1, dtype=torch.int64, device=x.device)
        if len(idx):
            offsets[1:] = torch.tensor(counts, dtype=torch.int64, device=x.device).cumsum(0)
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


class TinyModel(nn.Module):
    def __init__(self, device, complex_phase):
        super().__init__()
        self.theta = nn.Parameter(torch.linspace(0.1, 0.4, 6, device=device, dtype=torch.float64))
        self.complex_phase = complex_phase

    def forward(self, x):
        s = x[:, 0]
        magnitude = self.theta[0] * s + self.theta[1] * s.square() + self.theta[2] * (s == 1)
        phase = self.theta[3] * s + self.theta[4] * s.square() + self.theta[5] * (s == 2)
        return torch.complex(magnitude, phase) if self.complex_phase else magnitude


def _system(diagonal):
    space = Space([[Q(groups=())] * len(diagonal)])
    return _DenseOp(space, np.diag(diagonal))
