"""Check Kramers determinants against a division-free polynomial at singular points."""

from itertools import combinations, permutations

import numpy as np
import pytest
import torch
from torch import nn

from nqs_torch.kramers import time_reverse
from nqs_torch.models import KramersAdaptedNNBF, KramersPairedStates, as_multistate

from .test_kramers import _qc


def _space(n=3):
    return _qc(np.zeros((6, 6), complex), np.zeros((6,) * 4, complex), n).space


class _Zero(nn.Module):
    def __init__(self, cols):
        super().__init__()
        self.cols = cols

    def forward(self, z):
        return z.new_zeros((len(z), 2, 6, self.cols), dtype=torch.complex128)


def _polynomial(offset, weight, n):
    table = torch.view_as_complex(offset)
    j = torch.kron(
        torch.eye(3, dtype=table.dtype, device=table.device), table.new_tensor([[0, -1], [1, 0]])
    )
    columns = torch.stack((table, j @ table.conj()), -1).flatten(-2)[:, :n]
    weights = torch.view_as_complex(weight)
    result = []
    for col in range(n - 1, columns.shape[2]):
        matrix = columns[:, :, [*range(n - 1), col]]
        value = matrix.new_zeros(len(table))
        for p in permutations(range(n)):
            parity = (-1) ** sum(a > b for a, b in combinations(p, 2))
            value = value + parity * matrix[:, range(n), list(p)].prod(1)
        coeff = weights[:, (col - n + 1) // 2]
        result.append(((coeff.conj() if col % 2 else coeff) * value).sum())
    return torch.stack(result)


class _Values(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model.amplitude(x)[0]


def _derivatives(n, case, device):
    torch.manual_seed(200 + n)
    table = torch.randn(2, 6, n // 2 + 2, dtype=torch.complex128, device=device)
    coeff = torch.randn(2, 2, dtype=torch.complex128, device=device)
    if case == "cancel":
        table[1] = table[0]
        coeff[1] = -coeff[0]
    if case == "node":
        table[:, :, n // 2 :] = 0
    if case == "double":
        table[:, :, 0] = 0
    state = KramersAdaptedNNBF(
        _space(n),
        n_pairs=2,
        n_orbital_sets=2,
        orbital_net=_Zero(n // 2 + 2),
        orbitals=table,
        coefficients=coeff,
        trainable_coefficients=True,
        device=device,
    )
    x = (torch.arange(6, device=device) < n).long()[None]
    wrapped = _Values(state)

    def raw(o, c):
        return torch.func.functional_call(
            wrapped, {"model.offset": o, "model.coefficients": c}, (x,)
        )

    args = (state.offset, state.coefficients)
    tangent = tuple(torch.randn_like(a) for a in args)
    out, actual, *_ = torch.func.jvp(raw, args, tangent)
    expected, ref, *_ = torch.func.jvp(lambda o, c: _polynomial(o, c, n), args, tangent)
    torch.testing.assert_close(out, expected, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(actual, ref, atol=1e-10, rtol=1e-10)
    cot = torch.randn_like(out)
    g = torch.autograd.grad(out, args, cot)
    h = torch.autograd.grad(expected, args, cot)
    torch.testing.assert_close(g, h, atol=1e-10, rtol=1e-10)
    if n == 3:
        # Ordinary calls share the core cofactors. JVPs use the polar determinant path.
        value = state.amplitude(x)[0]
        torch.testing.assert_close(value, expected, atol=1e-11, rtol=1e-11)
        torch.testing.assert_close(torch.autograd.grad(value, args, cot), h, atol=1e-10, rtol=1e-10)
    if case in ("cancel", "node"):
        logs = state(x)
        assert logs.real.isneginf().all() and (logs.imag == 0).all() and actual.norm() > 0

    def step(t):
        return raw(*(a + t * b for a, b in zip(args, tangent)))

    fd = (step(1e-5) - step(-1e-5)) / 2e-5
    err = (actual - fd).norm() / ref.norm().clamp_min(1.0)
    if case == "regular":
        assert err < 1e-5
        if n == 3:
            with torch.no_grad():
                for factor in (1e-120, 1e120):
                    state.offset.copy_(torch.view_as_real(table) * factor)
                    shift = 3 * np.log(factor)
                    torch.testing.assert_close(state.amplitude(x, log_scale=shift)[0], expected)
                    torch.testing.assert_close((state(x)[0] - shift).exp(), expected)
    return dict(
        n=n,
        case=case,
        jvp=(actual - ref).abs().max().item(),
        vjp=max((a - b).abs().max().item() for a, b in zip(g, h)),
        fd=err.item(),
    )


def test_singular_core_and_open_spinor_derivatives():
    for n in (1, 3, 5):
        for case in ("regular", "node", "cancel"):
            _derivatives(n, case, "cpu")
    _derivatives(5, "double", "cpu")


def test_paired_gauges_hole_initialization_and_shared_weights():
    space = _space()
    x = space.index.unrank(torch.arange(4))
    tx, s = time_reverse(x)
    f = KramersAdaptedNNBF(space, n_pairs=2, n_orbital_sets=2)
    f.initialize_holes()
    base = nn.Sequential(
        nn.Linear(6, 4, dtype=torch.float64), nn.Tanh(), nn.Linear(4, 1, dtype=torch.float64)
    )

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = base

        def forward(self, x):
            return self.base(x.double()).squeeze(-1)

    with pytest.raises(ValueError, match="forward_returns"):
        KramersPairedStates(space, [Head(), Head()])
    wrapper = KramersPairedStates(space, [Head(), Head()], forward_returns="amplitude")
    assert len(list(as_multistate(wrapper).parameters())) == len(list(base.parameters()))
    for family in (f, wrapper):
        amp = family.amplitude(x)
        torch.testing.assert_close(amp, family(x).exp())
        torch.testing.assert_close(family.amplitude(tx)[:, 1::2], s[:, None] * amp[:, ::2].conj())
        with pytest.raises(ValueError, match="ambiguous"):
            family.amplitude(x, log_scale=torch.ones(4))
        scale = torch.randn(4, 4, dtype=torch.float64)
        for shift in (scale, scale[:1], scale[:, :1], scale[0, 0]):
            torch.testing.assert_close(family.amplitude(x, log_scale=shift), amp * (-shift).exp())
        assert family.amplitude(x[:0]).shape == (0, 4)
    with pytest.raises(ValueError, match="deterministic"):
        KramersAdaptedNNBF(space, n_pairs=1, orbital_net=nn.Dropout())
    with pytest.raises(ValueError, match="R=K"):
        KramersAdaptedNNBF(space, n_pairs=2).initialize_holes()
    with pytest.raises(MemoryError):
        KramersAdaptedNNBF(space, n_pairs=2, memory_budget_bytes=12).amplitude(x)

    class TinyLog(nn.Module):
        def forward(self, x):
            return torch.complex(-910.0 + x[:, 0].double(), x[:, 1].double() * 0.2)

    tiny = KramersPairedStates(space, TinyLog(), forward_returns="log")
    assert tiny(x).real.isfinite().all()
    torch.testing.assert_close(tiny.amplitude(x, log_scale=-910.0), (tiny(x) + 910.0).exp())
