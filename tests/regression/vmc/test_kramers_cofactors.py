"""Opt-in complex cofactor sweeps at Kramers nodes and in regular rows."""

import pytest
import torch

from nqs_torch._backend import has_triton, nvidia_arch
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import KramersAdaptedNNBF
from nqs_torch.models._ops._determinant import determinant_sum


@pytest.mark.gpu
def test_ada_kramers_cofactor_pullback_at_a_zero_open_spinor(monkeypatch):
    device = torch.device("cuda")
    if not torch.cuda.is_available() or nvidia_arch(device) != (8, 9) or not has_triton():
        pytest.skip("requires Ada with Triton")
    from nqs_torch._kernels.triton.models import cofactors

    calls = []
    sweep = cofactors.complex_cofactors

    def record(matrix, weight, scale):
        calls.append(matrix.size(-1))
        return sweep(matrix, weight, scale)

    monkeypatch.setattr(cofactors, "complex_cofactors", record)
    torch.manual_seed(511)
    bits = [Q(i, groups=("U1Fermi",)) for i in (0, 1)]
    for n in (5, 7):
        space = Space([bits] * 10, sector={0: n})
        state = KramersAdaptedNNBF(
            space,
            n_pairs=2,
            n_orbital_sets=2,
            hidden_sizes=(4,),
            trainable_coefficients=True,
            device=device,
        )
        # Leave the second representative regular. The first is a node with a nonzero derivative.
        with torch.no_grad():
            for p in state.orbital_net.parameters():
                p.zero_()
            state.offset[:, :, n // 2].zero_()
        x = (torch.arange(10, device=device) < n).long()
        rows = torch.stack([x.roll(i) for i in range(4)])
        scales = torch.randn(4, 4, device=device, dtype=torch.float64)
        cot = torch.randn(4, 4, device=device, dtype=torch.complex128)

        def evaluate():
            value = state.amplitude(rows, log_scale=scales)
            assert value[:, :2].count_nonzero() == 0
            return torch.autograd.grad(value, tuple(state.parameters()), cot)

        calls.clear()
        reference = evaluate()
        assert not calls and reference[0][:, :, n // 2].norm() > 0
        state.accelerate_cofactors = True
        torch.testing.assert_close(evaluate(), reference, rtol=1e-10, atol=1e-11)
        assert calls == [n]

        # Check the same sweep with an explicit AD tangent and scales outside
        # the range in which ordinary determinant values can be represented.
        scale = scales[:, 0].new_tensor([-900.0, 900.0, 0.0, 1.0])
        factor = (scale / n).exp()[:, None, None, None]
        matrix = torch.randn(4, 2, n, n, device=device, dtype=cot.dtype) * factor
        matrix[2, :, :, 0] = 0
        tangent = torch.randn_like(matrix) * factor

        def forward_ad(kernel):
            with torch.autograd.forward_ad.dual_level():
                dual = torch.autograd.forward_ad.make_dual(matrix, tangent)
                value = determinant_sum(dual, cot[:, :2], log_scale=scale, accelerator=kernel)
                return torch.autograd.forward_ad.unpack_dual(value).tangent

        slow = forward_ad(None)
        fast = forward_ad(record)
        torch.testing.assert_close(fast, slow, atol=1e-10, rtol=1e-10)
        assert calls == [n, n]
