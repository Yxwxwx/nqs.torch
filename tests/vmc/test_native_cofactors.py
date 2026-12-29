"""Independent minors and singular-node parity for real cofactor sweeps."""

import pytest
import torch


@pytest.mark.gpu
def test_half_warp_cofactors_preserve_nodes_and_log_scales(native_namespace, monkeypatch):
    if native_namespace is None or torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("requires Ada and the modern native operators")
    pytest.importorskip("triton")
    from nqs_torch import _native
    from nqs_torch._kernels.triton.models.cofactors import cofactors

    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(195)
    launch = native_namespace.weighted_cofactors
    calls = []

    def record(a, w, s):
        calls.append(a.shape[-1])
        return launch(a, w, s)

    monkeypatch.setattr(_native, "native_operator", lambda device, name: record)
    for n in range(9, 17):
        a = torch.randn(513, n, n, dtype=torch.float64, device=device, generator=rng)
        a[1, :, 0] = 0
        a[2, :2] = 0
        a[3, -1] = 0
        a[4, :, 2] *= 1e-120
        a[4, :, -1] *= 1e120
        a[5, :, 1] = a[5, :, 0]
        a[-1, -1, -1] = torch.inf
        w = a.new_tensor(-0.25).expand(len(a))
        s = torch.randn(len(a), dtype=a.dtype, device=device, generator=rng)
        out = cofactors(a, w, s)
        assert calls[-1] == n and out[-1].isnan().all()
        assert out[1, :, 0].abs().max() > 0 and out[2].count_nonzero() == 0
        # Independent signed minors at both singular ranks, including the weak first column.
        i = torch.arange(n, device=device)
        keep = i.expand(n, n)[i[:, None] != i].view(n, n - 1)
        minors = a[:5, keep[:, None, :, None], keep[None, :, None, :]]
        sign, logs = torch.linalg.slogdet(minors)
        expected = sign * (-1.0) ** (i[:, None] + i) * w[0] * (logs - s[:5, None, None]).exp()
        torch.testing.assert_close(out[:5], expected, atol=1e-8, rtol=1e-10)
        with monkeypatch.context() as fallback:
            fallback.setattr(_native, "native_operator", lambda *_: None)
            ref = cofactors(a, w, s, num_warps=1)
        torch.testing.assert_close(out, ref, atol=0, rtol=0, equal_nan=True)
    assert calls == list(range(9, 17))
    a = torch.eye(9, device=device, dtype=torch.float64).repeat(2, 1, 1)
    w, s = a.new_ones(2), a.new_zeros(2)
    for invalid in (a.mT, a.float(), a[:, :8, :8].contiguous(), a.clone().requires_grad_()):
        with pytest.raises(RuntimeError):
            launch(invalid, w, s)
    with pytest.raises(RuntimeError, match="one weight"):
        launch(a, w[:1], s)
