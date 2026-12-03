"""Scientific precision and device independence of ordinary PyTorch operations in nqs."""

import pytest
import torch

from nqs_torch import device_scope

pytestmark = pytest.mark.gpu


def test_device_scope_user_model_and_derivatives(gpu_device):
    gen = torch.Generator().manual_seed(6992)
    for dtype in (torch.float64, torch.complex128):
        x = torch.randn((4, 5), dtype=dtype, generator=gen)
        weight = torch.randn((3, 5), dtype=dtype, generator=gen)

        def evaluate(a, b):
            a = a.detach().requires_grad_()
            output = torch.nn.functional.linear(a, b).tanh()
            gradient = torch.autograd.grad(output.real.square().sum(), a)[0]
            return output, gradient

        expected = evaluate(x, weight)
        with device_scope(gpu_device):
            got = evaluate(x.to(gpu_device), weight.to(gpu_device))
            for observed, reference in zip(got, expected, strict=True):
                assert observed.device == gpu_device
                torch.testing.assert_close(observed.cpu(), reference, atol=2e-12, rtol=1e-10)
            # This strided reduction must preserve an exactly zero fiber in the adjoint.
            z = torch.zeros((7, 4, 3), dtype=dtype)
            z[:, :, 1:] = x.real.flatten()[:2].to(dtype)
            torch.testing.assert_close(
                z.to(gpu_device).sum(-2).cpu(), z.sum(-2), atol=0, rtol=1e-15
            )
            bits = torch.tensor(
                [1.0, 1.0 + 2**-40, -1.0 - 2**-40], device=gpu_device, dtype=torch.float64
            )
            assert bits.amax().item() == 1 + 2**-40
            assert bits.amin().item() == -1 - 2**-40

    runtime = torch.get_device_module(gpu_device)
    streams = (runtime.Stream(device=gpu_device), runtime.default_stream(gpu_device))
    host = torch.randn((11, 11), dtype=torch.float64, generator=gen)
    with device_scope(gpu_device):
        for i, stream in enumerate(streams * 2):
            with runtime.stream(stream):
                for dtype in (torch.float64, torch.complex128):
                    ref = host.to(dtype) + i
                    matrix = host.to(gpu_device, dtype=dtype) + i
                    torch.testing.assert_close((matrix @ matrix).cpu(), ref @ ref)
                    lu = torch.linalg.lu_factor_ex(matrix)
                    torch.testing.assert_close(lu.LU.cpu(), torch.linalg.lu_factor_ex(ref).LU)


def test_device_spectral_factors_and_slogdet(gpu_device):
    rng = torch.Generator().manual_seed(77)
    for dtype in (torch.float64, torch.complex128):
        a = torch.randn((3, 5, 3), dtype=dtype, generator=rng)
        a[1, :, 0] = a[1, :, 1]
        a[2].zero_()
        h = a.mH @ a
        with device_scope(gpu_device):
            for source in (a, a.mH):
                u, s, vh = torch.linalg.svd(source.to(gpu_device), full_matrices=False)
                u, s, vh = u.cpu(), s.cpu(), vh.cpu()
                torch.testing.assert_close((u * s[:, None]) @ vh, source, rtol=1e-10, atol=2e-12)
                for z in (u, vh.mH):
                    gram = z.mH @ z
                    torch.testing.assert_close(
                        gram,
                        torch.eye(gram.shape[-1], dtype=dtype).expand_as(gram),
                        atol=3e-12,
                        rtol=1e-10,
                    )
            upper = h.clone()
            i, j = torch.tril_indices(3, 3, -1)
            upper[:, i, j] = torch.nan
            e, q = torch.linalg.eigh(upper.to(gpu_device), UPLO="U")
            torch.testing.assert_close(e.cpu(), torch.linalg.eigvalsh(h), atol=1e-11, rtol=1e-11)
            torch.testing.assert_close(
                h @ q.cpu(), q.cpu() * e.cpu()[:, None], atol=1e-11, rtol=1e-11
            )
            empty = torch.empty((2, 0, 0), dtype=dtype, device=gpu_device)
            phase, logs = torch.linalg.slogdet(empty)
            torch.testing.assert_close(phase.cpu(), torch.ones(2, dtype=dtype))
            torch.testing.assert_close(logs.cpu(), torch.zeros(2, dtype=torch.float64))
            sign, logabs = torch.linalg.slogdet(h[2].to(gpu_device))
            assert sign.item() == 0 and logabs.item() == -torch.inf


def test_musa_compiles_determinant_and_its_complex_gradient():
    import os

    from torch._dynamo.backends.registry import lookup_backend

    from nqs_torch._backend import torch_device
    from nqs_torch.linalg import slogdet

    device = os.getenv("VMC_TEST_DEVICE", "cuda")
    if device.partition(":")[0] != "musa":
        pytest.skip("checks the MP22 Inductor lowering")
    device = torch_device(device)
    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return lookup_backend("inductor")(graph, inputs)

    fn = torch.compile(slogdet, fullgraph=True, backend=backend)
    rng = torch.Generator().manual_seed(7218)
    host = torch.randn((7, 4, 4), generator=rng, dtype=torch.complex128).requires_grad_()
    matrix = host.detach().to(device).requires_grad_()
    phase, logs = fn(matrix)
    ref_phase, ref_logs = torch.linalg.slogdet(host)
    grad = torch.autograd.grad((logs + phase.imag).sum(), matrix)[0]
    expect = torch.autograd.grad((ref_logs + ref_phase.imag).sum(), host)[0]
    assert graphs
    torch.testing.assert_close(phase.cpu(), ref_phase, rtol=1e-10, atol=2e-12)
    torch.testing.assert_close(logs.cpu(), ref_logs, rtol=1e-10, atol=2e-12)
    torch.testing.assert_close(grad.cpu(), expect, rtol=1e-9, atol=1e-10)
