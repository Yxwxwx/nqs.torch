"""Independent references for the optional real Tyler and column CG kernels."""

from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from nqs_torch._dispatch import use_gram_reductions
from nqs_torch.distributed import SampleParallel
from nqs_torch.gradient._amplitude import ColumnGram
from nqs_torch.objective import _marginal
from nqs_torch.optimizer._column_cg import column_cg_operators
from nqs_torch.optimizer._gram_solve import solve_column_gram
from tests._fixtures import required


def _population(k):
    # All unordered volume samples. Every row has a known exact inclusion probability.
    gen = torch.Generator().manual_seed(193 + k)
    f = torch.randn(k + 5, k, dtype=torch.float64, generator=gen)
    bases = torch.combinations(torch.arange(len(f)), k)
    prob = torch.linalg.det(f[bases]).square()
    mass = (prob / prob.sum()).repeat_interleave(k)
    inv = torch.linalg.inv(f.T @ f)
    leverage = ((f @ inv) * f).sum(1)
    reference = mass / leverage[bases.flatten()] * (inv.trace() / k)
    return f[bases.flatten()], mass, reference


@pytest.mark.gpu
def test_packed_tyler_inclusion_and_curvature(native_namespace):
    if native_namespace is None or not hasattr(native_namespace, "tyler_fit"):
        pytest.skip("requires the real Tyler kernel")
    fit = native_namespace.tyler_fit
    with torch.cuda.stream(torch.cuda.Stream()):
        for k in (2, 3, 4):
            f, mass, reference = _population(k)
            packed = torch.cat((f, mass[:, None]), 1).cuda()
            weights, (iterations, error) = fit(packed)
            assert 0 < iterations <= 64 and error <= 1e-11
            torch.testing.assert_close(weights.cpu(), reference, rtol=1e-9, atol=1e-16)
        eps = 2e-4
        rows = packed.new_tensor([[1, 0], [0, 1], [1, eps], [-eps, 1]])
        rows = rows / rows.norm(dim=1, keepdim=True) * rows.new_tensor([5, 1])
        mass = rows.new_full((len(rows), 1), 0.5)
        weights, status = fit(torch.cat((rows, mass), 1))
        assert status[0] > 0
        torch.testing.assert_close(weights, mass[:, 0] * (13 / 25), atol=0, rtol=2e-8)
        # Almost identical orthogonal frames fit exactly, but do not fix the scales reliably.
        for eps in (0.0, 1e-6):
            rows = packed.new_tensor([[1, 0, 0.5], [0, 1, 0.5], [1, eps, 0.5], [-eps, 1, 0.5]])
            assert fit(rows)[1][0] == 0
        for bad in (packed.float(), packed[:, :-1], packed[:0], packed.new_zeros(4, 6)):
            with pytest.raises(RuntimeError, match="Tyler"):
                fit(bad)


@pytest.mark.distributed
def test_tyler_uneven_partitions_and_missing_kernel(distributed_device, monkeypatch):
    from nqs_torch import _native

    p = SampleParallel(dist.group.WORLD)
    if distributed_device.type != "cuda" or p.size != 2:
        pytest.skip("requires two GPUs")
    f, mass, expected = _population(3)
    # Keep disjoint triples on both ranks so each local frame certifies the span.
    triples = torch.randperm(len(f) // 3, generator=torch.Generator().manual_seed(61))
    local = triples[:25] if not p.rank else triples[25:]
    part = (local[:, None] * 3 + torch.arange(3)).flatten()
    f, mass = f[part].to(distributed_device), mass[part].to(distributed_device)
    a = f.view(-1, 3, 3)
    args = (a, a, a.new_zeros(3), None, mass[::3], p)
    ids = torch.arange(len(f), device=f.device)[:, None] + 1000 * p.rank
    with patch.object(_marginal, "_newton_fit", wraps=_marginal._newton_fit) as general:
        quiet = _marginal.marginal_rows(*args)
    if use_gram_reductions(f.device) and _native.native_operator(f.device, "tyler_fit") is not None:
        assert not general.called
    truth = expected[part].sqrt()[:, None]
    torch.testing.assert_close(quiet[0].cpu(), f.cpu() * truth, rtol=1e-9, atol=1e-16)
    torch.testing.assert_close(quiet[2].cpu(), -truth.log().expand_as(f), rtol=1e-9, atol=1e-10)
    verbose = _marginal.marginal_rows(*args, diagnostic_rows=ids)
    for v, w in zip(quiet[:3], verbose[:3], strict=True):
        assert torch.equal(v, w)
    assert verbose[3]["marginal_tyler_curvature"] > 0
    if p.rank:
        monkeypatch.setattr(_native, "native_operator", lambda *_: None)
    with patch.object(_marginal, "_newton_fit", wraps=_marginal._newton_fit) as general:
        fallback = _marginal.marginal_rows(*args)
    assert general.called
    for v, w in zip(quiet[:3], fallback[:3], strict=True):
        torch.testing.assert_close(v, w, rtol=1e-9, atol=1e-10)


@pytest.mark.gpu
def test_column_pcg_recovers_known_shifted_solution_on_current_stream():
    gen = torch.Generator().manual_seed(43)
    with torch.cuda.stream(torch.cuda.Stream()):
        for k, n in ((3, 1536), (3, 1920), (4, 1024), (5, 1088)):

            def draw(*shape):
                return torch.randn(shape, dtype=torch.float64, generator=gen).cuda()

            a = draw(k, n, 12) / n**0.5
            b = a @ a.mT
            operators = column_cg_operators(b)
            if operators is None:
                pytest.skip("requires the Ada column CG kernel")
            kernel, _ = operators
            from nqs_torch._kernels.triton.linalg.gram import project_blocks_

            q = torch.linalg.qr(draw(n, k))[0]
            proj = torch.eye(n, dtype=b.dtype, device=b.device) - q @ q.T
            projected = b.clone()
            project_blocks_(projected, q)
            torch.testing.assert_close(projected, proj @ b @ proj, rtol=1e-11, atol=1e-14)
            torch.testing.assert_close(projected, projected.mT, rtol=0, atol=0)
            w = torch.eye(k, device=b.device) + 0.07 * draw(k, k)
            scale, shift = 0.5, 2e-4 if n == 1920 else 0.1
            gram = ColumnGram(b, w, scale, lambda: pytest.fail("unexpected dense fallback"))
            # Explicit mixed operator in sample-major order, including cross-column terms.
            exact = torch.einsum("hij,hp,hq->ipjq", b, w, w).reshape(n * k, n * k) * scale
            exact.diagonal().add_(shift)
            x = draw(n * k)
            rhs = exact @ x
            for alpha in (1e-170, 1e140):
                result = required(
                    solve_column_gram(gram, rhs * alpha, shift, 1e-8, max_steps=60, cg=operators)
                )
                assert 1 < result[3] <= 60
                torch.testing.assert_close(result[1] / alpha, x, atol=1e-10, rtol=1e-10)
            assert solve_column_gram(gram, rhs, shift, 1e-8, max_steps=1, cg=operators) is None
            # A partial last vector tile must see the same rho across consecutive launches.
            m = 160
            blocks = b[:, :m, :m].contiguous()
            basis = b.new_zeros((k, 1, m))
            ridge = torch.eye(k, device=b.device, dtype=b.dtype)
            state = b.new_zeros((7, k, m))
            state[1].copy_(draw(k, m))
            split = state.clone()
            kernel(blocks, basis, ridge, state, 3)
            for _ in range(3):
                kernel(blocks, basis, ridge, split, 1)
            torch.testing.assert_close(split[:3], state[:3], atol=0, rtol=0)
            state = b.new_zeros((7, k, n))
            for bad in (state.float(), state[:6], b[:, :7], state.mT):
                with pytest.raises(RuntimeError, match="column CG"):
                    kernel(b, a.mT.contiguous(), w, bad, 1)


@pytest.mark.distributed
def test_pooled_rows_keep_global_projected_moments(distributed_device):
    from nqs_torch.wavefunction import SpatialOrder

    class Packed(torch.nn.Module):
        def packed_spatial_order(self):
            return SpatialOrder()

    p = SampleParallel(dist.group.WORLD)
    x = torch.zeros(9, 31, dtype=torch.int64, device=distributed_device)
    x[:, [0, -1]] = x.new_tensor(
        [[3, 3], [1, 0], [0, 0], [3, 2], [1, 0], [0, 0], [3, 3], [1, 0], [3, 2]]
    )
    f = torch.stack((x[:, 0] + 1, x[:, -1] - 1), 1).double()
    h = torch.arange(18, device=x.device, dtype=torch.float64).reshape(2, 9).T
    gauge = h[:, :1] / 4
    scales = gauge.expand_as(h)
    phi = f * (-gauge).exp()
    # Duplicate physical rows have different noisy actions. Keep their linear projection.
    sl = slice(p.rank, None, p.size)
    rows, _, pr, hr = _marginal.coalesce_subspace_rows(
        x[sl], scales[sl], phi[sl], h[sl], p, Packed()
    )
    expected = x.unique(dim=0)
    start, count = p.partition(len(expected))
    assert torch.equal(rows, expected[start : start + count])
    torch.testing.assert_close(p.sum_(pr.T @ pr), phi.T @ phi, atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(p.sum_(pr.T @ hr), phi.T @ h, atol=1e-13, rtol=1e-13)
