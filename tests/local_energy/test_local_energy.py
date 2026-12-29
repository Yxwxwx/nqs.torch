"""Local-energy regression tests independent of molecular conventions."""

import numpy as np
import pytest
import torch

from nqs_torch import HamiltonianDriver, local_energy


def one_site(matrix):
    # Repeated cyclic factors do not identify a spin, molecule, or electron number.
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("Z3", "Z3", "U1")
    q = driver.Q(1, 2, 1)
    driver.initialize_system(1, target=q)
    driver.ghamil = driver.get_custom_hamiltonian(
        [[(q, len(matrix))]], [{"": np.eye(len(matrix)), "A": matrix}]
    )
    return driver.get_hamiltonian(driver.expr_builder().add_term("A", [0], 1).finalize())


def test_complex_rows_repeats_chunks_and_updated_model():
    matrix = np.array([[1.7, 2j, 0.1], [-2j, 0, -0.2], [0.1, -0.2, 1.5]])
    h = one_site(matrix)

    class Model(torch.nn.Module):
        psi: torch.Tensor
        output: torch.Tensor

        def __init__(self):
            super().__init__()
            self.register_buffer("psi", torch.tensor([0.4j, -0.2 + 0.6j, 1 - 0.1j]))
            self.register_buffer("output", torch.empty((2, 2), dtype=torch.complex128))

        def forward(self, x):
            assert x.shape[0] <= 2
            logs = self.psi[x[:, 0]].log()
            # Repeated forwards may overwrite the same view, as with CUDA graph replay.
            view = self.output[: len(x), 1]
            view.copy_(logs.conj())
            return view.conj()

    x = torch.tensor([[2], [0], [2], [1]])
    model = Model()
    for execution in ("torch", "auto"):
        psi = model.psi.numpy().astype(np.complex128)
        oracle = (matrix @ psi / psi)[x[:, 0]]
        model.psi = model.psi.to(torch.complex128)
        np.testing.assert_allclose(
            local_energy(h, model, x, execution=execution, chunk_size=2), oracle, atol=1e-12
        )
        model.psi[1] = model.psi.new_tensor(0.75 - 0.19j)
    assert model.training
    assert local_energy(h, model, x[:0]).shape == (0,)

    mixed_psi = torch.tensor([1.0, 2.0, -1j], dtype=torch.complex128)

    def mixed_model(states):
        logs = mixed_psi[states[:, 0]].log()
        return logs if logs.imag.any() else logs.real

    expected = (matrix @ mixed_psi.numpy() / mixed_psi.numpy())[x[:, 0]]
    np.testing.assert_allclose(local_energy(h, mixed_model, x, chunk_size=2), expected, atol=1e-12)


def test_nodes_and_large_but_representable_weighted_ratio():
    h = one_site(np.array([[0, 1e-100, 3], [1e-100, 0, 0], [3, 0, 0]]))
    values = torch.tensor([-750.0, 0.0, -torch.inf], dtype=torch.float64)

    def model(x):
        return values[x[:, 0]]

    expected = torch.tensor(750.0 + np.log(1e-100), dtype=torch.float64).exp()
    torch.testing.assert_close(
        local_energy(h, model, torch.tensor([[0]]))[0], expected, rtol=1e-13, atol=0
    )
    with pytest.raises(ValueError, match=r"rows \[1\]"):
        local_energy(h, model, torch.tensor([[0], [2], [1]]))


def test_pure_diagonal_with_complex_model():
    h = one_site(np.diag([1.1, -0.2]))

    def model(x):
        return x[:, 0].to(torch.complex128) * 2j

    torch.testing.assert_close(
        local_energy(h, model, torch.tensor([[1], [0], [1]])),
        torch.tensor([-0.2, 1.1, -0.2], dtype=torch.complex128),
    )


def test_memory_policy_keeps_explicit_caps_with_custom_complex_rows():
    from nqs_torch.memory import MemoryPolicy

    matrix = np.array([[1.5, 1j, -0.3], [-1j, -0.8, 0.2j], [-0.3, -0.2j, 0.4]])
    compiled = one_site(matrix)
    psi = torch.tensor([0.5 + 0.3j, 2j, -0.2 - 0.4j], dtype=torch.complex128)
    x = torch.tensor([[2], [0], [2], [1]])

    class Rows:
        dtype = compiled.dtype
        connections = staticmethod(compiled.connections)

    def model(x):
        assert len(x) <= 2
        return psi[x[:, 0]].log()

    with pytest.raises(ValueError, match="requires a MemoryPolicy"):
        local_energy(Rows(), model, x, chunk_size="auto")
    with pytest.raises(MemoryError):
        local_energy(Rows(), model, x, memory=MemoryPolicy(1))
    info = {}
    result = local_energy(
        Rows(),
        model,
        x,
        memory=MemoryPolicy(1 << 20),
        chunk_size=2,
        amplitude_cache_bytes=0,
        cache_info=info,
    )
    expected = (torch.from_numpy(matrix) @ psi / psi)[x[:, 0]]
    torch.testing.assert_close(result, expected, atol=1e-12, rtol=0)
    assert info["forward_chunk"] == 2 and info["cache_capacity_bytes"] == 0
    result = local_energy(
        compiled,
        model,
        x,
        memory=MemoryPolicy(1 << 20),
        chunk_size=2,
        amplitude_cache_bytes="auto",
        cache_info=info,
    )
    torch.testing.assert_close(result, expected, atol=1e-12, rtol=0)
    assert info["window_rows"] > info["row_chunk"]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_overridden_matrix_rows_reach_sampled_and_full_sum_estimators(device, monkeypatch):
    from nqs_torch.hamiltonian import Hamiltonian
    from nqs_torch.vqs import FullSumState

    base = one_site(np.diag([0.5, 1.5]))
    calls = []

    class Shifted(Hamiltonian):
        # Require execution to verify provider dispatch supplies it.
        def connections(self, x, *, execution):  # pyright: ignore[reportIncompatibleMethodOverride]
            calls.append(execution)
            rows = super().connections(x, execution=execution)
            return rows._replace(diagonal=rows.diagonal + 4)

    shifted = Shifted(base._definition, base._expression, base.space)
    original = base.connections

    def rows_only(x):
        rows = original(x)
        return rows._replace(diagonal=rows.diagonal + 4)

    setattr(base, "connections", rows_only)
    x = torch.tensor([[1], [0], [1]], device=device)

    class Uniform(torch.nn.Module):
        log_amplitude: torch.Tensor

        def forward(self, y):
            return self.log_amplitude.expand(len(y))

    model = Uniform()
    model.register_buffer("log_amplitude", torch.zeros((), dtype=torch.float64, device=device))
    expected = torch.tensor([5.5, 4.5, 5.5], dtype=torch.float64, device=device)
    for h in (base, shifted):
        with pytest.raises(TypeError, match="integer torch tensor"):
            local_energy(h, model, x.new_empty((0, 2)))
        for execution in ("torch", "auto"):
            for method, threshold in (("exact", 0), ("direct", 0), ("semistochastic", 0.25)):
                result = local_energy(
                    h, model, x, execution=execution, method=method, threshold=threshold
                )
                torch.testing.assert_close(result, expected)
            assert FullSumState(h.space, model, execution=execution).expect(
                h
            ).real.item() == pytest.approx(5)
        with pytest.raises(ValueError, match="direct connections are unavailable"):
            local_energy(h, model, x, method="direct", threshold=0.25)
    assert "torch" in calls and "auto" in calls

    def opaque_signature(_):
        raise ValueError("native binding has no Python signature")

    monkeypatch.setattr("nqs_torch.hamiltonian.signature", opaque_signature)
    assert FullSumState(base.space, model).expect(base).real.item() == pytest.approx(5)
    torch.testing.assert_close(local_energy(shifted, model, x, execution="torch"), expected)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_custom_neighbor_evaluator_through_custom_hamiltonian(device):
    matrix = np.array([[1.0, 2j, 0], [-2j, 0, 1], [0, 1, 2]])
    h = one_site(matrix)
    calls = []

    class Operator:
        dtype = h.dtype
        connections = staticmethod(h.connections)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.psi = torch.nn.Parameter(torch.tensor([0.5, 2.0, 0.25], dtype=torch.float64))

        def forward(self, x):
            return self.psi[x[:, 0]].log()

        def prepare_neighbors(self, x, *, n_neighbors):
            calls.append((len(x), n_neighbors))
            centers = self(x)

            def evaluate(parent, y):
                assert len(y) <= 2
                # Parent indices still address the same centers across edge chunks.
                return centers[parent] + (self.psi[y[:, 0]] / self.psi[x[parent, 0]]).log()

            return centers, evaluate

    model = Model().to(device)
    x = torch.tensor([[2], [1], [0], [1]], device=device)
    for _ in range(2):
        psi = model.psi.detach().cpu().numpy()
        expected = (matrix @ psi / psi)[x[:, 0].cpu()]
        np.testing.assert_allclose(
            local_energy(Operator(), model, x, chunk_size=2).cpu(), expected, atol=1e-14
        )
        with torch.no_grad():
            model.psi[1] *= 0.5
    assert calls == [(2, 3)] * 4
    local_energy(h, model, x, chunk_size=2, execution="torch")
    assert len(calls) == 4


def test_nnbf_partial_cancellation_and_node():
    from nqs_torch.hilbert import Q, Space
    from nqs_torch.models import NNBF

    basis = [Q(n, groups=("U1Fermi",)) for n in (0, 1)]
    space = Space([basis] * 2, sector={0: 1})
    base = np.array([[[1.0], [1.0]], [[-(1 - 1e-8)], [1.0]]])
    model = NNBF(space, hidden_sizes=(), n_determinants=2)
    assert model.backflow is not None
    with torch.no_grad():
        model.orbitals.copy_(torch.from_numpy(base))
        model.backflow.weight.zero_()
        model.backflow.bias.zero_()
    x = torch.eye(2, dtype=torch.int64)
    with torch.no_grad():
        psi = model(x).exp()
    torch.testing.assert_close(
        psi[0] / psi[1],
        torch.tensor((1 + base[1, 0, 0]) / 2, dtype=psi.dtype),
        rtol=1e-9,
        atol=1e-15,
    )
    with torch.no_grad():
        model.orbitals[1, 0, 0] = -1
        assert model(x)[0].real == -torch.inf


@pytest.mark.gpu
def test_padded_cuda_exchange_and_signed_model():
    from nqs_torch.estimator import LocalEnergyEstimator
    from nqs_torch.memory import MemoryPolicy
    from nqs_torch.sampler import SampleBatch
    from nqs_torch.vqs import MCState

    d = HamiltonianDriver()
    d.set_symmetry_groups("U1")
    d.initialize_system(12, target=d.Q(0))
    plus = np.array([[0.0, 0.0], [1.0, 0.0]])
    basis = [[(d.Q(-1), 1), (d.Q(1), 1)]] * 12
    ops = {"": np.eye(2), "P": plus, "M": plus.T, "Z": np.diag([-1.0, 1.0])}
    d.ghamil = d.get_custom_hamiltonian(basis, [ops] * 12)
    edge = [k for i in range(11) for k in (i, i + 1)]
    builder = d.expr_builder().add_const(0.123456789)
    builder.add_term("PM", edge, 0.5).add_term("MP", edge, 0.5).add_term("ZZ", edge, 0.25)
    h = d.get_hamiltonian(builder.finalize())
    x = h.index.unrank(torch.tensor([0, 390, 459, 390, 650])).cuda()
    chunk_size = 8
    output = torch.empty((256, 2), dtype=torch.complex128, device=x.device)

    def model(x):
        total = (x * torch.arange(x.shape[1], device=x.device)).sum(1)
        logs = torch.complex(
            total.to(torch.float64) * 0.1, (total % 3 == 0).to(torch.float64) * torch.pi
        )
        view = output[: len(x), 1]
        view.copy_(logs.conj())
        return view.conj()

    expected = local_energy(h, model, x, execution="torch", chunk_size=chunk_size)
    torch.testing.assert_close(
        local_energy(h, model, x, chunk_size=chunk_size),
        expected,
        rtol=1e-12,
        atol=1e-12,
    )
    torch.testing.assert_close(
        local_energy(h, model, x.repeat((27, 1)), chunk_size=256),
        expected.repeat(27),
        rtol=1e-12,
        atol=1e-12,
    )
    state = MCState(model, None, device=x.device, memory=MemoryPolicy(64 << 20))
    estimator = LocalEnergyEstimator(chunk_size=8, amplitude_cache_bytes="auto")
    got = state.estimate(h, samples=SampleBatch(x.repeat((27, 1))), estimator=estimator)
    torch.testing.assert_close(got.values, expected.repeat(27), rtol=1e-12, atol=1e-12)

    def chunked_model(states):
        assert len(states) <= 64
        return model(states)

    torch.testing.assert_close(
        local_energy(h, chunked_model, x.repeat((59, 1)), chunk_size=64),
        expected.repeat(59),
        rtol=1e-12,
        atol=1e-12,
    )

    def nodal_model(states):
        logs = model(states)
        match = (states == x[1]).all(dim=1)
        return torch.complex(torch.where(match, -torch.inf, logs.real), logs.imag)

    with pytest.raises(ValueError, match=r"rows \[1, 3\]"):
        local_energy(h, nodal_model, x, chunk_size=chunk_size)

    d = HamiltonianDriver()
    d.initialize_system(32)
    flip = np.fliplr(np.eye(2))
    rotation = np.array([[0.0, -1.0], [1.0, 0.0]])
    ops = {"": np.eye(2), "X": flip, "A": rotation, "Z": np.diag([1.0, -1.0])}
    d.ghamil = d.get_custom_hamiltonian([[(d.Q(), 2)]] * 32, [ops] * 32)
    builder = d.expr_builder().add_const(0.375).add_term("X", [0, 31], -0.75)
    builder.add_term("AA", [1, 31], 0.25).add_term("ZZ", [0, 31], 0.5)
    h = d.get_hamiltonian(builder.finalize())
    x = (torch.arange(16, device="cuda")[:, None] >> torch.arange(32, device="cuda")) & 1
    x[1::2, -1] = 1
    packed = h._packed_rows(x, "auto", padded=True)
    assert packed is not None and packed[1].row_offsets is None
    assert h._packed_rows(x, "auto") is None
    old_rows = h.connections(x, execution="torch")
    for value, expected in zip(h.connections(x), old_rows, strict=True):
        torch.testing.assert_close(value, expected, atol=0, rtol=0)
    expected = local_energy(h, model, x, execution="torch", chunk_size=256)
    torch.testing.assert_close(
        local_energy(h, model, x, chunk_size=256), expected, rtol=1e-12, atol=1e-12
    )


@pytest.mark.gpu
def test_cuda_packed_unique_on_current_stream(native_namespace):
    from nqs_torch._dispatch import use_native_unique
    from nqs_torch._kernels.native.cuda.local_energy.unique import try_unique_codes
    from nqs_torch.hamiltonian._packed import unpack
    from nqs_torch.local_energy._values import _distinct_packed_states

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for dtype in (torch.int32, torch.int64):
            info = torch.iinfo(dtype)
            boundary = torch.tensor([info.min, -1, 0, 1, info.max], device="cuda", dtype=dtype)
            words = torch.cat(
                (torch.arange(8193, device="cuda", dtype=dtype), boundary.repeat(1024))
            )
            words = words.repeat_interleave(2)[::2]
            result = try_unique_codes(words)
            if native_namespace is not None:
                if use_native_unique(words.device):
                    assert result is not None
                else:
                    assert result is None
                    distinct, mapping = native_namespace.packed_unique(words)
                    torch.testing.assert_close(distinct[mapping], words, rtol=0, atol=0)
                    torch.testing.assert_close(distinct.sort().values, torch.unique(words))
            unique, inverse = torch.unique(words, return_inverse=True) if result is None else result
            torch.testing.assert_close(unique[inverse], words, rtol=0, atol=0)
            torch.testing.assert_close(unique.sort().values, torch.unique(words), rtol=0, atol=0)
            for bits in (1, 2):
                sites = info.bits // bits
                states, inverse = _distinct_packed_states(
                    words[:513], words[513:], sites, bits, True
                )
                torch.testing.assert_close(states[inverse], unpack(words, sites, bits))
                assert len(states) == len(unique)
    stream.synchronize()


@pytest.mark.gpu
def test_cuda_batched_lu_on_current_stream(monkeypatch, native_namespace):
    from nqs_torch._dispatch import graph_kernels
    from nqs_torch.linalg import slogdet as auto_slogdet

    if native_namespace is None:
        pytest.skip("requires an installed native family or explicitly built CUDA library")
    factor = native_namespace.batched_lu_
    generator = torch.Generator().manual_seed(11)
    a = torch.randn((4, 3, 48, 48), dtype=torch.float64, generator=generator)
    a[0, 0, :, -1] = 0
    expected_sign, expected_log = torch.linalg.slogdet(a)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        matrix = a.mT.contiguous().cuda().mT
        pivots, info = factor(matrix)
        diagonal = matrix.diagonal(dim1=-2, dim2=-1)
        swaps = (pivots != torch.arange(1, 49, device="cuda")).sum(-1)
        sign = diagonal.sign().prod(-1) * (1 - 2 * (swaps & 1))
        logabs = diagonal.abs().log().sum(-1)
        torch.testing.assert_close(sign.cpu(), expected_sign, rtol=0, atol=0)
        torch.testing.assert_close(logabs.cpu(), expected_log, rtol=1e-12, atol=1e-12)
        assert info[0, 0].item() == 48 and torch.count_nonzero(info).item() == 1
        with pytest.raises(RuntimeError, match="column-major"):
            factor(matrix.contiguous())
        if torch.cuda.get_device_capability() == (7, 0):
            small = torch.randn((128, 10, 10), dtype=torch.float64, generator=generator)
            small[0, :, -1] = 0
            expected = torch.linalg.slogdet(small)
            small = small.cuda()
            graph = torch.cuda.CUDAGraph()
            lu = native_namespace.cublas_lu
            calls = []

            def observe(matrix):
                calls.append(torch.cuda.current_stream())
                return lu(matrix)

            with monkeypatch.context() as patch:
                patch.setattr(native_namespace, "cublas_lu", observe)
                with graph_kernels():
                    auto_slogdet(small)
                    with torch.cuda.graph(graph, stream=stream):
                        captured = auto_slogdet(small)
                graph.replay()
                torch.testing.assert_close(tuple(v.cpu() for v in captured), tuple(expected))
                auto_slogdet(small)
            assert calls == [stream, stream]
        empty_pivots, empty_info = factor(matrix[:0])
        assert empty_pivots.shape == (0, 3, 48) and empty_info.shape == (0, 3)
        slogdet = native_namespace.warp_slogdet
        for n in (33, 48, 50, 64):
            a = torch.randn((7, n, n), dtype=torch.float64, generator=generator)
            a[1, :, -1] = 0
            a[2] = torch.eye(n, dtype=a.dtype)
            a[2, 0, 0], a[2, 1, 1] = -1e-310, 1e308
            a[3, 0, 0] = float("nan")
            matrices = a.mT.contiguous().cuda().mT
            magnitude, sign = slogdet(matrices).unbind(-1)
            good = [0, 1, 4, 5, 6]
            expected_sign, expected_log = torch.linalg.slogdet(a[good])
            torch.testing.assert_close(sign[good].cpu(), expected_sign, atol=0, rtol=0)
            torch.testing.assert_close(magnitude[good].cpu(), expected_log, atol=1e-11, rtol=1e-11)
            assert sign[2].item() == -1.0
            assert magnitude[2].item() == pytest.approx(np.log(1e-310) + np.log(1e308), abs=1e-12)
            assert magnitude[3].isnan().item()
            torch.testing.assert_close(matrices.cpu(), a, equal_nan=True, atol=0, rtol=0)
            assert slogdet(matrices[:0]).shape == (0, 2)
            with pytest.raises(RuntimeError, match="requires matrix order"):
                slogdet(matrices[:1, :1, :1])
        for n in (1, 16, 32, 33, 48, 55, 64):
            a = torch.randn((6, n, n), dtype=torch.complex128, generator=generator)
            a[0, :, 0] = 0
            a[1, 0, 0] = torch.nan
            a[2] = torch.eye(n, dtype=a.dtype)
            a[2, 0, 0] = a.new_tensor(complex(1e-312, -1e-311))
            matrices = a.mT.contiguous().cuda().mT
            magnitude, phase = slogdet(matrices).unbind(-1)
            expected_phase, expected_log = torch.linalg.slogdet(a[3:])
            torch.testing.assert_close(phase[3:].cpu(), expected_phase, rtol=1e-10, atol=1e-10)
            torch.testing.assert_close(
                magnitude[3:].real.cpu(), expected_log, rtol=1e-11, atol=1e-11
            )
            assert magnitude[0].real.item() == -np.inf and phase[0].item() == 0
            assert magnitude[1].real.isnan().item()
            assert magnitude[2].real.item() == pytest.approx(np.log(abs(a[2, 0, 0].item())))
            phase_ref = np.exp(1j * np.angle(a[2, 0, 0].item()))
            assert abs(phase[2].item() - phase_ref) < 1e-11
            torch.testing.assert_close(matrices.cpu(), a, equal_nan=True, atol=0, rtol=0)
            assert slogdet(matrices[:0]).shape == (0, 2)
        if torch.cuda.get_device_capability() == (7, 0):
            calls = []

            def invoke(matrix):
                calls.append(matrix.data_ptr())
                return slogdet(matrix)

            monkeypatch.setattr(native_namespace, "warp_slogdet", invoke)
            a = torch.randn((256, 33, 33), dtype=torch.float64, generator=generator).cuda()
            b = torch.randn((2049, 3, 3), dtype=torch.complex128, generator=generator).cuda()
            for matrix in (a[:31], a[:32], a, a.mT, a[:, 1:, 1:], b[:256], b, b[:256].conj()):
                expected = torch.linalg.slogdet(matrix)
                actual = auto_slogdet(matrix)
                torch.testing.assert_close(actual.sign, expected.sign, rtol=0, atol=1e-10)
                torch.testing.assert_close(actual.logabsdet, expected.logabsdet, atol=1e-10, rtol=0)
            assert calls == [a.data_ptr()] * 4 + [b.data_ptr()] * 2
        elif torch.cuda.get_device_capability() in {(8, 0), (8, 9)}:
            calls = []
            lu = native_namespace.cublas_lu

            def observe(matrix):
                calls.append(torch.cuda.current_stream(matrix.device))
                return lu(matrix)

            monkeypatch.setattr(native_namespace, "cublas_lu", observe)
            a = torch.randn(160, 16, 16, dtype=torch.float64, generator=generator)
            a[0, :, 0] = 0
            a[1] = torch.eye(16)
            a[1, 0, 0], a[1, 1, 1] = -1e-310, 1e308
            gpu = a.cuda()
            for host, matrix in (
                (a, gpu),
                (a.mT, gpu.mT),
                (a[:127], gpu[:127]),
                (a[2:, ::2, ::2], gpu[2:, ::2, ::2]),
            ):
                expected = torch.linalg.slogdet(host[2:] if host.shape[-1] == 16 else host)
                phase, logabs = auto_slogdet(matrix)
                if host.shape[-1] == 16:
                    assert phase[0].item() == 0 and logabs[0].item() == -np.inf
                    if len(host) >= 128:
                        assert phase[1].item() == -1
                        assert logabs[1].item() == pytest.approx(np.log(1e-310) + np.log(1e308))
                    phase, logabs = phase[2:], logabs[2:]
                torch.testing.assert_close((phase.cpu(), logabs.cpu()), tuple(expected))
            assert calls == [stream, stream]
    stream.synchronize()


@pytest.mark.gpu
def test_panel_slogdet_layout_singular_pivots_and_dispatch(monkeypatch, native_namespace):
    from nqs_torch._dispatch import use_panel_slogdet
    from nqs_torch.linalg import slogdet

    panel = getattr(native_namespace, "panel_slogdet", None)
    if panel is None:
        pytest.skip("requires the native panel operator")
    calls = []

    def observe(matrix):
        calls.append(torch.cuda.current_stream())
        return panel(matrix)

    monkeypatch.setattr(native_namespace, "panel_slogdet", observe)
    stream = torch.cuda.Stream()
    rng = torch.Generator().manual_seed(81)
    with torch.cuda.stream(stream):
        for order in (65, 80, 96, 127, 128):
            host = torch.randn((2, 64, order, order), generator=rng, dtype=torch.float64)
            host[0, 0, :, 0] = 0
            host[0, 1, 0] *= 1e-95
            host[0, 2, :, 1] += host[0, 2, :, 2] * 1e4
            matrix = host.cuda()
            expected = torch.linalg.slogdet(host)
            logs, signs = panel(matrix.mT).unbind(-1)
            torch.testing.assert_close(
                (signs.cpu(), logs.cpu()), tuple(expected), atol=1e-9, rtol=1e-10
            )
            for layout in (matrix, matrix.mT.contiguous().mT):
                count = len(calls)
                qualified = use_panel_slogdet(layout)
                reference = expected if qualified else torch.linalg.slogdet(layout)
                actual = slogdet(layout)
                torch.testing.assert_close(
                    tuple(x.cpu() for x in actual),
                    tuple(x.cpu() for x in reference),
                    atol=1e-9,
                    rtol=1e-10,
                    equal_nan=not qualified,
                )
                assert len(calls) == count + int(qualified)
                torch.testing.assert_close(layout.cpu(), host, atol=0, rtol=0)
    assert all(call == stream for call in calls)


@pytest.mark.gpu
def test_ada_complex128_large_slogdet_dispatch(monkeypatch, native_namespace):
    from nqs_torch.linalg import slogdet

    if native_namespace is None or torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("requires native Ada operators")
    lu = native_namespace.cublas_lu
    calls = []

    def observe(matrix):
        calls.append(matrix.shape)
        return lu(matrix)

    monkeypatch.setattr(native_namespace, "cublas_lu", observe)
    rng = torch.Generator().manual_seed(134)
    for order in (65, 96, 128):
        host = torch.randn((128, order, order), dtype=torch.complex128, generator=rng)
        host[0, :, 0] = 0
        host[1, 0] *= 1e-85
        matrix = host.cuda()
        expected = torch.linalg.slogdet(host[1:])
        for layout in (matrix, matrix.mT.contiguous().mT):
            actual = slogdet(layout)
            assert actual.sign[0] == 0 and actual.logabsdet[0].isneginf()
            torch.testing.assert_close(
                tuple(t[1:].cpu() for t in actual), tuple(expected), atol=1e-9, rtol=1e-9
            )
        assert calls[-2:] == [matrix.shape] * 2
    assert len(calls) == 6


@pytest.mark.gpu
def test_complex_slogdet_preserves_inputs_stream_and_differentiation(monkeypatch, native_namespace):
    from nqs_torch.linalg import slogdet

    if native_namespace is None or torch.cuda.get_device_capability() != (7, 0):
        pytest.skip("requires the Volta native operators")
    op = native_namespace.cublas_lu
    calls = []

    def observe(matrix):
        calls.append(torch.cuda.current_stream())
        return op(matrix)

    monkeypatch.setattr(native_namespace, "cublas_lu", observe)
    stream = torch.cuda.Stream()
    preference = torch.backends.cuda.preferred_linalg_library()
    with torch.cuda.stream(stream):
        gen = torch.Generator().manual_seed(189)
        orig = torch.randn((2, 9, 68, 68), generator=gen, dtype=torch.complex128)
        orig[0, 0, :, 0] = 0
        for host in (orig, orig.mT, orig[..., ::2, ::2]):
            a = host.cuda()
            expected = torch.linalg.slogdet(host)
            phase, logabs = slogdet(a)
            torch.testing.assert_close((phase.cpu(), logabs.cpu()), tuple(expected))
            torch.testing.assert_close(a.cpu(), host, rtol=0, atol=0)
        # A column with subnormal components is nonzero. The row exchange
        # flips its phase even when the vendor pivot score underflows.
        small = torch.eye(36, dtype=torch.complex128)
        small[:2, :2] = torch.tensor(
            [[0, complex(1e-311, -1e-311)], [1, 2]], dtype=torch.complex128
        )
        phase, logabs = slogdet(small.cuda())
        torch.testing.assert_close(
            phase.cpu(), torch.tensor((-1 + 1j) / np.sqrt(2), dtype=phase.dtype)
        )
        torch.testing.assert_close(
            logabs.cpu(), torch.tensor(np.log(1e-311) + np.log(2) / 2, dtype=logabs.dtype)
        )
        assert calls == [stream] * 4
        a = orig[1].cuda()
        direction = torch.ones_like(a)
        jvp = torch.func.jvp
        expected = jvp(torch.linalg.slogdet, (a,), (direction,))
        torch.testing.assert_close(jvp(slogdet, (a,), (direction,)), expected)
        torch.testing.assert_close(torch.func.vmap(slogdet)(a), torch.linalg.slogdet(a))
        assert len(calls) == 4
        # Inductor inspects registered operator schemas, including this namespace.
        monkeypatch.undo()
        compiled = torch.compile(slogdet, fullgraph=True)
        torch.testing.assert_close(compiled(a), torch.linalg.slogdet(a))
        for shape in ((0, 36, 36), (2, 0, 0), (3, 1, 1)):
            a = torch.ones(shape, dtype=torch.complex128, device="cuda")
            torch.testing.assert_close(slogdet(a), torch.linalg.slogdet(a))
        with pytest.raises(RuntimeError):
            slogdet(orig.cuda()[..., :-1])
    assert torch.backends.cuda.preferred_linalg_library() == preference


@pytest.mark.gpu
def test_cuda_bounded_signed_ratio_and_scaled_fallback():
    from cmath import exp
    from math import log, pi

    from nqs_torch._kernels.triton.local_energy.reduce import reduce_rows

    diagonal = torch.tensor([2.0, -0.25, -0.125], device="cuda", dtype=torch.float64)
    offsets = torch.tensor([0, 3, 5, 6], device="cuda")
    values = diagonal.new_tensor([3.0, 1.0, 0.0, 0.3, -0.7, 1e-300])
    phases = [0, 0, -750, 0.001 + pi * 1j, -float("inf"), 0.3j, 0.25j, 0.5j, 0]
    logs = torch.tensor(phases, device="cuda", dtype=torch.complex128)
    result, status = reduce_rows(diagonal, offsets, values, logs, None, 3)
    expected = result.new_tensor(
        [
            2 - 3 * exp(0.001).real,
            -0.25 + 0.3 * exp(0.25j) - 0.7 * exp(0.5j),
            -0.125 + exp(750 + log(1e-300)).real,
        ]
    )
    torch.testing.assert_close(result, expected, rtol=1e-12, atol=1e-12)
    assert status.tolist() == [0, 0, 0]


@pytest.mark.gpu
def test_cuda_long_rows_with_empty_tiles_and_nodes():
    from math import exp, log

    from nqs_torch._kernels.triton.local_energy.reduce import reduce_rows

    device = "cuda"
    n = 4100
    diagonal = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.25], device=device, dtype=torch.float64)
    offsets = torch.tensor([0, n, n + 2, n + 3, n + 3, n + 3], device=device)
    weights = torch.ones(n + 3, device=device, dtype=torch.float64)
    logs = torch.zeros(5 + n + 3, device=device, dtype=torch.complex128)
    logs[2:4] = -torch.inf
    logs[5 : 5 + n] = -750
    logs[-3] = logs.new_tensor(0.4 + 0.25j)
    logs[-2] = -torch.inf
    logs[-1] = torch.inf

    values, status = reduce_rows(diagonal, offsets, weights, logs, None, 9315)
    assert status.tolist() == [0, 0, 2, 1, 0]
    assert values[0].real.item() == exp(-750 + log(n)) > 0
    assert values[0].imag.item() == 0
    torch.testing.assert_close(values[1], 1 + logs[-3].exp(), atol=1e-13, rtol=1e-13)
    assert values[4].item() == 0.25
