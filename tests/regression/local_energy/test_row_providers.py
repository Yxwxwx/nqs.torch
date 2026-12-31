"""Exercise ordinary, registered and packed Hamiltonian rows with the same Ansatz."""

import pytest
import torch

from nqs_torch import local_energy
from nqs_torch.hamiltonian import (
    Connections,
    PackedConnections,
    PackedRows,
    PaddedConnections,
    PreparedRows,
    prepare_rows,
)
from nqs_torch.local_energy import apply_operator

devices = pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])


class Operator:
    dtype = torch.float64

    def __init__(self):
        self.calls = []

    def connections(self, x):
        self.calls.append("connections")
        diagonal, offsets, codes, weights = self.row_data(x)
        return Connections(diagonal, offsets, (codes ^ 1)[:, None], weights)

    @staticmethod
    def row_data(x):
        codes = x[:, 0]
        diagonal = codes.to(torch.float64) * 0.4
        offsets = torch.arange(len(codes) + 1, device=x.device)
        weights = torch.where(codes < 2, -0.5, 0.3).to(torch.float64)
        return diagonal, offsets, codes, weights


@devices
def test_custom_connections_use_the_shared_compact_reduction(device, monkeypatch):
    if device == "cpu":
        from nqs_torch.local_energy import _reduction as reduction

        name = "_reduce_cpu"
    else:
        pytest.importorskip("triton")
        from nqs_torch._kernels.triton.local_energy import reduce as reduction

        name = "reduce_rows"
    fast = getattr(reduction, name)
    calls = []

    def record(*args, **kwargs):
        calls.append(kwargs["validate"])
        return fast(*args, **kwargs)

    monkeypatch.setattr(reduction, name, record)
    h = Operator()
    x = torch.tensor([[2], [0], [1], [0], [3]], device=device)
    logpsi = torch.tensor([0.2j, 0.1 + 0.4j, -0.4j, 0.3], device=device, dtype=torch.complex128)

    def model(y):
        return logpsi[y[:, 0]]

    diag, _, c, w = h.row_data(x)
    expected = diag + w * (logpsi[c ^ 1] - logpsi[c]).exp()
    torch.testing.assert_close(local_energy(h, model, x, chunk_size=2), expected)
    assert calls == [True, True, True]
    torch.testing.assert_close(local_energy(h, model, x, execution="torch"), expected)
    assert calls == [True, True, True]


@pytest.mark.distributed
@torch.no_grad()
def test_automatic_ordered_values_keep_caps_and_restore_all_rows(distributed_device):
    from nqs_torch._backend import nvidia_arch
    from nqs_torch.estimator import LocalEnergyEstimator
    from nqs_torch.local_energy._values import _evaluate_packed
    from nqs_torch.memory import MemoryPolicy, _inference_workspace
    from nqs_torch.vqs import MCState
    from nqs_torch.wavefunction import SpatialOrder

    device = distributed_device
    arch = nvidia_arch(device)
    if arch not in {(7, 0), (8, 9)}:
        pytest.skip("ordered spatial tiles")
    pytest.importorskip("triton")
    seen = []

    class Model(torch.nn.Module):
        def packed_spatial_order(self):
            return SpatialOrder()

        def forward(self, x):
            return 0.125 * x.sum(1).to(torch.float64)

        def shared_log_values(self, x, *, cache):
            keys, inverse = cache[SpatialOrder]
            charge = ((x & 1) + (x >> 1)) << (2 * torch.arange(x.size(1), device=x.device))
            assert torch.equal(keys[inverse].long(), charge.sum(1))
            seen.append(len(x))
            return self(x)

    model = Model()
    x = torch.tensor([[0], [3], [2]], device=device)
    h = Operator()
    ref = local_energy(h, model, x, execution="torch")
    state = MCState(model, None, n_samples=len(x), device=device)
    state._plan_memory(h)
    default = LocalEnergyEstimator()
    for estimator, limit in ((default, "auto"), (LocalEnergyEstimator(chunk_size=4096), 4096)):
        prepared = state._estimator_with_memory(estimator, [])
        assert prepared.chunk_size == limit
        torch.testing.assert_close(prepared(h, model, x), ref, atol=1e-13, rtol=1e-13)
    state.chunk_size = 128
    assert state._estimator_with_memory(default, []).chunk_size == 4096
    torch.testing.assert_close(default(h, model, x), ref, atol=1e-13, rtol=1e-13)
    for chunk, tune, cap in (
        ("auto", True, 32768 if arch == (8, 9) else 24576),
        (13, True, 13),
        ("auto", False, 4096),
    ):
        assert isinstance(chunk, int) or chunk == "auto"
        info = {}
        y = local_energy(
            h,
            model,
            x,
            chunk_size=chunk,
            memory=MemoryPolicy(128 << 20, tune=tune),
            cache_info=info,
        )
        torch.testing.assert_close(y, ref, atol=1e-13, rtol=1e-13)
        assert info["forward_chunk"] == cap
    codes = torch.arange(8465, dtype=torch.int32, device=device)
    codes = torch.cat((codes, codes[:19]))
    with _inference_workspace(256 << 20):
        logs, inverse = _evaluate_packed(
            model, codes[:17], codes[17:], 12, 2, 1024, decode_limit=160103, graph=object()
        )
    rows = (codes[:, None].long() >> (2 * torch.arange(12, device=device))) & 3
    assert seen == [1024] * 8 + [273]
    assert torch.equal(logs[inverse], model(rows))


@devices
def test_registered_packed_rows_and_portable_fallback(device):
    class External(Operator):
        pass

    @prepare_rows.register(External)
    def adapter(h, *, device, execution):
        assert execution == "auto"
        h.calls.append("prepare")

        def evaluate(x):
            assert x.device == device
            h.calls.append("packed")
            diagonal, offsets, codes, weights = h.row_data(x)
            return PackedRows(codes, PackedConnections(diagonal, offsets, codes ^ 1, weights), 2)

        return PreparedRows(evaluate, capacity=1)

    x = torch.tensor([[2], [2], [0], [1], [3]], device=device)
    h = External()

    def model(y):
        return y[:, 0] * torch.tensor(0.2j, device=device, dtype=torch.complex128)

    expected = local_energy(h, model, x, execution="torch", chunk_size=2)
    assert h.calls == ["connections"] * 3
    for method in ("exact", "semistochastic"):
        h.calls.clear()
        torch.testing.assert_close(
            local_energy(h, model, x, chunk_size=2, method=method, threshold=0.7, n_draws=8),
            expected,
        )
        assert h.calls == ["prepare", "packed", "packed", "packed"]

    h.calls.clear()
    with torch.no_grad():
        psi = model(x).exp()
        torch.testing.assert_close(apply_operator(h, model, x, chunk_size=2), expected * psi)
        rngs = [torch.Generator(device=device).manual_seed(401) for _ in range(2)]
        for execution, rng in zip(("auto", "torch"), rngs, strict=True):
            result = apply_operator(
                h,
                model,
                x,
                chunk_size=2,
                method="semistochastic",
                threshold=0.7,
                n_draws=8,
                generator=rng,
                execution=execution,
            )
            torch.testing.assert_close(result, expected * psi)
        assert torch.equal(rngs[0].get_state(), rngs[1].get_state())
    assert "packed" in h.calls and "connections" in h.calls


@pytest.mark.distributed
@torch.no_grad()
def test_packed_action_uses_configuration_device(distributed_device):
    device = distributed_device
    if device.type != "cuda" or torch.cuda.device_count() < 2:
        pytest.skip("requires two visible CUDA devices")

    class External(Operator):
        def prepare_rows(self, *, device, execution):
            assert torch.cuda.current_device() == device.index

            def evaluate(x):
                diagonal, offsets, codes, weights = self.row_data(x)
                return PackedRows(
                    codes, PackedConnections(diagonal, offsets, codes ^ 1, weights), 2
                )

            return PreparedRows(evaluate, capacity=1)

    x = (torch.arange(1200, device=device) % 4)[:, None]
    h = External()

    def model(y):
        return y[:, 0].double() * (0.25 - 0.2j)

    psi = model(x).exp()
    ref = local_energy(h, model, x, execution="torch")
    other = (device.index + 1) % torch.cuda.device_count()
    with torch.cuda.device(other):
        local = local_energy(h, model, x)
        assert torch.cuda.current_device() == other
        action = apply_operator(h, model, x)
        assert torch.cuda.current_device() == other
    torch.testing.assert_close(local, ref)
    torch.testing.assert_close(action, ref * psi)


@devices
def test_prepared_row_capacity_and_offsets_are_checked(device):
    if device == "cuda":
        pytest.importorskip("triton")

    class Custom(Operator):
        def __init__(self, bad_offsets):
            self.bad_offsets = bad_offsets

        def prepare_rows(self, *, execution, device):
            def evaluate(x):
                diagonal, offsets, codes, weights = self.row_data(x)
                if self.bad_offsets:
                    offsets[0] = -1
                    return Connections(diagonal, offsets, (codes ^ 1)[:, None], weights)
                targets = torch.stack((codes ^ 1, codes ^ 2), dim=1).reshape(-1, 1)
                return Connections(diagonal, 2 * offsets, targets, weights.repeat_interleave(2))

            return PreparedRows(evaluate, capacity=1)

    x = torch.tensor([[0], [1], [2]], device=device)

    def model(y):
        return y[:, 0].to(torch.float64)

    with pytest.raises(ValueError, match="capacity"):
        local_energy(Custom(False), model, x)
    with pytest.raises(ValueError, match="offsets"):
        local_energy(Custom(True), model, x)


@devices
def test_external_offsets_and_dtypes_are_checked_before_sampling(device):
    class External(Operator):
        bad_offsets = True
        row_capacity = 1

        def connections(self, x):
            rows = super().connections(x)
            if self.bad_offsets:
                rows.row_offsets[0] = -1
                return rows
            return rows._replace(values=1j * rows.values)

    x = torch.tensor([[0], [1], [2]], device=device)
    h = External()

    def model(y):
        return y[:, 0].double()

    for method in ("exact", "semistochastic"):
        h.bad_offsets = True
        with pytest.raises(ValueError, match="offsets"):
            local_energy(
                h,
                model,
                x,
                method=method,
                execution="torch",
                threshold=0.2 if method == "semistochastic" else 0,
            )
        h.bad_offsets = False
        with pytest.raises(TypeError, match="complex"):
            local_energy(h, model, x, method=method)


@pytest.mark.distributed
@torch.no_grad()
def test_replicated_packed_rows_preserve_phases_and_agree_on_fallback(
    distributed_device, monkeypatch
):
    from nqs_torch._precision.failure import before_collective, coordination_scope
    from nqs_torch.distributed import SampleParallel
    from nqs_torch.local_energy import _polar
    from nqs_torch.local_energy._polar import shared_polar_rows
    from nqs_torch.memory import _inference_workspace
    from nqs_torch.wavefunction import SpatialOrder, packed_spatial_order

    device = distributed_device
    parallel = SampleParallel(torch.distributed.group.WORLD)
    if (
        parallel.size != 2
        or device.type != "cuda"
        or torch.cuda.get_device_capability(device) not in {(7, 0), (8, 9)}
    ):
        pytest.skip("requires two Volta or Ada devices")
    pytest.importorskip("triton")

    class External(torch.nn.Module):
        real_amplitudes = True
        n_states = 2
        fail = False

        def forward(self, x):
            if self.fail:
                raise MemoryError("forward")
            delta = (x == 1).sum(1) - (x == 2).sum(1)
            sign = torch.where((x == 3).sum(1) % 2 == 1, delta.sign(), 1)
            y = torch.stack((sign, -sign * (1 + (x != 0).sum(1))), dim=1)
            phase = 0 if self.real_amplitudes else 0.75 * (x == 3).sum(1, keepdim=True)
            return y.to(torch.complex128).log() + 1j * phase

    parity: int | None = 0

    @packed_spatial_order.register(External)
    def order(model):
        return SpatialOrder(flip_parity=parity)

    family = External()
    codes = torch.arange(131107 + 243 * parallel.rank, device=device, dtype=torch.int32)
    x = ((codes[:, None] >> (2 * torch.arange(10, device=device))) & 3).long()
    expected = family(x).exp().real

    def evaluate(share):
        return share(family, codes, 8192, (10, 2))

    def run(fn=evaluate, budget=1 << 29):
        with coordination_scope(parallel, device), _inference_workspace(budget):
            return before_collective(shared_polar_rows, fn, parallel, device)

    assert run(budget=1 if parallel.rank == 0 else 1 << 29) is None
    assert run(evaluate if parallel.rank else lambda share: None) is None

    def fail_before_request(share):
        raise RuntimeError("bad local rows")

    with pytest.raises(RuntimeError, match="bad local rows|failed on another rank"):
        run(evaluate if parallel.rank else fail_before_request)
    family.fail = parallel.rank == 0
    with pytest.raises(MemoryError):
        run()
    family.fail = False
    unit, scale = run()
    torch.testing.assert_close(unit * scale.exp(), expected, atol=1e-13, rtol=1e-13)
    assert (unit == 0).any() and (unit < 0).any()
    family.real_amplitudes = False
    unit, scale = run()
    torch.testing.assert_close(unit * scale.exp(), family(x).exp(), atol=1e-13, rtol=1e-13)
    family.real_amplitudes = True

    # Each rank can still order locally when a joint exchange would exceed its limit.
    budgets, sizes = [], []
    ordered = _polar._ordered_polar

    def record(family, keys, chunk, packed, budget):
        budgets.append(budget)
        sizes.append(len(keys))
        return ordered(family, keys, chunk, packed, budget)

    monkeypatch.setattr(_polar, "_ordered_polar", record)
    for per_key in (256, 384):
        with _inference_workspace(per_key * len(codes)):
            unit, scale = _polar._packed_polar(family, codes, 8192, (10, 2))
        torch.testing.assert_close(unit * scale.exp(), expected, atol=1e-13, rtol=1e-13)
    assert len(budgets) == 1
    assert 160 * len(codes) < budgets[0] < 384 * len(codes)

    if torch.cuda.get_device_capability(device) == (8, 9):
        # With no spin reversal, pool duplicates across ranks but keep each spin partner.
        parity = None if parallel.rank else 0
        assert run() is None
        parity = None
        unit, scale = run()
        torch.testing.assert_close(unit * scale.exp(), expected, atol=1e-13, rtol=1e-13)
        assert sum(parallel.row_counts(sizes[-1], device)) == 131107 + 243


@pytest.mark.distributed
@torch.no_grad()
def test_signed_polar_tiles_recover_only_nonfinite_batches(distributed_device):
    from nqs_torch._precision.failure import NumericalValueError
    from nqs_torch.local_energy._polar import _eval_family_polar_no_grad

    device = distributed_device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) not in {(7, 0), (8, 9)}:
        pytest.skip("requires Volta or Ada")
    pytest.importorskip("triton")
    gen = torch.Generator(device=device).manual_seed(101)
    rows = torch.arange(2053, device=device).reshape(-1, 1)
    logs = torch.randn((len(rows), 3), device=device, generator=gen, dtype=torch.complex128)
    logs.imag[::13] *= 1e28
    logs[8, 1] = logs.new_tensor(complex(-torch.inf, torch.inf))
    logs[1427, 0] = logs.new_tensor(complex(0, torch.inf))
    logs[-1, 2] = logs.new_tensor(complex(-torch.inf, 0))

    class Signed:
        n_states = 3
        real_amplitudes = True

        def __call__(self, x):
            return logs[x[:, 0]]

        def amplitude(self, x, *, log_scale):
            assert len(x) == 1024 and x[0, 0].item() == 1024 and log_scale == 0
            return torch.full((len(x), 3), -2.0, device=device, dtype=torch.float64)

    model = Signed()
    expected = _eval_family_polar_no_grad(model, rows, 1024)
    unit, scale = _eval_family_polar_no_grad(model, rows, 1024, reader=model)
    torch.testing.assert_close((unit, scale), expected, atol=2e-15, rtol=2e-15)
    assert unit[8, 1] == 0 and scale[-1, 2] == 0
    logs[1932, 0] = logs.new_tensor(complex(-torch.inf, torch.nan))
    with pytest.raises(NumericalValueError, match="NaN log amplitudes"):
        _eval_family_polar_no_grad(model, rows, 1024, reader=model)


@devices
@pytest.mark.parametrize("padded", [False, True])
@torch.no_grad()
def test_word_major_edges_share_exact_sampling_and_sector_paths(device, padded):
    from nqs_torch import Q, exact
    from nqs_torch.hilbert import Space, pack_configurations

    class Field:
        dtype = torch.complex128

        def __init__(self, sites, bits):
            self.bits = bits
            edge = (Q(),) * (1 << bits)
            self.space = Space([edge, *([(Q(),)] * (sites - 2)), edge])

        def connections(self, x):
            changes = x.new_zeros((3, x.shape[1]))
            changes[0, 0] = changes[2, 0] = 1
            changes[1, -1] = changes[2, -1] = 1
            targets = (x[:, None] ^ changes).flatten(0, 1)
            diagonal = x[:, 0].double() / 8
            values = torch.tensor([0.8j, -0.15, 0.25], dtype=self.dtype, device=x.device).repeat(
                len(x), 1
            )
            values[:, 0] *= 1 - 2 * (x[:, 0] & 1)
            offsets = 3 * torch.arange(len(x) + 1, device=x.device)
            return Connections(diagonal, offsets, targets, values.flatten())

        def prepare_rows(self, *, device, execution):
            def rows(x):
                diagonal, offsets, targets, values = self.connections(x)
                centers = pack_configurations(self.space, x).mT
                keys = pack_configurations(self.space, targets).mT
                if padded:
                    codes = torch.nn.functional.pad(
                        keys.unflatten(-1, (len(x), 3)), (0, 1), value=-1
                    )
                    weights = torch.nn.functional.pad(values.view(len(x), 3), (0, 1))
                    rows = PaddedConnections(diagonal, codes, weights)
                else:
                    rows = PackedConnections(diagonal, offsets, keys, values)
                return PackedRows(centers, rows, self.bits)

            return PreparedRows(rows, capacity=4 if padded else 3)

    def model(x):
        return 0.2 * x[:, 0].double() + 0.35j * x[:, -1].double()

    for sites, bits in ((70, 1), (37, 2)):
        h = Field(sites, bits)
        size = 1 << (2 * bits)
        x = h.space.index.unrank(torch.arange(size, device=device))
        diag, _, y, val = h.connections(x)
        matrix = diag.to(h.dtype).diag()
        matrix.scatter_(1, h.space.index.rank(y).reshape(size, 3), val.reshape(size, 3))
        expected = matrix @ model(x).exp()
        torch.testing.assert_close(local_energy(h, model, x), expected / model(x).exp())
        torch.testing.assert_close(apply_operator(h, model, x, chunk_size=2), expected)
        if bits == 1:
            for representation in ("csr", "matrix_free"):
                got = exact.diagonalize(h, device=device, representation=representation)
                torch.testing.assert_close(
                    got.eigenvalues[0].to(matrix.device),
                    torch.linalg.eigvalsh(matrix)[0],
                    atol=1e-11,
                    rtol=0,
                )
        for estimate in (local_energy, apply_operator):
            generators = [torch.Generator(device=device).manual_seed(215) for _ in range(2)]
            outputs = [
                estimate(
                    h,
                    model,
                    x,
                    method="semistochastic",
                    n_draws=53,
                    threshold=0.4,
                    chunk_size=3,
                    execution=mode,
                    generator=gen,
                )
                for mode, gen in zip(("auto", "torch"), generators, strict=True)
            ]
            torch.testing.assert_close(*outputs, atol=2e-13, rtol=2e-13)
            assert torch.equal(generators[0].get_state(), generators[1].get_state())


@devices
def test_padded_targets_are_masked_before_inference(device):
    class Padded(Operator):
        width = 3

        def prepare_rows(self, *, device, execution):
            def evaluate(x):
                diagonal, _, codes, weights = self.row_data(x)
                values = weights.new_zeros(len(x), self.width)
                targets = codes.new_full(values.shape, -1)
                if self.width:
                    values[:, 1] = weights
                    targets[:, 1] = codes ^ 1
                return PackedRows(codes, PaddedConnections(diagonal, targets.flatten(), values), 2)

            return PreparedRows(evaluate, capacity=3)

    op = Padded()
    x = torch.tensor([[0], [1], [1], [0]], device=device)
    angles = torch.tensor([0.31, -0.25], device=device, dtype=torch.float64)

    # -1 unpacked as two-bit sites would be out of range.
    def model(rows):
        return angles[rows[:, 0]]

    reference = local_energy(op, model, x, execution="torch")
    torch.testing.assert_close(local_energy(op, model, x), reference)
    with torch.enable_grad():
        torch.testing.assert_close(apply_operator(op, model, x), reference * model(x).exp())
    op.width = 0
    torch.testing.assert_close(local_energy(op, model, x), op.row_data(x)[0])
    op.width = 4
    with pytest.raises(ValueError, match="capacity"):
        local_energy(op, model, x)


@pytest.mark.gpu
@torch.no_grad()
def test_large_packed_polar_action_preserves_movable_nodes(monkeypatch):
    pytest.importorskip("triton")
    if torch.cuda.get_device_capability() not in {(7, 0), (8, 9)}:
        pytest.skip("Volta or Ada FP64 polar rows")
    from nqs_torch._kernels.triton.local_energy import reduce

    # Each row sees all 256 assignments of its low eight bits exactly once.
    bits = torch.arange(9, device="cuda")
    flips = torch.arange(1, 257, device="cuda")
    x = (torch.arange(512, device="cuda")[:, None] >> bits) & 1

    class DenseBlock:
        dtype = torch.float64

        def prepare_rows(self, *, device, execution):
            def evaluate(batch):
                keys = (batch << bits).sum(1)
                diag = torch.full((len(batch),), -0.25, device=device, dtype=self.dtype)
                values = diag.new_full((len(batch), len(flips)), 1 / 256)
                rows = PaddedConnections(diag, keys[:, None] ^ flips, values)
                return PackedRows(keys, rows, 1)

            return PreparedRows(evaluate, capacity=len(flips))

    class Columns:
        n_states = 3

        def __call__(self, y):
            return torch.stack((torch.ones_like(y[:, 0]), y[:, 0] + 1, y[:, 1]), 1).double().log()

    seen = []
    original = reduce.indexed_polar_rows

    def record(*args):
        result = original(*args)
        seen.append(result is not None)
        return result

    monkeypatch.setattr(reduce, "indexed_polar_rows", record)
    family = Columns()
    expected = x.new_tensor([1, 1.5, 0.5], dtype=torch.float64) - 0.25 * family(x).exp()
    actual = apply_operator(DenseBlock(), family, x)
    torch.testing.assert_close(actual, expected, atol=1e-13, rtol=1e-13)
    assert seen == [True]
