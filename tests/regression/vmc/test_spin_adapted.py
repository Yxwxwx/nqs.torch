"""Spatial factors and spin-adapted solver and checkpoint parity."""

import numpy as np
import pytest
import torch
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch.checkpoint import load_checkpoint, load_model_state, save_checkpoint
from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import VMC
from nqs_torch.gradient._log_derivatives import LogDerivatives, flatten
from nqs_torch.hamiltonian._rows import Connections
from nqs_torch.hilbert import Space
from nqs_torch.models import SpinAdaptedNNBF, StateCollection
from nqs_torch.models.spin import Couple, Spin, SpinExpansion, prepare_spin_expansion
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import MetropolisSampler, SampleBatch
from nqs_torch.vqs import MCState
from nqs_torch.vqs._mc_state import MonteCarloEstimate
from tests._fixtures import required
from tests._fixtures.dense import _independent_spin_square
from tests._fixtures.spin import _sector, _sz


def test_spatial_factors_match_independent_log_derivatives():
    torch.manual_seed(904)
    space = _sz(4, 4, 0)
    x = _sector(space)[[1, 2, 3, 2, 7]]

    class Encode(nn.Module):
        def forward(self, occupations):
            return 2 * (occupations.double() - 1)

    centered = nn.Sequential(
        Encode(),
        nn.Sequential(
            nn.Linear(4, 5, dtype=torch.float64, bias=False),
            nn.SiLU(),
            nn.Linear(5, 32, dtype=torch.float64),
            nn.Unflatten(-1, (2, 4, 4)),
        ),
    )
    object.__setattr__(centered, "real_orbitals", True)
    object.__setattr__(centered, "rowwise_occupations", True)
    for backbone in (None, centered):
        model = SpinAdaptedNNBF(
            space,
            two_s=0,
            backbone=backbone,
            hidden_sizes=(5,),
            n_orbital_sets=2,
            determinant_chunk_size=1,
        )
        layout = model.log_derivative_factors()
        assert layout is not None
        deriv = LogDerivatives(model, x, chunk_size=3)
        blocks = deriv.factors(layout, retain_products=False)
        assert blocks is not None
        columns = []
        for a, delta, bias in blocks:
            if a.shape[1]:
                columns.append((delta[:, :, None] * a[:, None, :]).flatten(1))
            if bias:
                columns.append(delta)
        expected = torch.stack(
            [
                flatten(torch.autograd.grad(model(row[None]).real.sum(), tuple(model.parameters())))
                for row in x
            ]
        )
        assert torch.isfinite(expected).all()
        torch.testing.assert_close(torch.cat(columns, dim=1), expected, rtol=2e-11, atol=2e-11)
        weights = torch.arange(1, len(x) + 1, dtype=torch.float64)
        weights /= weights.sum()
        energy = torch.linspace(-1, 1, len(x), dtype=torch.float64)
        estimate = MonteCarloEstimate(SampleBatch(x), energy, weights, weights @ energy)
        solved = MinSR(0.1)._direction_with_force(
            model, estimate, chunk_size=3, parallel=SampleParallel()
        )
        assert solved is not None
        jac = expected - weights @ expected
        force = 2 * jac.T @ (weights * (energy - weights @ energy))
        metric = jac.T @ (weights[:, None] * jac)
        metric.diagonal().add_(0.1)
        torch.testing.assert_close(solved[1], force, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(
            solved[0].direction, torch.linalg.solve(metric, force), atol=1e-9, rtol=1e-9
        )
        assert model.backbone is not None
        with model.backbone.register_forward_hook(lambda *args: None):
            assert model.log_derivative_factors() is None
        next(model.parameters()).requires_grad_(False)
        assert model.log_derivative_factors() is None


def test_sa_minsr_and_hdf5_restart_without_fitting(tmp_path, monkeypatch):
    torch.manual_seed(5)
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(2, target=driver.Q(2, 0))
    H = driver.get_qc_hamiltonian(h1e=np.array([[0.0, -1.0], [-1.0, 0.0]]), g2e=np.zeros((2,) * 4))
    plan = prepare_spin_expansion(2, two_s=0, two_sz=0, decomposition="projected_cp", spin_rank=2)

    def vmc(expansion):
        model = SpinAdaptedNNBF(
            H.space,
            two_s=0,
            hidden_sizes=(2,),
            decomposition="projected_cp",
            spin_expansion=expansion,
        )
        sampler = MetropolisSampler(H.space, n_chains=4, n_discard=2)
        state = MCState(model, sampler, n_samples=16, seed=1)
        return VMC(
            H,
            state=state,
            optimizer=torch.optim.Adam(model.parameters(), lr=0.01),
            preconditioner=MinSR(diag_shift=0.01),
        )

    original = vmc(plan)
    residual = original.step().solver_residual
    assert residual is not None and residual < 1e-8
    path = tmp_path / "sa.chk"
    save_checkpoint(original, path, fingerprint=plan.fingerprint)
    monkeypatch.setattr(
        "nqs_torch.models.spin.projected_cp", lambda *args: pytest.fail("unexpected refit")
    )
    restored = vmc(SpinExpansion.from_state_dict(load_model_state(path)))
    load_checkpoint(restored, path, fingerprint=plan.fingerprint)
    assert restored.iteration == 1
    assert restored.step().energy == original.step().energy
    x = _sector(H.space)
    torch.testing.assert_close(restored.state.model(x), original.state.model(x))


@pytest.mark.distributed
def test_singlet_quadrature(distributed_device):
    from math import comb, sqrt

    dev = distributed_device
    for n in (1, 2, 3, 4, 5, 6, 11, 19):
        plan = prepare_spin_expansion(2 * n, two_s=0, two_sz=0, decomposition="singlet_quadrature")
        assert len(plan.coefficients) == n // 2 + 1
        # One representative string for each beta count of the left block.
        i = torch.arange(2 * n, device=dev)
        b = i[None, :] < torch.arange(n + 1, device=dev)[:, None]
        spin = torch.cat((b[:, :n], ~b[:, :n]), 1)
        values = plan.factors.to(dev)[:, i, spin.long()].prod(-1)
        ref = torch.tensor(
            [(-1) ** k / (sqrt(n + 1) * comb(n, k)) for k in range(n + 1)],
            device=dev,
            dtype=torch.float64,
        )
        torch.testing.assert_close(plan.coefficients.to(dev) @ values, ref, rtol=1e-12, atol=0)
        with pytest.raises(MemoryError):
            prepare_spin_expansion(
                2 * n, memory_budget_bytes=1, two_s=0, two_sz=0, decomposition="singlet_quadrature"
            )
    with pytest.raises(ValueError, match="singlet"):
        prepare_spin_expansion(6, two_s=2, two_sz=0, decomposition="singlet_quadrature")
    torch.manual_seed(159)
    for rep in ("electron", "hole"):
        space = _sz(8, 6 if rep == "electron" else 10, 0)
        a = SpinAdaptedNNBF(
            space, two_s=0, hidden_sizes=(10,), n_orbital_sets=2, representation=rep
        ).to(dev)
        b = SpinAdaptedNNBF(
            space,
            decomposition="singlet_quadrature",
            two_s=0,
            hidden_sizes=(10,),
            n_orbital_sets=2,
            representation=rep,
        ).to(dev)
        assert a.backbone is not None and b.backbone is not None
        b.backbone.load_state_dict(a.backbone.state_dict())
        x = space.index.unrank(torch.arange(121, device=dev))

        def run(m):
            values = m.amplitude(x)
            return values, torch.autograd.grad(values.real.sum(), tuple(m.parameters()))

        torch.testing.assert_close(run(a), run(b), rtol=1e-9, atol=1e-12)
        with torch.no_grad():
            torch.testing.assert_close(a.amplitude(x), b.amplitude(x), rtol=1e-9, atol=1e-12)


@pytest.mark.distributed
@pytest.mark.parametrize("estimator", ["tuple", "marginal"])
def test_born_sample_gram(distributed_device, monkeypatch, estimator):
    import torch.distributed as dist

    from nqs_torch.gradient._amplitude import ColumnGram
    from nqs_torch.objective import NES, _affine_gram
    from nqs_torch.optimizer import solve_natural_gradient
    from nqs_torch.sampler import NESMetropolis, TupleBatch
    from nqs_torch.vqs import MultiState
    from nqs_torch.wavefunction import state_columns

    device = distributed_device
    parallel = SampleParallel(dist.group.WORLD)
    space = _sz(3, 2, 0)

    class Potential:
        dtype = torch.float64
        space: Space

        def connections(self, x, *, execution="auto"):
            return Connections(
                x[:, 0].double(), x.new_zeros(len(x) + 1), x[:0], x.new_empty(0, dtype=self.dtype)
            )

    op = Potential()
    op.space = space

    class ExternalFamily(StateCollection):
        enabled = True

    @state_columns.register(ExternalFamily)
    def columns(model):
        return model.states if model.enabled else None

    torch.manual_seed(23)
    for k in (2, 3):
        heads = [
            SpinAdaptedNNBF(
                space,
                two_s=0,
                hidden_sizes=(4 + i,),
                n_orbital_sets=2,
                decomposition="singlet_quadrature",
            ).to(device)
            for i in range(k)
        ]
        family = StateCollection(heads) if k == 2 else ExternalFamily(heads)
        state = MultiState(
            space,
            model=family,
            sampling=NESMetropolis(mode="born"),
            n_samples=80,
            parallel=parallel,
            chunk_size=8,
        )
        x = space.index.unrank(torch.arange(9, device=device))
        combos = torch.combinations(torch.arange(len(x), device=device), r=k)
        masses = torch.linalg.det(family.amplitude(x).detach()[combos]).square()
        take = (masses > masses.max() * 1e-20).nonzero().flatten()
        take = take[parallel.rank :: parallel.size]
        state.set_fixed_batch(TupleBatch(x[combos[take]], masses[take].log(), weights=masses[take]))
        obj = NES(born_estimator=estimator, energy_reduction="mean")
        ev = obj.evaluate(op, state, need_tangent=True)
        t = ev.tangent
        assert t is not None and t.replicated_gram_fn is not None
        prepare = getattr(t.replicated_gram_fn, "prepare")
        xlocal = t.design_matrix()
        counts = parallel.row_counts(len(xlocal), device)
        width = xlocal.shape[1]
        design = parallel.gather_vector(xlocal.flatten(), [c * width for c in counts]).reshape(
            -1, width
        )
        assert t.replicated_gram_fn(counts, 1) is None
        monkeypatch.setattr(_affine_gram, "use_column_gram", lambda *a: k == 3)
        g = t.replicated_gram_fn(counts, 1 << 28)
        torch.testing.assert_close(g, design @ design.T, atol=1e-10, rtol=1e-10)
        gram, lift = prepare(counts, 1 << 28)
        structured = estimator == "marginal" and k == 3
        assert isinstance(gram, ColumnGram) == structured
        if structured:
            dense_bytes = 24 * sum(counts) ** 2
            blocks_bytes = 8 * k * (sum(counts) // k) ** 2
            limited = prepare(counts, dense_bytes + blocks_bytes - 1)
            assert limited is None or isinstance(limited[0], torch.Tensor)
        v = torch.linspace(-1, 2, sum(counts), dtype=torch.float64, device=device)
        torch.testing.assert_close(lift(v), design.T @ v, atol=1e-10, rtol=1e-10)
        with monkeypatch.context() as patch:
            patch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: parallel.rank == 0)
            assert prepare(counts, 1 << 28)[1] is None
        if isinstance(family, ExternalFamily):
            with monkeypatch.context() as patch:
                patch.setattr(family, "enabled", parallel.rank != 0)
                assert prepare(counts, 1 << 28) is None
        ref = torch.linalg.solve(
            design.T @ design + 0.02 * torch.eye(width, dtype=torch.float64, device=device),
            ev.force,
        )
        monkeypatch.setattr(t, "design_matrix", lambda: pytest.fail("full Jacobian materialized"))
        monkeypatch.setattr(t, "adjoint_euclidean", lambda _: pytest.fail("redundant VJP"))
        for solver in ("cholesky", "auto"):
            sol = solve_natural_gradient(
                MinSR(diag_shift=0.02, solver=solver, verify_blocked_residual=True),
                force=ev.force,
                target=ev.target,
                tangent=t,
                parallel=parallel,
            )
            torch.testing.assert_close(sol.direction, ref, atol=1e-9, rtol=1e-9)

        if device.type == "cuda":
            from nqs_torch.objective import _nes_born, _nes_subspace

            class ExternalModule(torch.nn.Module):
                real_amplitudes = amplitude_supports_matrix_scale = True
                n_states = k

                def __init__(self, family):
                    super().__init__()
                    self.family = family

                def forward(self, x):
                    return self.family(x)

                def amplitude(self, x, *, log_scale):
                    return self.family.amplitude(x, log_scale=log_scale)

            @state_columns.register(ExternalModule)
            def independent(model):
                return state_columns(model.family)

            single = MultiState(
                space,
                model=ExternalModule(family) if k == 3 else family,
                sampling=NESMetropolis(mode="born"),
                n_samples=80,
                parallel=parallel,
                chunk_size=512,
            )
            assert isinstance(ev.measure, TupleBatch)
            single.set_fixed_batch(ev.measure)
            limited = MinSR(diag_shift=0.02, memory_budget_bytes=2 << 20)
            tight = required(
                single.plan_memory(op, objective=obj, preconditioner=limited, need_tangent=True)
            )
            assert isinstance(limited.memory_budget_bytes, int)
            assert tight["factor_workspace_bytes"] <= limited.memory_budget_bytes
            solver = MinSR(diag_shift=0.02)
            plan = single.plan_memory(op, objective=obj, preconditioner=solver, need_tangent=True)
            assert plan is not None
            assert 0 < plan["factor_workspace_bytes"] <= plan["local_solver_budget_bytes"]
            with monkeypatch.context() as patch:
                patch.setattr(
                    _nes_subspace if estimator == "marginal" else _nes_born,
                    "parameter_vjp_from_output",
                    lambda *args: pytest.fail("redundant VJP"),
                )
                shared = obj.evaluate(op, single, need_tangent=True)
                torch.testing.assert_close(shared.force, ev.force, atol=1e-10, rtol=1e-10)
                factors = _affine_gram.amplitude_derivative_factors

                def no_recompute(model):
                    return required(factors(model))._replace(
                        evaluate=lambda *a, **kw: pytest.fail("repacked")
                    )

                patch.setattr(_affine_gram, "amplitude_derivative_factors", no_recompute)
                fast = solve_natural_gradient(
                    solver,
                    force=shared.force,
                    target=shared.target,
                    tangent=shared.tangent,
                    parallel=parallel,
                )
                torch.testing.assert_close(fast.direction, ref, atol=1e-9, rtol=1e-9)
            plan["factor_workspace_bytes"] = 1
            with monkeypatch.context() as patch:
                patch.setattr(_affine_gram, "amplitude_derivative_factors", no_recompute)
                slow = obj.evaluate(op, single, need_tangent=True)
                torch.testing.assert_close(slow.force, ev.force, atol=1e-10, rtol=1e-10)


@pytest.mark.distributed
def test_spin_quadrature_fock_phase_gradient_and_checkpoint(distributed_device):
    torch.manual_seed(392)
    for ne, m in ((6, 2), (8, 2), (8, 0)):
        space = _sz(7, ne, m)
        x = _sector(space).to(distributed_device)
        tree = Couple(Spin(3), Spin(3), 2) if m else None

        def model(method, plan=None):
            return SpinAdaptedNNBF(
                space,
                two_s=2,
                two_sz=m,
                spin_tree=tree,
                decomposition=method,
                hidden_sizes=(12,),
                n_orbital_sets=2,
                spin_expansion=plan,
            ).to(distributed_device)

        fast = model("spin_quadrature")
        reference = model("fourier")
        assert fast.backbone is not None and reference.backbone is not None
        reference.backbone.load_state_dict(fast.backbone.state_dict())
        assert fast.n_spin_terms == 2 and fast.two_sz_effective == (m if ne == 6 else -m)
        assert fast.spin_loss < 1e-24

        def run(net):
            y = net.amplitude(x).real
            return y, torch.autograd.grad(y.sum(), tuple(net.parameters()))

        result = run(fast)
        torch.testing.assert_close(result, run(reference), rtol=1e-9, atol=1e-12)
        state_vector = result[0].detach().cpu().numpy()
        residual = _independent_spin_square(x.cpu(), 7) @ state_vector - 2 * state_vector
        assert np.linalg.norm(residual) < 2e-11 * np.linalg.norm(state_vector)
        state = fast.state_dict()
        loaded = model("spin_quadrature", SpinExpansion.from_state_dict(state))
        loaded.load_state_dict(state)
        with torch.no_grad():
            torch.testing.assert_close(loaded.amplitude(x), result[0], rtol=1e-9, atol=1e-12)


@pytest.mark.distributed
def test_spin_forbidden_rows_have_exact_zero_amplitude_and_derivatives(distributed_device):
    from nqs_torch.gradient._amplitude import RealParameterLayout, parameter_jvp_functional

    torch.manual_seed(6151)
    for ne, s, m, method in (
        (4, 2, 0, "fourier"),
        (8, 4, 0, "spin_quadrature"),
        (8, 4, 2, "real_interpolation"),
        (3, 3, 1, "spin_quadrature"),
    ):
        space = _sz(6, ne, m)
        rows = _sector(space).to(distributed_device)
        forbidden = ((rows == 1) | (rows == 2)).sum(1) < s
        assert forbidden.any() and (~forbidden).any()
        if (ne, s, m) == (8, 4, 0):
            assert forbidden.sum() == 135
        model = SpinAdaptedNNBF(
            space, two_s=s, decomposition=method, hidden_sizes=(8,), n_orbital_sets=2
        ).to(distributed_device)
        x = rows[forbidden]
        log = model(x)
        assert log.real.isneginf().all() and (log.imag == 0).all()
        scales = torch.full((len(x),), -1500.0, device=x.device)
        a = model.amplitude(x, log_scale=scales)
        assert (a == 0).all()
        layout = RealParameterLayout(model)
        v = torch.randn(layout.n_parameters, device=x.device, dtype=torch.float64)

        def amplitude(mod: nn.Module) -> torch.Tensor:
            assert isinstance(mod, SpinAdaptedNNBF)
            return mod.amplitude(x)

        tangent = parameter_jvp_functional(amplitude, layout, v)
        assert (tangent == 0).all()
        for out in (a, log):
            grads = torch.autograd.grad(out.real.sum(), tuple(model.parameters()))
            assert all((g == 0).all() for g in grads)
        with torch.no_grad():
            # Trigger both scan and packed-key paths with a mixture of live and absent rows.
            amp = model.amplitude(rows)
            assert (amp[~forbidden] != 0).any()
            repeat = 1 + 1024 // len(rows)
            tiled = rows.repeat(repeat, 1)
            mask = forbidden.repeat(repeat)
            scaled = model.amplitude(tiled, log_scale=mask.double() * -1500.0)
            assert (scaled[mask] == 0).all()
            assert model(tiled)[mask].real.isneginf().all()
            torch.testing.assert_close(scaled, amp.repeat(repeat), atol=1e-12, rtol=1e-9)


@pytest.mark.distributed
@torch.no_grad()
def test_spin_filter_keeps_order_and_row_scales(distributed_device, monkeypatch):
    from nqs_torch.models import spin_adapted_nnbf as sa

    device = distributed_device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (8, 9):
        pytest.skip("Ada spin support compaction")
    torch.manual_seed(355)
    model = SpinAdaptedNNBF(
        _sz(12, 8, 0),
        two_s=8,
        hidden_sizes=(48,),
        n_orbital_sets=2,
        decomposition="spin_quadrature",
    ).to(device)
    x = torch.tensor(
        [
            [3, 3, 3, 3] + [0] * 8,
            [1, 2] * 4 + [0] * 4,
            [2, 1, 1, 2, 1, 2, 1, 2] + [0] * 4,
            [0] * 4 + [2, 1] * 4,
        ],
        device=device,
    )
    invalid = torch.tensor([True, False, False, False], device=device)
    scale = torch.tensor([-1500.0, -12.0, 0.0, 8.0], dtype=torch.float64, device=device)
    expected = model.amplitude(x, log_scale=scale)
    calls = []
    evaluate = sa.spatial_forward

    def trace(net, rows, *args, **kwargs):
        calls.append(rows)
        return evaluate(net, rows, *args, **kwargs)

    monkeypatch.setattr(sa, "spatial_forward", trace)
    rows = x.repeat(4096, 1)
    values = model.amplitude(rows, log_scale=scale.repeat(4096))
    torch.testing.assert_close(values, expected.repeat(4096), atol=1e-11, rtol=1e-10)
    assert (values[invalid.repeat(4096)] == 0).all()
    assert calls and all(((a == 1).sum(1) >= 8).all() for a in calls)
    calls.clear()
    logs = model(x[:1].expand(len(rows), -1))
    assert logs.real.isneginf().all() and (logs.imag == 0).all()
    assert sum(map(len, calls)) == 1
