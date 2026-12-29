"""Spin, Fock signs and derivatives against finite-space references."""

from itertools import combinations

import numpy as np
import pytest
import torch
from torch import nn
from torch.func import functional_call, jacrev, vmap

from nqs_torch import HamiltonianDriver
from nqs_torch.checkpoint import load_checkpoint, load_model_state, save_checkpoint
from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import VMC
from nqs_torch.gradient._log_derivatives import LogDerivatives, flatten
from nqs_torch.hamiltonian._rows import Connections
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import SpinAdaptedNNBF, StateCollection
from nqs_torch.models.spin import Couple, Spin, SpinExpansion, prepare_spin_expansion
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import MetropolisSampler, SampleBatch
from nqs_torch.vqs import MCState
from nqs_torch.vqs._mc_state import MonteCarloEstimate

from . import required
from ._spin import _sector, _Spatial, _sz


def _spin_tensor(plan):
    slots = plan.tree.slots
    beta = (slots - plan.two_sz) // 2
    strings = []
    for positions in combinations(range(slots), beta):
        strings.append(tuple(int(j in positions) for j in range(slots)))
    factor = plan.factors.numpy()
    result = [
        plan.coefficients.numpy() @ factor[:, range(slots), string].prod(1) for string in strings
    ]
    return dict(zip(strings, result, strict=True))


def _fermionic_step(bits, mode, create):
    if bool(bits & (1 << mode)) == create:
        return None
    sign = (-1) ** ((bits & ((1 << mode) - 1)).bit_count())
    return bits ^ (1 << mode), sign


def _ladder(x, sites, up):
    result = {}
    for orbital in sites:
        alpha, beta = 2 * orbital, 2 * orbital + 1
        annihilate, create = (beta, alpha) if up else (alpha, beta)
        first = _fermionic_step(x, annihilate, False)
        if first is not None:
            second = _fermionic_step(first[0], create, True)
            if second is not None:
                result[second[0]] = first[1] * second[1]
    return result


def _spin_square(x, sites):
    bits = [sum(n << (2 * j) for j, n in enumerate(row)) for row in x.tolist()]
    position = {row: i for i, row in enumerate(bits)}
    mat = np.zeros((len(x), len(x)))
    for i, (row, value) in enumerate(zip(x.tolist(), bits, strict=True)):
        mz = sum((n & 1) - (n >> 1) for j, n in enumerate(row) if j in sites) / 2
        mat[i, i] = mz**2
        for up in (True, False):
            for mid, a in _ladder(value, sites, up).items():
                for out, b in _ladder(mid, sites, not up).items():
                    mat[position[out], i] += 0.5 * a * b
    return mat


def _spin_residual(x, value, two_s):
    value = value.detach().cpu().numpy()
    operator = _spin_square(x.cpu(), range(x.shape[1]))
    return np.linalg.norm(
        operator @ value - (two_s / 2) * (two_s / 2 + 1) * value
    ) / np.linalg.norm(value)


def test_fourier_reconstructs_singlet_and_intermediate_spin():
    singlet = prepare_spin_expansion(2, two_s=0, two_sz=0)
    small = _spin_tensor(singlet)
    np.testing.assert_allclose([small[0, 1], small[1, 0]], np.array([1, -1]) / np.sqrt(2))
    left = Couple(Spin(1), Spin(1), 0)
    tree = Couple(left, Spin(2), 2)
    plan = prepare_spin_expansion(4, two_s=2, two_sz=0, spin_tree=tree)
    dense = _spin_tensor(plan)
    x = torch.tensor([tuple(1 + s for s in string) for string in dense])
    value = np.array(list(dense.values()))
    np.testing.assert_allclose(np.linalg.norm(value), 1, atol=1e-14)
    np.testing.assert_allclose(_spin_square(x, range(4)) @ value, 2 * value, atol=1e-14)
    np.testing.assert_allclose(_spin_square(x, range(2)) @ value, 0, atol=1e-14)
    for slots, terms in ((12, 7), (50, 26)):
        assert len(prepare_spin_expansion(slots, two_s=0, two_sz=0).coefficients) == terms
    with pytest.raises(MemoryError, match="exact Fourier"):
        prepare_spin_expansion(50, two_s=0, two_sz=0, max_spin_terms=25)
    with pytest.raises(ValueError, match="triangle"):
        Couple(Spin(1), Spin(1), 4)


def test_projected_cp_rechecks_objective_for_a_nondefault_tree():
    tree = Couple(Couple(Spin(1), Spin(1), 0), Spin(1), 1)
    options = {"two_s": 1, "two_sz": -1, "spin_tree": tree}
    plan = prepare_spin_expansion(
        3, **options, decomposition="projected_cp", spin_rank=2, spin_tol=1e-12
    )
    exact = _spin_tensor(prepare_spin_expansion(3, **options))
    fitted = _spin_tensor(plan)
    dense_loss = sum(abs(exact[k] - fitted[k]) ** 2 for k in exact)
    assert dense_loss <= 1e-12
    space = _sz(4, 3, -1)
    model = SpinAdaptedNNBF(
        space, **options, decomposition="projected_cp", spin_expansion=plan, spin_tol=1e-12
    )
    assert model.spin_loss == pytest.approx(dense_loss, abs=1e-15)
    assert model.n_spin_terms == 2
    x = _sector(space)
    assert _spin_residual(x, model.amplitude(x), 1) < 1e-5
    corrupted = SpinExpansion(tree, -1, plan.factors, plan.coefficients * 0)
    with pytest.raises(ValueError, match="projected CP loss"):
        SpinAdaptedNNBF(space, two_s=1, decomposition="projected_cp", spin_expansion=corrupted)
    with pytest.raises(ValueError, match="did not reach"):
        prepare_spin_expansion(6, two_s=0, two_sz=0, decomposition="projected_cp", spin_rank=1)
    # A minimal-spin pair of unequal blocks, largest on the right, also has
    # a beta-integral product expansion. Compare it with the independent DFT.
    two_blocks = Couple(Spin(2), Spin(3), 1)
    reference = _spin_tensor(prepare_spin_expansion(5, two_s=1, two_sz=-1, spin_tree=two_blocks))
    quadrature = prepare_spin_expansion(
        5, two_s=1, two_sz=-1, spin_tree=two_blocks, decomposition="projected_cp", spin_rank=2
    )
    np.testing.assert_allclose(
        list(_spin_tensor(quadrature).values()), list(reference.values()), atol=1e-14, rtol=0
    )


def test_exact_spin_square_for_arbitrary_spatial_backbones():
    torch.manual_seed(103)
    custom_tree = Couple(Couple(Spin(1), Spin(1), 0), Spin(2), 2)
    for sites, particles, two_s, two_sz, core, tree in (
        (4, 4, 2, 0, 0, custom_tree),
        (4, 3, 3, -1, 0, None),
        (4, 4, 0, 0, 1, None),
        (4, 3, 1, 1, 1, None),
    ):
        space = _sz(sites, particles, two_sz)
        x = _sector(space)
        for complex_output in (False, True):
            backbone = _Spatial(sites, particles - core, complex_output)
            model = SpinAdaptedNNBF(
                space, two_s=two_s, backbone=backbone, spin_tree=tree, n_core_pairs=core
            )
            value = model.amplitude(x)
            torch.testing.assert_close(
                model(x).exp(), value.to(torch.complex128), atol=1e-12, rtol=1e-12
            )
            assert _spin_residual(x, value, two_s) <= 1e-10
            assert model(x[:0]).shape == (0,)
            assert model.spin_loss < 1e-26


def test_hole_phase_and_spin_in_original_fock_basis():
    torch.manual_seed(54)
    sites = 4
    space = _sz(sites, 5, -1)
    x = _sector(space)
    backbone = _Spatial(sites, 3, complex_output=True)
    model = SpinAdaptedNNBF(space, two_s=1, backbone=backbone, determinant_chunk_size=1)
    complement = SpinAdaptedNNBF(_sz(sites, 3, 1), two_s=1, backbone=backbone)
    assert (model.representation, model.n_effective_electrons, model.two_sz_effective) == (
        "hole",
        3,
        1,
    )
    signs = []
    for holes in (3 - x).tolist():
        filled, sign = (1 << (2 * sites)) - 1, 1
        for p in reversed(range(2 * sites)):
            if holes[p // 2] & (1 << (p % 2)):
                filled_result = _fermionic_step(filled, p, False)
                assert filled_result is not None
                filled, parity = filled_result
                sign *= parity
        signs.append(sign)
    expect = torch.as_tensor(signs) * complement.amplitude(3 - x)
    torch.testing.assert_close(model.amplitude(x), expect, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(model(x).exp(), expect, atol=1e-12, rtol=1e-12)
    assert _spin_residual(x, expect, 1) < 1e-10


def test_sa_transforms_and_adjoint_match_finite_differences():
    torch.manual_seed(11)
    space = _sz(4, 3, 1)
    x = _sector(space)[:5]
    model = SpinAdaptedNNBF(
        space,
        two_s=1,
        backbone=_Spatial(4, 3, complex_output=True),
        determinant_chunk_size=1,
        execution="torch",
    )
    params = dict(model.named_parameters())
    direction = {key: torch.randn_like(p) for key, p in params.items()}
    deriv = LogDerivatives(model, x, chunk_size=2)
    vector = flatten(direction.values())
    differential = deriv.jvp(vector)

    def call(p, row):
        return torch.view_as_real(functional_call(model, p, (row[None],))[0])

    jacobian = vmap(jacrev(call), in_dims=(None, 0))(params, x)
    compiled = torch.stack([(jacobian[k] * direction[k]).flatten(2).sum(2) for k in params]).sum(0)
    torch.testing.assert_close(differential, torch.view_as_complex(compiled.contiguous()))
    eps = 1e-6
    hi = functional_call(model, {k: p + eps * direction[k] for k, p in params.items()}, (x,))
    lo = functional_call(model, {k: p - eps * direction[k] for k, p in params.items()}, (x,))
    torch.testing.assert_close(differential, (hi - lo) / (2 * eps), atol=1e-8, rtol=1e-8)
    test = torch.randn_like(differential)
    torch.testing.assert_close(
        torch.vdot(test, differential).real, flatten(deriv.adjoint(test)) @ vector
    )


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


def test_batched_cofactors_keep_rank_deficient_derivatives():
    from nqs_torch.models._ops._determinant import _cofactors, _svd_cofactors

    generator = torch.Generator().manual_seed(72)
    for dtype in (torch.float64, torch.complex128):
        matrix = torch.randn((4, 2, 8, 8), dtype=dtype, generator=generator)
        matrix[1, 0, 0] = matrix[1, 0, 1]  # Rank seven: some cofactors are nonzero.
        matrix[2, 1, :2] = 0  # Rank six: all cofactors are zero.
        weight = torch.tensor((0.6, -0.3), dtype=dtype)
        scale = torch.tensor((1.3, -0.4, 0.0, 2.5), dtype=torch.float64)

        def cofactor(rows, log_scale):
            return _cofactors(rows, weight, log_scale)

        rows = np.arange(8)
        expected = np.empty(matrix.shape, dtype=matrix.numpy().dtype)
        for i in rows:
            for j in rows:
                minor = matrix.numpy()[..., rows != i, :][..., rows != j]
                expected[..., i, j] = (-1) ** (i + j) * np.linalg.det(minor)
        expected *= (weight[None, :] * (-scale[:, None]).exp()).numpy()[..., None, None]
        actual = vmap(cofactor)(matrix, scale)
        torch.testing.assert_close(actual, torch.from_numpy(expected), atol=1e-10, rtol=1e-10)
        nested = vmap(vmap(cofactor))(matrix.reshape(2, 2, 2, 8, 8), scale.reshape(2, 2))
        torch.testing.assert_close(nested.flatten(0, 1), actual, atol=1e-10, rtol=1e-10)

        # Reverse-over-vmap must still differentiate the cofactor expression.
        def contracted(operation, x):
            return vmap(lambda a, s: operation(a, weight, s))(x, scale).real.sum()

        regular = matrix[[0, 3]]
        scale = scale[[0, 3]]
        autodiff = jacrev(lambda x: contracted(_cofactors, x))
        reference = jacrev(lambda x: contracted(_svd_cofactors, x))
        if dtype == torch.float64:
            torch.testing.assert_close(autodiff(regular), reference(regular), atol=1e-9, rtol=1e-9)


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


def test_sa_rejects_incompatible_spin_charges_and_plans():
    space = _sz(2, 2, 0)
    with pytest.raises(ValueError, match="two_sz"):
        SpinAdaptedNNBF(space, two_s=0, two_sz=2)
    unequal = Space(
        [
            (Q(0, 0, 0), Q(1, 1, 1), Q(1, -1, 0), Q(2, 0, 1)),
            (Q(0, 0, 0), Q(1, 1, 0), Q(1, -1, 0), Q(2, 0, 0)),
        ],
        target=Q(2, 0, 0),
    )
    with pytest.raises(ValueError, match="invariant"):
        SpinAdaptedNNBF(unequal, two_s=0)
    real_plan = prepare_spin_expansion(2, two_s=0, two_sz=0)
    fake = SpinExpansion(
        real_plan.tree, 0, real_plan.factors, real_plan.coefficients * 0, "fourier"
    )
    with pytest.raises(ValueError, match="canonical"):
        SpinAdaptedNNBF(space, two_s=0, spin_expansion=fake)
    singlet = SpinAdaptedNNBF(space, two_s=0)
    triplet = SpinAdaptedNNBF(space, two_s=2)
    with pytest.raises(ValueError, match="metadata"):
        singlet.load_state_dict(triplet.state_dict())
    state = singlet.state_dict()
    state["_spin_weights"] = -state["_spin_weights"]
    with pytest.raises(ValueError, match="fingerprint"):
        singlet.load_state_dict(state)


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
def test_marginal_sample_gram(distributed_device, monkeypatch):
    import torch.distributed as dist

    from nqs_torch.gradient._amplitude import ColumnGram
    from nqs_torch.objective import NES, _marginal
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
        obj = NES(born_estimator="marginal", energy_reduction="mean")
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
        monkeypatch.setattr(_marginal, "use_column_gram", lambda *a: k == 3)
        g = t.replicated_gram_fn(counts, 1 << 28)
        torch.testing.assert_close(g, design @ design.T, atol=1e-10, rtol=1e-10)
        gram, lift = prepare(counts, 1 << 28)
        assert isinstance(gram, ColumnGram) == (k == 3)
        if k == 3:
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
            from nqs_torch.objective import _nes_subspace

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
                    _nes_subspace,
                    "parameter_vjp_from_output",
                    lambda *args: pytest.fail("redundant VJP"),
                )
                shared = obj.evaluate(op, single, need_tangent=True)
                torch.testing.assert_close(shared.force, ev.force, atol=1e-10, rtol=1e-10)
                factors = _marginal.amplitude_derivative_factors

                def no_recompute(model):
                    return required(factors(model))._replace(
                        evaluate=lambda *a, **kw: pytest.fail("repacked")
                    )

                patch.setattr(_marginal, "amplitude_derivative_factors", no_recompute)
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
                patch.setattr(_marginal, "amplitude_derivative_factors", no_recompute)
                slow = obj.evaluate(op, single, need_tangent=True)
                torch.testing.assert_close(slow.force, ev.force, atol=1e-10, rtol=1e-10)
