"""External spinor boundary and physical bra actions without Hamiltonian enumeration."""

import json
from itertools import combinations

import numpy as np
import pytest
import torch

from examples.kramers_marginal_nes import LAYOUT, build, read_spinors, write_spinors
from nqs_torch.models import KramersAdaptedNNBF
from nqs_torch.objective._paired import paired_observations
from nqs_torch.sampler import QuaternionicMetropolis
from nqs_torch.vqs import MultiState


def _even_integrals():
    rng = np.random.default_rng(9204)
    J = np.kron(np.eye(3), [[0.0, -1.0], [1.0, 0.0]])

    def tensor(rank):
        a = rng.normal(size=(6,) * rank) + 1j * rng.normal(size=(6,) * rank)
        a = a + a.transpose(*(j ^ 1 for j in range(rank))).conj()
        if rank == 4:
            a = a + a.transpose(2, 3, 0, 1)
        b = a.conj()
        for _ in range(rank):
            b = np.tensordot(J, b, axes=(1, -1))
        return (a + b) / 8

    return tensor(2), tensor(4), 0.125, 3


def _creation_matrices(h, g, constant, n):
    # Independent Jordan-Wigner signs, with the fewest significant bit at site zero.
    length = len(h)
    size = 1 << length
    a = np.zeros((length, size, size))
    for i in range(length):
        for key in range(size):
            if key & (1 << i):
                a[i, key ^ (1 << i), key] = (-1) ** (key % (1 << i)).bit_count()
    keys = [sum(1 << i for i in c) for c in combinations(range(length), n)]
    x = np.asarray(keys)[:, None] >> np.arange(length) & 1
    singles = a[:, :, keys]
    pairs = np.einsum("rab,qbi->rqai", a, singles)
    h1 = np.einsum("pmi,pq,qmj->ij", singles, h, singles, optimize=True)
    h2 = np.einsum("rpmi,pqrs,sqmj->ij", pairs, g, pairs, optimize=True) / 2
    return torch.from_numpy(x), torch.from_numpy(h1 + h2 + constant * np.eye(len(x)))


def test_spinor_boundary_and_one_sided_action(tmp_path):
    h, g, e, n = _even_integrals()
    path = tmp_path / "molecule.npz"
    write_spinors(path, (h, g, e, n), dict(orbital_source="synthetic", ncore=0))
    data, metadata = read_spinors(path)
    for actual, original in zip(data, (h, g, e, n), strict=True):
        np.testing.assert_array_equal(actual, original)
    assert metadata["ncore"] == 0 and np.any(g.imag)
    H = build(*data)
    x, matrix = _creation_matrices(h, g, e, n)
    torch.manual_seed(249)
    state = MultiState(
        H.space,
        model=KramersAdaptedNNBF(H.space, n_pairs=2, hidden_sizes=(5,)),
        sampling=QuaternionicMetropolis(n_chains=8, n_discard=4, beta=0.85),
        n_samples=32,
        action_method="exact",
    )
    b = state.draw_tuple_batch()
    rows = paired_observations(H, state, b.configurations, b.log_measure)
    position = (x[None] == b.configurations.reshape(-1, 6)[:, None]).all(2).long().argmax(1)
    exact = matrix @ state.model.amplitude(x)
    observed = rows.action * rows.scale.exp()
    torch.testing.assert_close(
        observed, exact[position].view_as(observed), rtol=1.0e-11, atol=1.0e-12
    )


def test_refuse_untrusted_pair_metadata_and_symmetry_breaking(tmp_path):
    h, g, e, n = _even_integrals()
    path = tmp_path / "in.npz"
    values = dict(h=h, g=g, ecore=e, nelec=n, layout=LAYOUT, units="Eh")
    for invalid in (
        dict(phase="reversed"),
        dict(layout="blocked"),
        dict(units="eV"),
        dict(h=h[:-1, :-1], g=g[:-1, :-1, :-1, :-1]),
        dict(ecore=np.nan),
        dict(nelec=2),
        dict(h=h + np.diag([1, -1, 0, 0, 0, 0])),
        dict(g=g * 1j),
        dict(g=g.swapaxes(1, 2)),
        dict(layout=np.array(LAYOUT, dtype=object)),
    ):
        np.savez(path, allow_pickle=True, **(values | invalid))
        with pytest.raises(ValueError):
            build(*read_spinors(path)[0])
    del values["layout"]
    np.savez(path, allow_pickle=False, **values)
    with pytest.raises(ValueError, match="missing"):
        read_spinors(path)


def test_chemical_readout_shifts_cluster_and_deletions_once():
    from examples.kramers_marginal_nes import finite_json, readout
    from nqs_torch.estimator import KramersAudit

    values = torch.tensor([0.5, 0.75, 0.25], dtype=torch.float64)
    centroid = [[0.5, 0.625, 0.75]]
    audit = KramersAudit(
        seed=10,
        energies=values[:2],
        values=values,
        covariance=torch.full((3, 3), torch.nan),
        bias=torch.full_like(values, torch.nan),
        jackknife_values=values.repeat(3, 1),
        group_values=values.repeat(3, 1),
        overlap=torch.eye(4),
        hamiltonian=values[:2].repeat_interleave(2).diag(),
        raw_splittings=torch.zeros(2),
        diagnostics={"cluster_bootstrap": {"centroid_quantiles": centroid}},
        mixing=(),
        observations=None,
    )
    result = json.loads(json.dumps(finite_json(readout(audit, -1.0, "Eh")), allow_nan=False))
    assert result["diagnostics"]["cluster_bootstrap"]["centroid_quantiles"] == [
        [-0.5, -0.375, -0.25]
    ]
    assert result["values"]["Eh"] == result["jackknife_values"][0] == [-0.5, -0.25, 0.25]
    assert result["standard_errors"] == [None] * 3 and not result["complete"]
    assert audit.values[0] == 0.5 and centroid[0][0] == 0.5


def test_external_input_training_and_frozen_audit_never_enumerate(monkeypatch, tmp_path):
    import sys

    from examples.kramers_marginal_nes import main
    from nqs_torch import exact
    from nqs_torch.hamiltonian import Hamiltonian
    from nqs_torch.hilbert import SectorIndex
    from nqs_torch.sampler import ExactSum

    def forbidden(*args, **kwargs):
        raise AssertionError("full-sector access in Monte Carlo mode")

    for cls in (SectorIndex, ExactSum):
        monkeypatch.setattr(cls, "__init__", forbidden)
    for method in ("to_scipy_csr", "as_linear_operator", "diagonalize"):
        monkeypatch.setattr(Hamiltonian, method, forbidden)
    monkeypatch.setattr(exact, "diagonalize", forbidden)
    for name in ("pyscf", "oracle", "autoqc"):
        monkeypatch.setitem(sys.modules, name, None)

    src = tmp_path / "molecule.npz"
    model = tmp_path / "step1.h5"
    write_spinors(src, _even_integrals(), {})
    opts = [
        "kramers_marginal_nes.py",
        "--input",
        str(src),
        "--no-ed",
        "--pairs",
        "2",
        "--shape-solver",
        "self_dual",
        "--fit-multiplier",
        "2",
        "--batch-groups",
    ]

    def run(name, *args):
        path = tmp_path / name
        monkeypatch.setattr(sys, "argv", [*opts, *args, "--output", str(path)])
        with torch.random.fork_rng(devices=[]):
            main()
        return json.loads(path.read_text())

    trained = run("train.json", "--steps", "1", "--checkpoint", str(model), "--audit", "off")
    assert trained["action_centers"] == trained["fit_tuples"] == 2 * trained["primary_tuples"]
    checked = run("audit.json", "--audit-only", str(model), "--audit-sampler", "i2")
    assert checked["iteration"] == 1 and checked["model_sha256"] == trained["model_sha256"]
    info = checked["audit"]["diagnostics"]
    assert info["n_fit_tuples"] == 0 and info["n_action_centers"] == 2 * info["n_primary_tuples"]
