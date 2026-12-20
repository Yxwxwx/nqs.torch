"""Adversarial phase changes on a true molecular bridge and a disconnected control."""

import os
from pathlib import Path

import torch
from common import dev_case, save

from nqs_torch.driver._ipi_transport import _screen
from nqs_torch.driver._ipi_trial import physical_frame
from nqs_torch.sampler import StratifiedMeasure


def trial(q, h, xs, weights, reference, observable) -> dict:
    y = h @ q
    f = physical_frame(q, y, 0.0)
    w = weights.sqrt()[:, None]
    sampled = physical_frame(w * q[xs], w * y[xs], 0.0)
    initial = physical_frame(w * reference[xs], w * (h @ reference)[xs], 0.0)
    cross = initial.normalized.mH @ sampled.normalized
    # Replication isolates deterministic screen logic, not statistical uncertainty.
    report = _screen(
        [sampled] * 8, [initial.retained(sampled)] * 8, [cross] * 8, observable=observable
    )
    return dict(full=f.summary(), sampled=sampled.summary(), screen=report)


def molecular(suite):
    support, (n, _, _, _), _ = dev_case(suite, 1801, second=False)
    h = torch.from_numpy(support.path.final.to_scipy_csr().toarray()).to(torch.complex128)
    # Pick two anchor-connected sites and the strongest cancellation at an exact node.
    i = int(support.path.space.index.rank(support.core)[0])
    a = h.abs()
    a.diagonal().zero_()
    v = a[i, :, None] * a
    v[:, i] = 0.0
    k, j = map(int, torch.unravel_index(v.argmax(), v.shape))
    assert len({i, j, k}) == 3 and v[k, j] > 0
    q = h.new_zeros((len(h), 1))
    q[i] = h[k, j]
    q[j] = -h[k, i]
    q /= q.norm()
    ids = [i, j, k]
    sampler = StratifiedMeasure(len(h), tuple(ids), (), n)
    xs, w = sampler.indices(417)
    weights = torch.tensor(w, dtype=torch.float64)
    assert len(set(xs)) == len(xs) and set(ids) <= set(xs)
    result = {}
    for angle in (1, -1, 1j):
        other = q.clone()
        other[j] *= angle
        assert torch.equal(q.abs(), other.abs())
        record = trial(other, h, xs, weights, q, True)
        record["bridge"] = float((h @ other)[k].abs().item())
        if angle != 1:
            assert record["bridge"] > 1e-3 and "phase_unresolved" in record["screen"]["flags"]
        else:
            assert record["bridge"] < 1e-12
        result[str(angle)] = record
    return dict(ids=ids, results=result)


def controls():
    h = torch.zeros(5, 5, dtype=torch.complex128)
    h[2, 1] = h[2, 3] = h[1, 2] = h[3, 2] = 1.0
    q = h.new_tensor([1, 1, -0.0, -1, -1])[:, None] / 2
    other = q.clone()
    other[3:] *= 1j
    w = torch.ones(5, dtype=torch.float64)
    a = trial(other, h, [0, 1, 3, 4], w[:4], q, False)
    assert a["sampled"]["norm"] == 0 and "phase_unresolved" in a["screen"]["flags"]
    b = trial(other, h, list(range(5)), w, q, True)
    assert b["sampled"]["node_residual"] > 0.5 and "phase_unresolved" in b["screen"]["flags"]
    basis = torch.eye(5, dtype=torch.complex128)[:, :2]
    diagonal = torch.diag(h.new_tensor([0, 0, 1, 2, 3]))
    rot = h.new_tensor([[1, 1j], [1j, 1]]) / (2**0.5)
    c = trial(basis @ rot, diagonal, list(range(5)), w, basis, True)
    assert not c["screen"]["flags"]
    d = trial(torch.roll(basis, 2, 0), diagonal, list(range(5)), w, basis, True)
    assert "branch_unresolved" in d["screen"]["flags"]
    return dict(unseen=a, node=b, disconnected=c, wrong=d)


if __name__ == "__main__":
    result = {"controls": controls(), **{name: molecular(name) for name in ("DI", "D6")}}
    save(Path(os.environ["IPI_RUN"]) / "audit" / f"phase-{os.environ['SLURM_JOB_ID']}.json", result)
    for name in ("DI", "D6"):
        print(name, [x["bridge"] for x in result[name]["results"].values()])
