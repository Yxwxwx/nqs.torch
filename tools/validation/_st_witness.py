"""Bind an empirical spectral proposal to checked molecular data and sparse amplitudes."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np
import torch
from _st_policy import Guard
from _st_prior import Exhausted, PriorBudget, TargetRequest, keys, resolve, seeds
from _st_tracking import compete


def contract(h, data, info):
    """Preserve order and the absolute energy zero of an RHF active space."""
    ne, n = int(data["ne"]), len(data["orb"])
    if (
        h.space.fermion_layout != (2, ne, 0)
        or h.space.target != (ne, 0, 0)
        or float(data["core"]) != info["ecore"]
        or info["n"] != n
        or info["ne"] != ne
        or data["coeff"].shape[1] != n
        or data["h"].shape != (n, n)
        or data["g"].shape != (n,) * 4
        or not all(np.isfinite(a).all() and np.isrealobj(a) for a in data.values())
        or [site[1][2] for site in h.space.local] != data["orb"].tolist()
    ):
        raise ValueError("incompatible RHF basis, energy or sector")
    hf = torch.zeros((1, n), dtype=torch.int64)
    hf[:, : ne // 2] = 3
    if abs(float(h.connections(hf)[0][0]) - float(data["rhf"])) > 1e-8:
        raise ValueError("energy convention mismatch")
    return dict(
        integrals=info["integrals"],
        unit="Eh",
        ne=ne,
        ms2=0,
        two_s=0,
        pg=info["case"]["group"],
        irrep=0,
        order=hashlib.sha256(data["coeff"].tobytes() + data["orb"].tobytes()).hexdigest(),
        ecore=info["ecore"],
        core=info["case"]["core"],
    )


@dataclass
class Witness:
    guard: Guard
    gap: float
    estimate: float
    coefficients: dict
    trusted: bool
    dynamic: bool
    second: dict
    checks: tuple
    competitors: tuple = ()

    def amplitude(self, x):
        return torch.tensor(
            [self.coefficients.get(row, 0.0) for row in keys(x.cpu())],
            dtype=torch.float64,
            device=x.device,
        )

    def __call__(self, batch):
        return self.amplitude(batch.configurations) * torch.exp(-0.5 * batch.log_measure)


def propose(h, data, info, k, mode, *, cap=18.0) -> tuple[dict, Witness | tuple | None]:
    from time import perf_counter

    if mode not in {"D0", "D1", "D2", "D3", "D4", "prior", "enhanced"}:
        raise ValueError("unknown blind arm")
    tic = perf_counter()
    identity = contract(h, data, info)
    try:
        active = min(6, len(data["mo"])) if identity["ne"] == 2 else len(data["mo"]) - 1
        start = seeds(h, data["mo"], active=active)
    except Exhausted as exc:
        return dict(**identity, status=str(exc)), None
    request = TargetRequest(root=k)
    record: dict = dict(**identity, root=k, mode=mode)

    def project(method, early, rounds):
        left = cap - (perf_counter() - tic)
        if left <= 0:
            from _st_prior import SpectrumProposal

            return SpectrumProposal("seconds")
        return resolve(
            h, request, start, PriorBudget(seconds=left, rounds=rounds), method=method, early=early
        )

    p = project("diag_pair", mode != "enhanced", 10 if mode == "enhanced" else 5)
    if (
        mode == "enhanced"
        and p.status == "no_independent_columns"
        and p.history
        and p.history[-1]["passed"]
        and p.history[-1]["sigma"][k] < 1e-8
    ):
        p.omega = p.history[-1]["mid"]
        p.status = "ready"
        record["saturated"] = True
    record.update(status=p.status, omega=p.omega, history=p.history, cost=p.costs)
    if not p.ready or p.vectors is None:
        return record, None
    last = p.history[-1]
    gap = last["levels"][k] - last["levels"][k - 1]
    record["gap"] = gap
    if mode in ("prior", "enhanced"):
        if not last["passed"]:
            record.update(status="prior_unresolved", omega=None)
            return record, None
        record["energy"] = last["levels"][k]
        record["sigma"] = last["sigma"][k]
        return record, (p.configurations, p.vectors[:, : k + 1])
    if mode in ("D0", "D2", "D3"):
        return record, None
    witness = project("pair", False, 5)
    check = project("diag_pair", False, 5)
    record.update(anchor=witness.costs, check=check.costs)
    if witness.vectors is None or check.vectors is None:
        record["status"] = "identity_unresolved"
        return record, None
    joint = sorted(set(witness.configurations) | set(check.configurations))

    def embed(prop):
        index = {x: i for i, x in enumerate(joint)}
        cols = np.zeros((len(joint), 3))
        cols[[index[x] for x in prop.configurations]] = prop.vectors[:, k - 1 : k + 2]
        return cols

    if witness.vectors.shape[1] <= k + 1 or check.vectors.shape[1] <= k + 1:
        record["status"] = "missing_guard"
        return record, None
    left, right = embed(witness), embed(check)
    anchor = left[:, 1]
    score = compete(anchor[:, None], right, np.ones(3, bool), ordinal=1)
    ranks = [int(np.linalg.matrix_rank(c)) for c in (left, right)]
    record["competitor_ranks"] = ranks
    trusted = bool(
        ranks == [3, 3]
        and witness.ready
        and check.ready
        and score.scores[1] >= 0.9
        and score.status == "consistent"
        and max(t.history[-1]["sigma"][k] for t in (witness, check)) < gap / 2
    )
    # Binding to the orbitals is part of the reference hash.
    provenance = hashlib.sha256(json.dumps(identity, sort_keys=True).encode())
    provenance.update(b"".join(joint))
    provenance.update(anchor.tobytes())
    record.update(
        agreement=asdict(score),
        trusted=trusted,
        anchor_sha=provenance.hexdigest(),
        recheck=[t.history[-1] for t in (witness, check)],
    )
    guard = Guard(last["levels"][k - 1], last["levels"][k] - last["drift"], max(0.05 * gap, 1e-8))
    if perf_counter() - tic > cap:
        record["status"] = "seconds"
        return record, None
    return record, Witness(
        guard,
        gap,
        last["levels"][k],
        dict(zip(joint, anchor.tolist(), strict=True)),
        trusted,
        mode == "D4",
        dict(zip(joint, right[:, 1].tolist(), strict=True)),
        tuple(
            (q.history[-1]["levels"][k - 1], q.history[-1]["levels"][k], q.history[-1]["sigma"][k])
            for q in (witness, check)
        ),
        tuple(dict(zip(joint, right[:, j].tolist(), strict=True)) for j in (0, 2)),
    )
