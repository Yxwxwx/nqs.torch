"""Offline only. Inspect sealed PPP states and independent joint samples."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from numpy.linalg import norm

from ..ipi_phase4.judge import table
from .judge import Reconstruction, Reference, load, verify
from .model import Vibronic
from .run import sha


def complement(x, path):
    """Orthogonal distance from the entire linear anchor plus five-bond space."""
    y = np.linalg.qr(path.Y)[0]

    def outside(a):
        return a - (a @ y) @ y.T

    u = outside(np.outer(path.u, path.f))
    v = outside(x)
    return v - u * (np.vdot(u, v) / np.vdot(u, u))


def witness_ranks(x, path, tau, e):
    sector = path.sector
    q = (path.sector.Z.T @ x).ravel()
    results = {}
    allowed = np.flatnonzero(sector.pp > 0.99999)
    for count in sorted({path.k + 2, len(allowed)}):
        use = np.delete(allowed[:count], path.k)
        w = np.stack([np.outer(sector.U[:, 0], sector.V[:, i]).ravel() for i in use], axis=1)
        w -= np.outer(q, q @ w)
        w = np.linalg.qr(w)[0]
        hw = np.stack([sector.action(a, tau) for a in w.T], axis=1)
        spectrum = np.linalg.eigvalsh(w.T @ hw) - e
        results[f"negative_{count}"] = int((spectrum < 0).sum())
        results[f"distance_{count}"] = float(abs(spectrum).min())
    return results


def branch(folder, row, ref):
    rec = Reconstruction(folder, row)
    path = rec.path
    init = load(folder / "initial.pt")["p"]
    end = load(folder / "latest.pt")["state"]
    p = end["p"]
    x = rec(p)
    tau = end["tau"]
    target = ref.roots[path.sign][path.k][1].reshape(x.shape)
    target = target * np.sign(np.vdot(x, target))
    a, b = complement(x, path), complement(target, path)
    e, _, _ = ref.intermediate(path.sign, True, tau)
    result = dict(
        id=row["id"],
        tau=tau,
        active=len(p),
        outside=norm(a),
        missing=norm(b),
        recovery=np.vdot(a, b) / np.vdot(b, b),
        projection_error=norm(a - b),
        **witness_ranks(x, path, tau, e[path.k]),
    )
    pos = 0
    if not isinstance(rec.net, Vibronic):
        raise TypeError("expected a three-branch model")
    for name, layer in rec.net.live.items():
        n = sum(t.numel() for t in layer.parameters() if t.requires_grad)
        reset = p.clone()
        reset[pos : pos + n] = init[pos : pos + n]
        result[name + "_params"] = n
        result[name + "_motion"] = float((p - reset).norm())
        y = rec(reset)
        result[name + "_distance"] = norm(x - y * np.vdot(x, y))
        result[name + "_rho_meV"] = ref.physical(y, path)["rho_meV"]
        pos += n
    if pos != len(p):
        raise ValueError("unexpected parameter order")
    return result


def pilot(path, q, hq, rho, previous):
    """Use an independent finite pilot. Return a normalized sparse table."""
    ids, _ = path.draw(2048, np.random.default_rng(24011), "factor")
    keys = np.union1d(ids, path.rows(ids, 0.125).indices)

    def distribution(w):
        a = w[keys] ** 2
        return a / a.sum() if a.sum() > 0 else np.full(len(a), 1 / len(a))

    prob = (distribution(rho) + distribution(q - previous) + distribution(hq)) / 3
    return keys, prob


def mobile(path, keys, prob, n, rng):
    groups = rng.choice(4, size=n, p=[0.4, 0.3, 0.2, 0.1])
    pu, pf, py = path.u**2, path.f**2, np.mean(path.Y**2, axis=1)
    ids = rng.integers(path.width, size=n)
    for k, p in enumerate([pf, py]):
        count = sum(groups == k)
        ids[groups == k] = path.n * rng.choice(len(pu), count, p=pu) + rng.choice(
            path.n, count, p=p
        )
    ids[groups == 2] = rng.choice(keys, size=sum(groups == 2), p=prob)
    i, j = divmod(ids, path.n)
    loc = np.minimum(np.searchsorted(keys, ids), len(keys) - 1)
    p = (
        0.4 * pu[i] * pf[j]
        + 0.3 * pu[i] * py[j]
        + 0.2 * np.where(keys[loc] == ids, prob[loc], 0)
        + 0.1 / path.width
    )
    return ids, 1 / (n * p)


def quadrature(folder, row):
    rec = Reconstruction(folder, row)
    path = rec.path
    state = load(folder / "blocked.pt")["start"]
    prev = rec(load(folder / "initial.pt")["p"]).ravel()
    q = rec(state["p"]).ravel()
    if q @ prev < 0:
        q = -q

    def action(tau):
        y = (
            path.sector.Z
            @ path.sector.action((path.sector.Z.T @ q.reshape(400, -1)).ravel(), tau).reshape(
                path.sector.shape
            )
        ).ravel()
        return y, y - q * (q @ y)

    hq, r = action(state["tau"])
    keys, prob = pilot(path, q, hq, r, prev)
    _, rhs = action(state["tau"] + state["h"])
    truth = norm(rhs) ** 2
    for count in (2048, 8192):
        for route in ("mobile", "factor"):
            for rep in range(16):
                rng = np.random.default_rng([24013, count, rep])
                ids, w = (
                    mobile(path, keys, prob, count, rng)
                    if route == "mobile"
                    else path.draw(count, rng)
                )
                z = w @ q[ids] ** 2
                estimate = w @ rhs[ids] ** 2 / z
                yield dict(
                    id=row["id"],
                    route=route,
                    count=count,
                    rep=rep,
                    truth=truth,
                    estimate=estimate,
                    ratio=estimate / truth,
                    pilot_size=len(keys) if route == "mobile" else 0,
                    norm2=z,
                )


@torch.no_grad()
def main(folders, out):
    inputs = [(f, verify(f)) for f in folders]
    out.mkdir(parents=True, exist_ok=False)
    ref = Reference()
    table(out / "branches.csv", [branch(f, row, ref) for f, row in inputs])
    table(
        out / "pilot.csv",
        [r for f, row in inputs if row["split"] == "dev" for r in quadrature(f, row)],
    )
    (out / "seals.json").write_text(
        json.dumps({row["id"]: sha(f / "seal.json") for f, row in inputs})
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    main(args.folders, args.out)
