"""Post-seal validation against sparse ED. The transport worker never imports this file."""

import argparse
import csv
import hashlib
import importlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from ipi_spin import TransportRBM, basis
from scipy import sparse
from scipy.sparse.linalg import eigsh


def save(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def seal(root, case):
    folder = root / case
    config = json.loads((folder / "sealed.json").read_text())
    assert not config["debug"] and config["run_id"] == case
    assert len(config["checkpoints"]) == len(config["grid"])
    for name, digest in config["checkpoints"].items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError("checkpoint changed")
    init = root / ("R1-init.npz" if case == "R1-02" else case + "-init.npz")
    if hashlib.sha256(init.read_bytes()).hexdigest() != config["initial_sha"]:
        raise ValueError("model initialization changed")
    return config, TransportRBM(init, config["tag"]).eval()


@torch.no_grad()
def amplitude(root, case, net, j):
    ckpt = torch.load(root / case / f"segment-{j:02d}.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(ckpt["model"])
    n = net.anchor.numel()
    log = torch.cat([net(basis(index, n)) for index in torch.arange(1 << n).split(2048)]).numpy()
    psi = np.exp(log - np.max(np.real(log)))
    return psi / np.linalg.norm(psi)


def physical(psi, h):
    image = h @ psi
    e = float(np.vdot(psi, image).real)
    return dict(
        energy=e,
        variance=float(np.linalg.norm(image - e * psi) ** 2),
        parity=float(np.vdot(psi, psi[::-1]).real),
    )


def chain(root):
    case = "R1-02"
    config, net = seal(root, case)
    ids = np.arange(1024)
    flips = ids[:, None] ^ (1 << np.arange(10))
    spin = 1 - 2 * ((ids[:, None] >> np.arange(10)) & 1)
    x = sparse.csr_matrix(
        (-np.ones(flips.size), flips.ravel(), 10 * np.arange(1025)), shape=(1024, 1024)
    )
    z = sparse.diags(-(spin * np.roll(spin, 1, axis=1)).sum(1).astype(float))
    rows = []
    for j, lam in enumerate(config["grid"][1:], 1):
        psi = amplitude(root, case, net, j)
        h = x + lam * z
        e, v = eigsh(h, k=4, which="SA", tol=0, v0=np.random.default_rng(j).normal(size=len(psi)))
        assert min(np.diff(e)[:2]) > 1e-8
        stats = physical(psi, h)
        rows.append(
            dict(
                run_id=case,
                j=j,
                lam=lam,
                reference=e[1],
                **stats,
                error=abs(stats["energy"] - e[1]),
                fidelity_sq=abs(np.vdot(v[:, 1], psi)) ** 2,
            )
        )
    save(root / "r1_torch.csv", rows)
    print(rows[-1], "minimum", min(row["fidelity_sq"] for row in rows))


def momenta(ed):
    indices = np.arange(ed.SIZE)
    return [
        (
            (i, j),
            np.sum(
                ((indices[:, None] >> ed.SITE) & 1)
                << (np.roll(ed.SITE.reshape(4, 4), (j, i), (0, 1)).flatten()),
                axis=1,
            ),
        )
        for i in range(4)
        for j in range(4)
    ]


def square(root):
    cases = {case: seal(root, case) for case in (f"R2-{i:02d}" for i in range(1, 7))}
    sys.path.insert(0, "plan/ipi-phase0/probes")
    ed = importlib.import_module("tfim_ed")
    translations = momenta(ed)
    rows = []
    for j, frame in ed.frames():
        lam = ed.GRID[j]
        h = ed.NEG_X + sparse.diags(ed.ZZ * lam)
        for case, (config, net) in cases.items():
            branch = config["tag"]
            assert abs(lam - config["grid"][j]) < 1e-14
            ref = frame[branch][0]["energy"]
            sign, kx, ky = ed.LABELS[branch]
            psi = amplitude(root, case, net, j)
            stats = physical(psi, h)
            projection = (
                sum(
                    np.vdot(psi, psi[index]) * np.exp(0.5j * np.pi * (kx * i + ky * k))
                    for (i, k), index in translations
                )
                / 16
            )
            terms = ed.score(psi, branch, frame)
            if not j:
                log = torch.cat(
                    [net.initial(basis(bits, 16)) for bits in torch.arange(ed.SIZE).split(4096)]
                )
                ideal = (log.exp() - 1e-4).numpy()
                assert ed.score(ideal, branch, frame)["sector"] > 1 - 1e-12
                assert (
                    abs(ed.LABELS[branch][0] - physical(ideal / np.linalg.norm(ideal), h)["parity"])
                    < 1e-10
                )
                assert (
                    abs(
                        np.vdot(ideal, ed.ZZ * ideal).real / np.vdot(ideal, ideal).real
                        - (
                            -2 * np.cos(kx * np.pi / 2) - 2 * np.cos(ky * np.pi / 2)
                            if branch != "gs"
                            else 0
                        )
                    )
                    < 1e-10
                )
            rows.append(
                dict(
                    run_id=case,
                    branch=branch,
                    j=j,
                    lam=lam,
                    **stats,
                    reference=ref,
                    error_site=abs(stats["energy"] - ref) / 16,
                    **terms,
                    infidelity=1 - terms["tracked_manifold"],
                    momentum_weight=float(projection.real),
                    parity_leak=(1 - sign * stats["parity"]) / 2,
                )
            )
        print(j, rows[-1]["tracked_manifold"], flush=True)
    save(root / "r2_points.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=["chain", "square"])
    args = parser.parse_args()
    t = time.perf_counter()
    (chain if args.suite == "chain" else square)(Path(os.environ["IPI_RUN"]))
    print("judge seconds", time.perf_counter() - t)
