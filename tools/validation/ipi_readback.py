"""Post-seal reconstruction of physical amplitudes. No FCI or training calls."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import torch
from ipi_molecule import Molecule, build_model

from nqs_torch.gradient._amplitude import RealParameterLayout


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text())


def sealed_runs(root, suite):
    records = {}
    for row in csv.DictReader((root / "matrix_locked.csv").open()):
        if row["suite"] != suite:
            continue
        name = row["run_id"]
        path = root / name
        seal = read(path / "sealed.json")
        if seal["run_id"] != name or seal["debug"] or int(row["seed"]) != seal["seed"]:
            raise RuntimeError("unexpected trajectory identity")
        for f, key in seal["checkpoints"].items():
            if digest((path / f).read_bytes()) != key:
                raise ValueError("candidate changed after seal")
        records[name] = seal
    if len(records) != {"M1": 3, "M2": 12, "M3": 9}[suite]:
        raise ValueError("incomplete matrix")
    return records


@torch.no_grad()
def original(mol, seal):
    if mol.digest != seal["H"] or mol.inputs["mo_sha"] != seal["mo"]:
        raise ValueError("wrong integral file")
    model: Any = build_model(mol, seal["seed"], torch.device("cpu"), method=seal["method"])
    layout = RealParameterLayout(model)
    if digest(layout.pack_parameters().numpy().tobytes()) != seal["initial_sha"]:
        raise ValueError("unmatched generator or parameter layout")
    if seal["beta"] is not None:
        # Device-specific sampling is used ONLY in the original scalar calibration.
        model.module.beta.fill_(seal["beta"])
    return model, layout


@torch.no_grad()
def restore(path, layout, i):
    theta = np.load(path / f"theta-{i:04d}.npy")
    record = read(path / f"point-{i:04d}.json")
    if digest(theta.tobytes()) != record["theta_sha"] or record["checkpoint"] != i:
        raise ValueError("metadata and candidate disagree")
    for p, row in zip(layout.parameters, layout.unflatten(torch.from_numpy(theta)), strict=True):
        p.copy_(row)
    return record


@torch.no_grad()
def reconstruct(root, suite):
    records = sealed_runs(root, suite)
    mol = Molecule(root, suite)
    x = mol.space.index.unrank(torch.arange(mol.space.index.dimension))
    matrices = {
        key: mol.at(lam).to_scipy_csr().toarray()
        for key, lam in [("H0", 0.0), ("Hq", 0.25), ("H1", 1.0)]
    }
    for name, seal in records.items():
        start = time.perf_counter()
        net, layout = original(mol, seal)
        live = net if seal["beta"] is None else net.module.live
        data: dict[str, Any] = dict(
            x=x.numpy(),
            initial=net.amplitude(x).numpy(),
            live=live.amplitude(x).numpy(),
            **matrices,
        )
        for i in range(seal["last_point"] + 1):
            record = restore(root / name, layout, i)
            data[f"metadata_{i:04d}"] = json.dumps(record)
            data[f"sample_{i:04d}"] = net.amplitude(x).numpy()
        np.testing.assert_array_equal(data["initial"], data["sample_0000"])
        outfile = root / f"{name}-waves.npz"
        np.savez(outfile, **data)
        print(
            name,
            seal["last_point"],
            time.perf_counter() - start,
            digest(outfile.read_bytes()),
            flush=True,
        )


def select_once(root):
    records = sealed_runs(root, "M2")
    scores = root / "M2-all.csv"
    results = {}
    for row in csv.DictReader(scores.open()):
        name = row["run_id"]
        if int(row["checkpoint"]) == records[name]["last_point"]:
            results[name] = row["passed"] == "True"
    if results.keys() != records.keys():
        raise RuntimeError("incomplete development evaluation")
    pairs = []
    for seed in (711, 712, 713):
        names = {rec["method"]: name for name, rec in records.items() if rec["seed"] == seed}
        if (
            len(names) != 4
            or len(
                {
                    (records[i]["H"], records[i]["initial_sha"], records[i]["beta"])
                    for i in names.values()
                }
            )
            != 1
        ):
            raise RuntimeError("unmatched development pair")
        a, b = names["ipi_path"], names["ipi_corrected"]
        pairs.append(
            dict(
                seed=seed,
                path=results[a],
                corrected=results[b],
                ratio=records[b]["elapsed"] / records[a]["elapsed"],
            )
        )
    n_path = sum(row["path"] for row in pairs)
    n_corrected = sum(row["corrected"] for row in pairs)
    ratio = median(row["ratio"] for row in pairs)
    use = n_corrected > n_path or (n_corrected == n_path == 3 and ratio <= 0.90)
    receipt = dict(
        hash=digest(scores.read_bytes()),
        selection="ipi_corrected" if use else "ipi_path",
        pairs=pairs,
        paired_ratio=ratio,
        job=os.environ["SLURM_JOB_ID"],
        timestamp=time.time(),
    )
    with (root / "m3_lock.json").open("x") as f:
        json.dump(receipt, f, indent=2)
    print(receipt)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("suites", nargs="+", choices=["M1", "M2", "M3", "select"])
    root = Path(os.environ["IPI_RUN"])
    for suite in cli.parse_args().suites:
        if suite == "select":
            select_once(root)
        else:
            reconstruct(root, suite)
