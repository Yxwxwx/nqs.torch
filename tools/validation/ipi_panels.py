"""Frozen cross-panel and full-space IPI replay. Run only after all held-out seals."""

from __future__ import annotations

import csv
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from ipi_molecule import Molecule, Physical, Reject, Trial, generator, panel
from ipi_readback import original, restore, sealed_runs

from nqs_torch.gradient._amplitude import call_functional
from nqs_torch.optimizer import IPISolver
from nqs_torch.sampler import ExactSum
from nqs_torch.vqs import MultiState


@torch.no_grad()
def freeze(mol, model, lam, batch=None):
    h = mol.at(lam)
    state = MultiState(mol.space, model=model, sampling=ExactSum(), chunk_size=1024)
    if batch is not None:
        state.set_fixed_batch(batch)
    trial = Trial()
    evaluation = trial.evaluate(h, state)
    rows = trial.data["rows"]
    s = evaluation.ipi
    assert s is not None
    solution = IPISolver().solve(s)
    physical = Physical(h, rows.x, rows.weights.square(), stencil=trial.data["op"])
    return SimpleNamespace(
        sys=s,
        step=solution,
        d=-solution.direction,
        g=s.force,
        info=solution.diagnostics,
        phys=physical,
        rows=rows,
        evaluate=evaluation,
        trial=trial,
        old=physical(model),
    )


def parameters(layout, d):
    return {
        name: base + change
        for name, base, change in zip(
            layout.names, layout.parameters, layout.unflatten(d), strict=True
        )
    }


def defect(p, d, threshold, label):
    t, b, r = p.sys.t, p.sys.b, p.sys.r
    num = float((t.T @ (b @ d + r)).norm())
    den = float(p.g.norm())
    return {
        label + "_absolute": num,
        label + "_signal": den,
        label + "_relative": num / den if den > threshold else None,
        label + "_unresolved": den <= threshold,
    }


@torch.no_grad()
def change(p, d, layout, label):
    # Compare physical subspaces and the first-order prediction in this panel's own
    # frozen gauge. Only parameter vectors are transported between panels.
    val = p.old
    q = p.sys.basis
    prediction = (p.sys.t @ d).reshape_as(q)

    def evaluate(model):
        v = p.phys(model)
        y = (v.x * (-p.rows.scale).exp()) @ p.sys.whitening
        return v, y

    try:
        new, y = call_functional(layout.model, parameters(layout, d), evaluate)
    except ArithmeticError:
        return {label + "_rank_loss": True}
    c = q.T @ y
    stats = dict(
        pre=float(val.norm),
        post=float(new.norm),
        decrease=float(val.norm - new.norm),
        retained=float(torch.linalg.svdvals(q.T @ new.q)[-1].square()),
        physical_step=float((new.q - q @ (q.T @ new.q)).norm()),
        linear_step=float(prediction.norm()),
        nonlinear_defect=float(((q + prediction) @ c - y).norm()),
        rank_loss=False,
    )
    return {label + "_" + key: value for key, value in stats.items()}


@torch.no_grad()
def audit(root, mol, name, seal, *, pairs=8):
    model, layout = original(mol, seal)
    seed = seal["seed"]
    generators = [generator(seed, i, torch.device("cpu")) for i in (5, 6)]
    points: list[tuple[str, int, float | None]] = [("start", 0, 0.25)]
    for end in seal["ends"]:
        if end["index"] in (0, 3) and end["step"] <= seal["last_point"]:
            points.append(("first" if end["index"] == 0 else "final", end["step"], end["lam"]))
    if points[-1][0] != "final":
        points.append(("stopped", seal["last_point"], None))
    all_records = []
    for tag, i, lam in points:
        meta = restore(root / name, layout, i)
        if lam is None:
            lam = meta["lam"]
        full = freeze(mol, model, lam)
        draws = [
            freeze(mol, model, lam, panel(mol, rng)) for _ in range(pairs) for rng in generators
        ]
        forces = torch.stack([draw.g for draw in draws])
        noise = float((forces - forces.mean(0)).norm() / ((len(forces) - 1) * len(forces)) ** 0.5)
        cutoff = max(1e-12, noise)
        arrays = dict(
            full_force=full.g.numpy(),
            full_direction=full.d.numpy(),
            full_rows=full.rows.x.numpy(),
            panel_force=forces.numpy(),
            panel_directions=torch.stack([draw.d for draw in draws]).numpy(),
            panel_rows=torch.stack([draw.rows.x for draw in draws]).numpy(),
        )
        for j, (a, b) in enumerate(zip(draws[::2], draws[1::2], strict=True)):
            count = int((a.rows.x[:, None] == b.rows.x).all(-1).any(-1).sum())
            # The raw alpha=1 test is always reported, independent of acceptance on B.
            row = dict(
                run_id=name,
                seed=seed,
                tag=tag,
                checkpoint=i,
                lam=lam,
                pair=j,
                shared=count,
                tail_shared=count - 4,
                force_standard_error=noise,
                tangent_rank=a.info["effective_rank"],
                rank_fraction=a.info["effective_rank"] / 306,
                full_rank=full.info["effective_rank"],
                captured=float(a.info["projected_source"]),
                full_captured=float(full.info["projected_source"]),
                skew=float(a.info["skew"]),
                filtered_normal_defect=float(a.info["regularized_defect"]),
                projected_defect=float(a.info["system_defect"]),
                g_to_full=float((a.g - full.g).norm()),
                direction_norm=float(a.d.norm()),
                **defect(a, a.d, cutoff, "train"),
                **defect(b, a.d, cutoff, "cross"),
                **defect(full, a.d, 1e-12, "full"),
                **defect(full, full.d, 1e-12, "oracle"),
                **change(a, a.d, layout, "train"),
                **change(b, a.d, layout, "cross"),
                **change(full, a.d, layout, "full"),
                **change(full, full.d, layout, "oracle"),
            )
            ab = a.d.norm() * b.d.norm()
            row["direction_cosine"] = float(a.d @ b.d / ab) if ab > 0 else None
            row["signal_unresolved"] = row["train_unresolved"] or row["cross_unresolved"]
            trial = Trial(method=seal["method"], selection=b.phys)
            trial.data.update(a.trial.data)
            try:
                d = -trial.select_step(a.evaluate, a.step)
                row["selection"] = trial.data["summary"]["trials"][-1]["alpha"]
                row.update(change(full, d, layout, "selected_full"))
            except Reject:
                row["selection"] = 0.0
            all_records.append(row)
        np.savez(root / f"{name}-panels-{tag}.npz", **arrays)
        print(name, tag, i, "force SEM", noise, "full", float(full.g.norm()), flush=True)
    return all_records


def main(root):
    t = time.perf_counter()
    seals = sealed_runs(root, "M3")
    mol = Molecule(root, "M3")
    data = []
    for name, seal in seals.items():
        if seal["method"].startswith("ipi_"):
            data.extend(audit(root, mol, name, seal))
    keys = list(dict.fromkeys(k for row in data for k in row))
    with (root / "panels.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(data)
    print("paired panels", len(data), "seconds", time.perf_counter() - t)


if __name__ == "__main__":
    main(Path(os.environ["IPI_RUN"]))
