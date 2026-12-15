"""Blind molecular validation. Run prepare, propose, train, freeze, score in order.

The scoring module is loaded only after the training artifacts have been sealed.
An optional oracle run lives in a separate directory and is never a blind trial.

Copy shifted_final.json to a fresh input directory as manifest.json. From a
single-thread CPU worker run each stage as

    python tools/validation/shifted_molecules.py STAGE MANIFEST CASE --out OUTPUT

Prepare and propose once per case, then run train --root K --seed S for each
registered pair. Freeze *all* cases before running score. Finally run

    python tools/validation/shifted_costs.py MANIFEST OUTPUT NEW_TABLE_DIRECTORY

The initial study, confirmation and recovery manifests preserve earlier
protocols. Only the final manifest combines the prospective safeguards.
All ranks here are independent serial trials. Only small real RHF singlet
sectors fit this workflow. Neither a low variance nor agreement with a
projected vector certifies the ordinal number of an eigenstate.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from random import Random
from time import perf_counter, process_time
from typing import Any

import numpy as np
import torch
from _shifted_steps import MonotoneSGD, ObservedShift, RefinedMinSR, guarded_window
from _spectral import apply_columns, digest, load, prepare, prepared, propose, save, states
from torch import nn
from torch.nn.utils import parametrize

from nqs_torch._precision.failure import NumericalSolverError
from nqs_torch.driver import ExcitedVMC
from nqs_torch.estimator import estimate_shifted_target, estimate_subspace
from nqs_torch.models import SpinAdaptedNNBF, StateCollection
from nqs_torch.objective import NES, ShiftedTarget, SubspaceProjectorPenalty
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import ExactSum, GuidedMixture
from nqs_torch.vqs import MultiState


class FixedTail(nn.Module):
    """Match total trainable counts exactly by fixing a suffix of one linear weight."""

    fixed: torch.Tensor

    def __init__(self, p, excess):
        super().__init__()
        self.shape = p.shape
        self.register_buffer("fixed", p.detach().flatten()[-excess:].clone())

    def forward(self, p):
        return torch.cat((p, self.fixed)).reshape(self.shape)

    def right_inverse(self, value):
        return value.detach().flatten()[: -self.fixed.numel()].clone()


def model(h, seed, width, heads=1, head=0):
    n = len(h.space.dims)
    _, ne, _ = h.space.fermion_layout
    out = 2 * n * min(ne, 2 * n - ne)
    slope = 3 * n + 1 + out
    offset = 9 + out
    budget = offset + width * slope
    allowed = budget // heads + int(head < budget % heads)
    hidden = (allowed - offset + slope - 1) // slope
    torch.manual_seed(seed + 104729 * head)
    m = SpinAdaptedNNBF(
        h.space, two_s=0, hidden_sizes=(hidden,), n_orbital_sets=2, dtype=torch.float64
    )
    excess = sum(p.numel() for p in m.parameters()) - allowed
    if excess:
        layer = max(
            (a for a in m.modules() if isinstance(a, nn.Linear)), key=lambda a: a.weight.numel()
        )
        parametrize.register_parametrization(layer, "weight", FixedTail(layer.weight, excess))
    if sum(p.numel() for p in m.parameters()) != allowed:
        raise ValueError("cannot match requested parameter count")
    return m


@torch.no_grad()
def columns(family, x):
    logs = family(x)
    values = (logs - logs.real.amax(0)).exp()
    return (values / values.norm(dim=0)).numpy()


def methods(config, name, k, seed):
    tag = f"{name}:{k}"
    if "methods" in config:
        return list(config["methods"])
    # The initial protocol limits its stretch screen to three ST controls.
    if config["cases"][name].get("molecule") == "N2":
        return ["rr", "bt", "extend_bt"]
    selected = ["rr", "bt", "extend_bt", "nes", "penalty", "ground"]
    if tag in config["control"] or tag in config["primary"]:
        selected += ["small", "shift_only", "lr_only", "small_bt"]
    if tag in config["matched_total"]:
        selected += ["nes_total", "penalty_total"]
    if tag in config["mc"]:
        selected += ["iid", "iid_bt"]
    if seed not in config["seeds"]:
        return ["rr", "bt", "extend_bt", "nes", "penalty", "ground"]
    return selected


def settings(kind, priors, config, k, oracle=None):
    if kind not in {
        "rr",
        "bt",
        "extend_bt",
        "adaptive_bt",
        "refined_bt",
        "small",
        "small_bt",
        "shift_only",
        "lr_only",
        "iid",
        "iid_bt",
        "oracle",
        "ground",
        "nes",
        "nes_total",
        "penalty",
        "penalty_total",
    } or (kind == "oracle") != (oracle is not None):
        raise ValueError("unrecognized method or incorrect oracle mode")
    if kind.startswith(("nes", "penalty", "ground")):
        return None, config["lr"], []
    a = (
        "extend"
        if kind in ("extend_bt", "adaptive_bt", "refined_bt")
        else "small"
        if kind in ("small", "small_bt", "lr_only")
        else "rr"
    )
    b = "small" if kind == "shift_only" else "rr" if kind == "lr_only" else a
    if any("unavailable" in priors[c] for c in (a, b)):
        raise ValueError("unresolved prior")
    if kind == "adaptive_bt":
        omega, distance = guarded_window(priors[a], k)
        return omega, 2 * config["st_factor"] * distance, [a]
    return (
        (priors[a]["omega"] if oracle is None else oracle),
        config["st_factor"] * priors[b]["gap"],
        sorted({a, b}),
    )


def estimate(h, state, omega, seed) -> dict[str, Any]:
    if omega is not None:
        ev = estimate_shifted_target(h, state, omega=omega, seed=seed)
        return dict(
            energy=ev.physical_energy,
            variance=ev.variance_phys,
            loss=ev.loss,
            status=ev.statistical_status,
            errors=ev.standard_errors,
            ess=ev.diagnostics["action_ess"],
            mode=ev.diagnostics["sampling_mode"],
        )
    ev = estimate_subspace(h, states=state.model, sampling=ExactSum())
    if ev.effective_rank != state.n_states:
        raise ArithmeticError("rank deficient")
    return dict(energy=float(ev.energies[-1]), ritz=ev.energies.tolist(), status="exact_sum")


def fit_prior(head, x, vector, *, action=None):
    """Optional small-sector diagnostic, using only a frozen projected Ritz vector."""
    tic = perf_counter()
    target = torch.as_tensor(vector, dtype=torch.float64)
    target = target / target.norm()
    optimizer = torch.optim.LBFGS(head.parameters(), max_iter=100, line_search_fn="strong_wolfe")
    losses = []

    def closure():
        optimizer.zero_grad()
        y = head.amplitude(x).real.reshape(-1)
        loss = 1 - (y @ target).square() / (y @ y)
        losses.append(float(loss.detach()))
        loss.backward()
        return loss

    errors = []
    for _ in range(4 if action is not None else 1):
        optimizer.step(closure)
        if action is None:
            break
        h, omega, distance = action
        with torch.no_grad():
            y = head.amplitude(x).real.reshape(-1)
            y = y / y.norm()
            diff = (y - target * torch.sign(y @ target)).numpy()[:, None]
        # An amplitude error orthogonal to a near-pole target can dominate
        # the transformed state. Measure it in units of the projected distance.
        ratio = float(np.linalg.norm(omega * diff - apply_columns(h, x, diff)) / distance)
        errors.append(ratio)
        if ratio <= 0.5:
            break
    return dict(seconds=perf_counter() - tic, losses=losses, action_ratios=errors)


def trial(h, config, prior, k, seed, kind, directory, oracle=None, *, prefit=None, witness=None):
    start = perf_counter()
    directory.mkdir(exist_ok=True, parents=True)
    cpu = process_time()
    x = states(h)
    penalty = kind.startswith("penalty")
    nes = kind.startswith("nes")
    mc = kind.startswith("iid")
    bt = kind == "bt" or kind.endswith("_bt")
    partial = []
    stages = []
    refs = []
    vectors = {}
    row: dict[str, Any] = dict(
        method=kind,
        k=k,
        seed=seed,
        stages=stages,
        error=None,
        prior_seconds=0.0,
        job=os.getenv("SLURM_JOB_ID"),
    )
    try:
        omega, lr, used = settings(kind, prior["priors"][str(k)], config, k, oracle)
        if witness is not None and "extend" not in used:
            used.append("extend")
        seconds = sum(prior["priors"][str(k)][a]["seconds"] for a in used)
        row.update(
            omega=omega,
            lr=lr,
            prior_seconds=(prior["setup_s"] + seconds if used else 0.0),
            priors=used,
        )
        for stage in range(k + 1 if penalty else 1):
            cold = perf_counter()
            indices = range(k + 1) if nes else [stage]
            heads = [
                model(h, seed, config["width"], k + 1 if kind.endswith("_total") else 1, j)
                for j in indices
            ]
            if prefit is not None:
                if kind not in ("ground", "extend_bt", "adaptive_bt", "refined_bt", "iid_bt"):
                    raise ValueError("only single-head diagnostic supports prior fitting")
                row["fit"] = fit_prior(heads[0], x, prefit)
                if kind == "ground":
                    row["priors"] = ["extend"]
                    row["prior_seconds"] = (
                        prior["setup_s"] + prior["priors"][str(k)]["extend"]["seconds"]
                    )
            family = StateCollection(heads)
            state = MultiState(
                h.space,
                model=family,
                sampling=GuidedMixture(mode="importance") if mc else ExactSum(),
                n_samples=config["draws"],
                seed=seed + 50000,
            )
            obj = (
                SubspaceProjectorPenalty(references=tuple(refs), beta=config["beta"])
                if refs
                else NES()
            )
            if omega is not None:
                obj = ShiftedTarget(omega)
            if bt:
                assert isinstance(obj, ShiftedTarget)
                obj = ObservedShift(obj)
                opt = MonotoneSGD(h, state, obj, lr, adaptive=kind == "adaptive_bt")
            else:
                opt = torch.optim.SGD(family.parameters(), lr=lr)
            pc = (
                RefinedMinSR
                if config.get("refine_all") or kind in ("adaptive_bt", "refined_bt")
                else MinSR
            )
            driver = ExcitedVMC(
                h, state=state, objective=obj, preconditioner=pc(config["ridge"]), optimizer=opt
            )
            stage_info = dict(
                stage=stage,
                params=sum(p.numel() for p in family.parameters()),
                init=perf_counter() - cold,
                probes=getattr(opt, "history", []),
                refinements=[],
                trace=[],
                checks=[],
            )
            stages.append(stage_info)

            def recover(step, reason):
                tic = perf_counter()
                fresh = model(h, seed, config["width"])
                action = (
                    (h, omega, lr / (2 * config["st_factor"]))
                    if config.get("check_action")
                    else None
                )
                fit = fit_prior(fresh, x, witness, action=action)
                heads[0].load_state_dict(fresh.state_dict())
                opt.param_groups[0].pop("accepted_lr", None)
                opt.param_groups[0]["lr"] = lr
                row["recovery"] = dict(
                    after=step, reason=reason, fit=fit, seconds=perf_counter() - tic
                )

            vec = None
            for i in range(1, config["steps"] + 1):
                if perf_counter() - start + row["prior_seconds"] >= config["budget_s"]:
                    raise TimeoutError("trial budget reached")
                tic = perf_counter()
                try:
                    record = driver.step()
                except NumericalSolverError as failure:
                    if not (
                        config.get("recover_solver")
                        and kind == "adaptive_bt"
                        and witness is not None
                        and "recovery" not in row
                        and i < config["steps"]
                    ):
                        raise
                    row["failed_solve_s"] = perf_counter() - tic
                    recover(i, str(failure))
                    continue
                if record.solver_iterations and record.solver_iterations > 1:
                    stage_info["refinements"].append(
                        (i, record.solver_iterations, record.solver_residual)
                    )
                stage_info["trace"].append(
                    [
                        record.loss,
                        record.physical_energy,
                        record.gradient_norm,
                        perf_counter() - tic,
                    ]
                )
                if i % config["snapshot"] == 0 or i == config["steps"]:
                    tic = perf_counter()
                    check = estimate(h, state, omega, seed + 80000 + i)
                    check.update(step=i, eval_seconds=perf_counter() - tic)
                    vec = columns(family, x)
                    stop = False
                    if witness is not None:
                        monitor = perf_counter()
                        q = np.linalg.qr(vec.real, mode="reduced")[0]
                        hq = apply_columns(h, x, q)
                        levels, rotation = np.linalg.eigh(q.T @ hq)
                        sigma = float(
                            np.linalg.norm((hq @ rotation) - (q @ rotation) * levels, axis=0).max()
                        )
                        overlap = float(abs(witness @ (q @ rotation[:, -1])) ** 2)
                        check.update(sigma=sigma, prior_overlap=overlap)
                        check["eval_seconds"] += perf_counter() - monitor
                        stop = sigma <= config["stop_sigma"] and overlap >= config["stop_overlap"]
                    key = f"s{stage}_i{i}"
                    vectors[key] = np.column_stack([*partial, vec])
                    check.update(key=key, seconds=perf_counter() - start + row["prior_seconds"])
                    stage_info["checks"].append(check)
                    if (
                        config.get("recover")
                        and kind == "adaptive_bt"
                        and witness is not None
                        and "recovery" not in row
                        and i < config["steps"]
                        and check["prior_overlap"] < 0.1
                        and check["sigma"] < 0.25 * (lr / (2 * config["st_factor"]))
                    ):
                        # A small residual with negligible prior overlap signals a
                        # possible wrong eigenstate. Use the same seed and budget.
                        recover(i, "low_overlap")
                    if stop:
                        row["stop"] = "residual_and_prior_overlap"
                        break
            if penalty:
                refs.append(state.freeze())
                assert vec is not None
                partial.append(vec)
        row["parameters"] = sum(a["params"] for a in stages)
        if witness is not None:
            row.setdefault("stop", "budget_unresolved")
    except (RuntimeError, ValueError, ArithmeticError, MemoryError, TimeoutError) as exc:
        row.update(error=f"{type(exc).__name__}: {exc}")
    row.update(seconds=perf_counter() - start + row["prior_seconds"], cpu=process_time() - cpu)
    path = directory / f"{kind}.npz"
    np.savez(path, **vectors)
    row["vectors"] = digest(path)
    save(directory / f"{kind}.json", row)
    print(kind, k, seed, round(row["seconds"], 3), row["error"], flush=True)
    return row


def train(root, output, config, manifest_hash, name, k, seed, *, oracle=None):
    if torch.distributed.is_initialized():
        raise RuntimeError("run independent, single-rank Slurm workers")
    tic = perf_counter()
    _, h, info = prepared(root, manifest_hash, config["max_dimension"])
    pp = root / "proposed.json"
    prior = json.loads(pp.read_text())
    if prior["prepared"] != digest(root / "prepared.json") or prior["manifest"] != manifest_hash:
        raise ValueError("inconsistent proposal")
    witnesses = None
    if "stop_sigma" in config:
        if prior["vectors"] != digest(root / "priors.npz"):
            raise ValueError("changed prior vectors")
        with np.load(root / "priors.npz") as archive:
            witnesses = archive[f"extend_{k}"]
    setup = perf_counter() - tic
    if k not in info["case"]["roots"] or seed not in seeds(config, name, k):
        raise ValueError("not preregistered")
    order = methods(config, name, k, seed) if oracle is None else ["oracle"]
    Random(seed * 101 + k).shuffle(order)
    output.mkdir(exist_ok=False, parents=True)
    warm = dict(config, steps=1)
    # Account for common first-use initialization separately.
    warmup = trial(h, warm, prior, k, seed, "ground", output / "warm")
    entries = {}
    for kind in order:
        witness = None
        if witnesses is not None:
            if kind.startswith(("iid", "penalty")):
                raise ValueError("residual stopping requires an exact single-stage method")
            witness = witnesses[:, 0 if kind == "ground" else 1]
        trial(h, config, prior, k, seed, kind, output, oracle, witness=witness)
        entries[kind] = digest(output / f"{kind}.json")
    save(
        output / "trained.json",
        dict(
            input=digest(pp),
            manifest=manifest_hash,
            name=name,
            root=k,
            seed=seed,
            setup=setup,
            warmup=warmup["seconds"],
            order=order,
            entries=entries,
            oracle=oracle,
        ),
    )


def seeds(config, name, k):
    return config["seeds"] + (config["extra_seeds"] if f"{name}:{k}" in config["primary"] else [])


def freeze(root, output, config, manifest_hash, name):
    files = {}
    prior = root / "proposed.json"
    entries = json.loads(prior.read_text())
    if entries["prepared"] != digest(root / "prepared.json") or entries["vectors"] != digest(
        root / "priors.npz"
    ):
        raise ValueError("changed proposal inputs")
    for k in config["cases"][name]["roots"]:
        for seed in seeds(config, name, k):
            run = f"k{k}-{seed}"
            directory = output / run
            path = directory / "trained.json"
            run_hash = digest(path)
            record = load(path, run_hash)
            if (
                record["manifest"] != manifest_hash
                or record["input"] != digest(prior)
                or record["oracle"] is not None
            ):
                raise ValueError("trial provenance mismatch")
            if (record["name"], record["root"], record["seed"]) != (name, k, seed):
                raise ValueError("trial identity mismatch")
            if set(record["entries"]) != set(methods(config, name, k, seed)):
                raise ValueError("incomplete method grid")
            for kind, sha in record["entries"].items():
                row = load(directory / f"{kind}.json", sha)
                if (row["k"], row["seed"], row["method"]) != (k, seed, kind) or digest(
                    directory / f"{kind}.npz"
                ) != row["vectors"]:
                    raise ValueError("trial identity or columns changed")
            files[run] = run_hash
    seal = dict(manifest=manifest_hash, proposal=digest(prior), runs=files)
    save(output / "frozen.json", seal)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task", choices=["prepare", "propose", "train", "freeze", "score", "oracle", "score-oracle"]
    )
    parser.add_argument("manifest", type=Path)
    parser.add_argument("case")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--root", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = json.loads(args.manifest.read_text())
    sha = digest(args.manifest)
    name = args.case
    inputs = args.manifest.parent / name
    out = args.out / name
    if args.task == "prepare":
        prepare(config["cases"][name], inputs, sha)
    elif args.task == "propose":
        propose(inputs, sha, config["max_dimension"])
    elif args.task == "freeze":
        freeze(inputs, out, config, sha, name)
    elif args.task in ("train", "oracle"):
        k, seed = args.root, args.seed
        if k is None or seed is None:
            parser.error("training requires --root and --seed")
        omega = None
        if args.task == "oracle":
            score = json.loads((out / "scored.json").read_text())
            seal = load(out / "frozen.json", score["seal"])
            if seal["manifest"] != sha or not score["complete"] or seed not in config["seeds"]:
                raise ValueError("oracle requires a scored blind run and a base seed")
            e = score["levels"]
            omega = (e[k - 1] + e[k]) / 2
            out = out / "oracle"
        train(inputs, out / f"k{k}-{seed}", config, sha, name, k, seed, oracle=omega)
    else:
        from _molecular_score import assess

        assess(inputs, out, config, sha, name, args.task == "score-oracle")


if __name__ == "__main__":
    main()
