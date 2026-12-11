"""Optimize a fixed-spin set of molecular states using a frozen integral manifest.

Run with `python examples/nes_sa_nnbf.py --config run.json`. The driver accepts
any PyTorch wavefunction with the same public log-amplitude contract. This
example uses independent SA-NNBF heads with one fixed spin expansion.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist

from nqs_torch import HamiltonianDriver
from nqs_torch._precision.failure import before_collective, coordination_scope
from nqs_torch.checkpoint import load_checkpoint, load_checkpoint_metadata, save_checkpoint
from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import ExcitedVMC
from nqs_torch.estimator import estimate_nes_matrix, estimate_subspace
from nqs_torch.memory import MemoryPolicy
from nqs_torch.models import SpinAdaptedNNBF, StateCollection
from nqs_torch.models.spin import Couple, Spin, prepare_spin_expansion
from nqs_torch.objective import NES
from nqs_torch.optimizer import BoundedSGD, MinSR
from nqs_torch.sampler import GuidedMixture, NESMetropolis
from nqs_torch.sampler.rules import (
    CompositeRule,
    ConstrainedRule,
    FermionHopRule,
    UniformExcitationRule,
)
from nqs_torch.vqs import MultiState


class SpatialMLP(torch.nn.Module):
    """Build real backflow orbitals directly from centered spatial occupations."""

    real_orbitals = True

    def __init__(self, n_sites, columns, n_sets, hidden_sizes):
        super().__init__()
        shape = (n_sets, n_sites, columns)
        widths = (n_sites, *hidden_sizes, n_sets * n_sites * columns)
        layers = []
        for left, right in zip(widths[:-1], widths[1:], strict=True):
            layers.extend(
                (torch.nn.Linear(left, right, dtype=torch.float64, device="cpu"), torch.nn.SiLU())
            )
        self.net = torch.nn.Sequential(*layers[:-1], torch.nn.Unflatten(-1, shape))

    def forward(self, occupations):
        return self.net(2 * (occupations.to(torch.float64) - 1))


def build_states(space, cfg, manifest, device):
    model_cfg = manifest["ansatz"]
    ms2 = manifest["two_sz"]
    backbone = model_cfg.get("backbone", "embedding")
    if backbone not in {"embedding", "spatial_mlp"}:
        raise ValueError(f"unknown SA-NNBF backbone {backbone!r}")
    left, right, two_s = model_cfg["spin_tree"]
    tree = Couple(Spin(left), Spin(right), two_s)
    if two_s != manifest["two_s"]:
        raise ValueError("spin tree target does not match the manifest")
    representation = model_cfg["representation"]
    if representation == "auto":
        representation = "hole" if manifest["n_electrons"] > len(space.dims) else "electron"
    active_ms2 = -ms2 if representation == "hole" else ms2
    plan = prepare_spin_expansion(
        tree.slots,
        two_s=two_s,
        two_sz=active_ms2,
        spin_tree=tree,
        decomposition=cfg["decomposition"],
        representation=representation,
    )

    heads = []
    for root in range(manifest["n_states"]):
        torch.manual_seed(cfg["seed"] + root)
        orbital_net = None
        if backbone == "spatial_mlp":
            columns = tree.slots + model_cfg.get("n_core_pairs", 0)
            orbital_net = SpatialMLP(
                len(space.dims), columns, model_cfg["n_orbital_sets"], model_cfg["hidden_sizes"]
            )
        heads.append(
            SpinAdaptedNNBF(
                space,
                backbone=orbital_net,
                two_s=two_s,
                two_sz=ms2,
                spin_tree=tree,
                spin_expansion=plan,
                decomposition=plan.decomposition,
                representation=representation,
                hidden_sizes=tuple(model_cfg["hidden_sizes"]),
                n_orbital_sets=model_cfg["n_orbital_sets"],
                n_core_pairs=model_cfg.get("n_core_pairs", 0),
                dtype=torch.float64,
                device=device,
            )
        )
    return StateCollection(heads)


def build_run(cfg, manifest, integrals, *, device, parallel):
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    ne, ms2 = manifest["n_electrons"], manifest["two_sz"]
    driver.initialize_system(manifest["n_sites"], target=driver.Q(ne, ms2))
    with np.load(integrals, allow_pickle=False) as arrays:
        ecore = float(arrays["ecore"])
        if ecore != float(manifest["ecore"]):
            raise ValueError(f"unexpected Hamiltonian constant {ecore}")
        H = driver.get_qc_hamiltonian(h1e=arrays["h1e"], g2e=arrays["g2e"], ecore=ecore)
    family = build_states(H.space, cfg, manifest, device)
    rules = {"single": FermionHopRule, "uniform": UniformExcitationRule, "global": ConstrainedRule}
    proposal_names = cfg.get("proposal_rules", ("uniform", "global"))
    rule = CompositeRule(
        tuple(rules[name]() for name in proposal_names),
        probabilities=tuple(cfg["proposal_probabilities"]),
    )
    sampler = NESMetropolis(guide=H.space.constrained_proposal, rule=rule, **cfg["sampler"])
    first = cfg["stages"][0]
    cap = cfg.get("max_sgd_displacement")
    optimizer = (
        torch.optim.SGD(family.parameters(), lr=first["learning_rate"])
        if cap is None
        else BoundedSGD(family.parameters(), lr=first["learning_rate"], max_displacement=cap)
    )
    state = MultiState(
        H.space,
        model=family,
        sampling=sampler,
        n_samples=first["n_tuples"],
        seed=cfg["sampler_seed"],
        device=device,
        parallel=parallel,
        chunk_size=cfg["chunk_size"],
        memory=MemoryPolicy(budget_bytes=cfg["budget_bytes"]),
        **cfg["action"],
    )
    engine = ExcitedVMC(
        H,
        state=state,
        objective=NES(energy_reduction="sum"),
        optimizer=optimizer,
        preconditioner=MinSR(diag_shift=first["diag_shift"], **cfg["solver"]),
        atomic_step=True,
    )
    return engine, rule


def configure_stage(engine, stage):
    engine.state.n_samples = stage["n_tuples"]
    engine.preconditioner = replace(engine.preconditioner, diag_shift=stage["diag_shift"])
    for group in engine.optimizer.param_groups:
        group["lr"] = stage["learning_rate"]


def parameter_sha256(model):
    digest = hashlib.sha256()
    for name, tensor in model.named_parameters():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def evaluate(engine, rule, settings):
    H, family = engine.H, engine.state.model
    guide = H.space.constrained_proposal
    sampler_settings = settings["sampler"]
    common = dict(states=family, parallel=engine.state.parallel, chunk_size=engine.state.chunk_size)
    start = perf_counter()
    matrix = estimate_nes_matrix(
        H,
        sampling=NESMetropolis(
            mode="born",
            guide=guide,
            rule=rule,
            **sampler_settings,
        ),
        n_tuples=settings["n_tuples"],
        n_blocks=settings["n_blocks"],
        seed=settings["seed"],
        **common,
    )
    ritz = estimate_subspace(
        H,
        sampling=GuidedMixture(mode="metropolis", guide=guide, rule=rule, **sampler_settings),
        measure_spin=True,
        require_full_rank=True,
        n_samples=settings["n_physical_rows"],
        n_jackknife_blocks=settings["n_blocks"],
        seed=settings["seed"] + 1_000_019,
        **common,
    )
    assert ritz.spin_squared is not None and ritz.spin_variances is not None
    return {
        "matrix_roots_real_eh": matrix.eigenvalues.real.tolist(),
        "matrix_roots_imag_eh": matrix.eigenvalues.imag.tolist(),
        "matrix_se_eh": None if matrix.energy_errors is None else matrix.energy_errors.tolist(),
        "matrix_relative_eigen_residual": matrix.relative_eigen_residual,
        "matrix_eigenvector_condition": matrix.eigenvector_condition,
        "matrix_block_sizes": matrix.block_sizes,
        "matrix_block_means_real": matrix.block_matrices.real.tolist(),
        "matrix_block_means_imag": matrix.block_matrices.imag.tolist(),
        "matrix_block_acceptance": matrix.acceptance_rates,
        "ritz_roots_eh": ritz.energies.tolist(),
        "ritz_se_eh": None if ritz.energy_errors is None else ritz.energy_errors.tolist(),
        "ritz_rank": ritz.effective_rank,
        "ritz_spin_squared": ritz.spin_squared.tolist(),
        "ritz_spin_variances": ritz.spin_variances.tolist(),
        "ritz_sampling": ritz.sampling_diagnostics,
        "seconds": perf_counter() - start,
    }


def run(args, device, parallel, *, monitor_updates=False):
    started = perf_counter()
    config_path = Path(args.config).resolve()
    cfg = json.loads(config_path.read_text())
    manifest_path = config_path.parent / cfg["input_manifest"]
    manifest = json.loads(manifest_path.read_text())
    integrals = manifest_path.parent / manifest["integrals"]
    if not integrals.is_file():
        integrals = manifest_path.parent.parent / manifest["integrals"]
    if hashlib.sha256(integrals.read_bytes()).hexdigest() != manifest["npz_sha256"]:
        raise ValueError("frozen integral SHA256 mismatch")
    stages = cfg["stages"]
    if (
        not stages
        or any(s["until"] <= 0 for s in stages)
        or any(a["until"] >= b["until"] for a, b in zip(stages[:-1], stages[1:], strict=True))
    ):
        raise ValueError("training stages must have positive, increasing end steps")
    if cfg["checkpoint_interval"] < 1:
        raise ValueError("checkpoint_interval must be positive")
    fingerprint = hashlib.sha256(json.dumps((manifest, cfg), sort_keys=True).encode()).hexdigest()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "state.chk"
    if checkpoint.exists() and not args.resume:
        raise FileExistsError(f"checkpoint already exists at {checkpoint}; use --resume")
    engine, rule = build_run(cfg, manifest, integrals, device=device, parallel=parallel)
    initial_sha256 = parameter_sha256(engine.state.model)

    def log(payload):
        with (output / f"rank-{parallel.rank}.jsonl").open("a") as file:
            print(json.dumps(payload), file=file, flush=True)

    monitored: tuple[int, str] | None = None

    def record_parameter_progress():
        nonlocal monitored
        if parallel.rank != 0 or (monitored is not None and monitored[0] == engine.iteration):
            return
        current_hash = (
            initial_sha256
            if monitored is None and not args.resume
            else parameter_sha256(engine.state.model)
        )
        if monitored is not None:
            previous_iteration, previous_hash = monitored
            log(
                dict(
                    event="no_parameter_progress"
                    if current_hash == previous_hash
                    else "parameter_progress",
                    from_iteration=previous_iteration,
                    iteration=engine.iteration,
                    parameters_sha256=current_hash,
                )
            )
        monitored = engine.iteration, current_hash

    def check_progress():
        if monitor_updates:
            with coordination_scope(parallel, device):
                before_collective(record_parameter_progress)

    def save():
        save_checkpoint(engine, checkpoint, fingerprint=fingerprint)
        check_progress()

    def stage_at(it):
        return next(s for s in stages if it < s["until"])

    if args.resume:
        saved = load_checkpoint_metadata(checkpoint)
        configure_stage(engine, stage_at(max(0, saved["iteration"] - 1)))
        load_checkpoint(engine, checkpoint, fingerprint=fingerprint)
    check_progress()

    log(
        dict(
            event="start",
            iteration=engine.iteration,
            fingerprint=fingerprint,
            job=os.environ.get("SLURM_JOB_ID"),
            case=manifest["case"],
            ranks=parallel.size,
            device=str(device),
            gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            torch_version=torch.__version__,
            cuda_version=torch.version.cuda,
            parameters=sum(p.numel() for p in engine.state.model.parameters()),
            initialized_parameters_sha256=initial_sha256,
            seconds=perf_counter() - started,
        )
    )
    stop = stages[-1]["until"] if args.stop_at is None else args.stop_at
    if not engine.iteration <= stop <= stages[-1]["until"]:
        raise ValueError(
            "stop step must lie between the saved iteration and the end of the schedule"
        )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    while engine.iteration < stop:
        iteration = engine.iteration
        stage = stage_at(iteration)
        if iteration == 0 or any(iteration == s["until"] for s in stages[:-1]):
            configure_stage(engine, stage)
            if stage.get("warmup_sweeps", 0):
                warm_start = perf_counter()
                info = engine.state.warmup_chains(stage["warmup_sweeps"])
                log(
                    dict(
                        event="warmup",
                        iteration=iteration,
                        seconds=perf_counter() - warm_start,
                        **info,
                    )
                )

        if iteration + 1 == args.profile_step:
            activities = [torch.profiler.ProfilerActivity.CPU]
            if device.type == "cuda":
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            with torch.profiler.profile(activities=activities, profile_memory=True) as profile:
                record = engine.step()
            profile.export_chrome_trace(str(output / f"profile-rank-{parallel.rank}.json"))
            event = "profiled_step"
        else:
            record = engine.step(diagnostics=True)
            event = "step"
        payload: dict[str, object] = dict(event=event, **asdict(record))
        if isinstance(engine.optimizer, BoundedSGD):
            payload["sgd_displacement"] = engine.optimizer.last_displacement
        log(payload)
        if engine.iteration % cfg["checkpoint_interval"] == 0:
            save()
    save()

    if "evaluation" in cfg and (stop == stages[-1]["until"] or args.evaluate):
        log(dict(event="evaluation", **evaluate(engine, rule, cfg["evaluation"])))
    log(dict(event="complete", iteration=engine.iteration, seconds=perf_counter() - started))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-at", type=int)
    parser.add_argument("--evaluate", action="store_true", help="Evaluate even at a partial stop.")
    parser.add_argument(
        "--monitor-updates",
        action="store_true",
        help="Log whether trainable parameters changed between saved checkpoints.",
    )
    parser.add_argument("--profile-step", type=int)
    args = parser.parse_args()
    rank = int(os.environ.get("LOCAL_RANK", 0))
    use_cuda = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
    device = torch.device("cuda", rank) if use_cuda else torch.device("cpu")
    if use_cuda:
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
    if int(os.environ.get("WORLD_SIZE", 1)) > 1:
        dist.init_process_group("nccl" if use_cuda else "gloo")
    try:
        run(
            args,
            device,
            SampleParallel(dist.group.WORLD if dist.is_initialized() else None),
            monitor_updates=args.monitor_updates,
        )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
