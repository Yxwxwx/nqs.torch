"""Optimize a fixed-spin set of molecular states using a frozen integral manifest.

Run with `python examples/nes_sa_nnbf.py --config run.json`. The driver accepts
any PyTorch wavefunction with the same public log-amplitude contract. This
example uses independent SA-NNBF heads with one fixed spin expansion.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from nqs_torch import HamiltonianDriver
from nqs_torch._precision.failure import before_collective, coordination_scope
from nqs_torch.checkpoint import (
    load_checkpoint,
    load_checkpoint_metadata,
    load_model_state,
    load_tuple_configurations,
    save_checkpoint,
)
from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import ExcitedVMC
from nqs_torch.estimator import estimate_nes_matrix, estimate_subspace
from nqs_torch.memory import MemoryPolicy
from nqs_torch.models import SpinAdaptedNNBF, StateCollection
from nqs_torch.models.spin import Couple, Spin, prepare_spin_expansion
from nqs_torch.objective import NES
from nqs_torch.optimizer import BoundedSGD, MinSR
from nqs_torch.sampler import GuidedMixture, MeasureSamplerState, NESMetropolis, TupleSamplerState
from nqs_torch.sampler.rules import (
    CompositeRule,
    ConstrainedRule,
    FermionHopRule,
    HamiltonianRule,
    IndependentRule,
    UniformExcitationRule,
)
from nqs_torch.vqs import MultiState


class SpatialMLP(torch.nn.Module):
    """Build real backflow orbitals directly from centered spatial occupations."""

    real_orbitals = True
    rowwise_occupations = True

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
    family = StateCollection(heads)
    family.cuda_graph_safe = backbone == "spatial_mlp" and family.real_amplitudes
    return family


def proposal_rule(H, settings):
    """Build the proposal kernel without changing the sampling target."""
    rules = {
        "single": FermionHopRule,
        "uniform_single": lambda: UniformExcitationRule(include_doubles=False),
        "uniform": UniformExcitationRule,
        "global": ConstrainedRule,
        "hamiltonian": lambda: HamiltonianRule(H),
    }
    names = settings.get("proposal_rules", ("uniform", "global"))
    proposals = tuple(rules[name]() for name in names)
    weights = settings.get("proposal_probabilities")
    if weights is None and len(proposals) == 1:
        return proposals[0]
    return CompositeRule(proposals, probabilities=None if weights is None else tuple(weights))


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
    rule = proposal_rule(H, cfg)
    evaluation = cfg.get("evaluation", {})
    evaluation_rule = rule
    if "proposal_rules" in evaluation:
        evaluation_rule = proposal_rule(H, evaluation)
    elif "proposal_probabilities" in evaluation:
        evaluation_rule = proposal_rule(
            H, {**cfg, "proposal_probabilities": evaluation["proposal_probabilities"]}
        )
    sampler = NESMetropolis(guide=H.space.constrained_proposal, rule=rule, **cfg["sampler"])
    first = cfg["stages"][0]
    cap = cfg.get("max_sgd_displacement")
    rate = first["learning_rate"]
    if (adamw := cfg.get("adamw")) is not None:
        if cap is not None:
            raise ValueError("max_sgd_displacement requires SGD")
        optimizer = torch.optim.AdamW(family.parameters(), lr=rate, **adamw)
    elif cap is not None:
        optimizer = BoundedSGD(family.parameters(), lr=rate, max_displacement=cap)
    else:
        optimizer = torch.optim.SGD(family.parameters(), lr=rate)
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
        objective=NES(energy_reduction="sum", coalesce_tuples=cfg.get("coalesce_tuples", False)),
        optimizer=optimizer,
        preconditioner=MinSR(diag_shift=first["diag_shift"], **cfg["solver"]),
        atomic_step=True,
    )
    return engine, evaluation_rule


def configure_stage(engine, stage):
    state = engine.state
    sampler = state.sampling
    state.n_samples = stage["n_tuples"]
    sampler.sweep_size = stage.get("sweep_size", sampler.sweep_size)
    sampler.n_rethermalize = stage.get("n_rethermalize", sampler.n_rethermalize)
    state.action_method = stage.get("action_method", state.action_method)
    engine.preconditioner = replace(engine.preconditioner, diag_shift=stage["diag_shift"])
    for group in engine.optimizer.param_groups:
        group["lr"] = stage["learning_rate"]


def parameter_sha256(model):
    digest = hashlib.sha256()
    for name, tensor in model.named_parameters():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def extend_measure(batch, more, offset):
    if batch.time_ids is None or more.time_ids is None:
        raise ValueError("balanced Ritz continuation requires ordered Metropolis samples")
    return replace(
        batch,
        configurations=torch.cat((batch.configurations, more.configurations)),
        log_measure=torch.cat((batch.log_measure, more.log_measure)),
        chain_ids=torch.cat((batch.chain_ids, more.chain_ids)),
        time_ids=torch.cat((batch.time_ids, more.time_ids + offset)),
        n_draws_local=len(batch.configurations) + len(more.configurations),
    )


def balanced_component_weights(family, batch, scales, parallel, chunk_size):
    weights = batch.normalized_weights(parallel)
    device = batch.configurations.device

    def terms():
        rows = [
            family(x).real.to(torch.float64)
            for x in batch.configurations.split(chunk_size)
            if len(x)
        ]
        logs = torch.cat(rows) if rows else weights.new_empty((0, len(scales)))
        return (
            2 * (logs - torch.tensor(scales, device=device, dtype=torch.float64))
            + (weights.log() - batch.log_measure)[:, None]
        )

    values = before_collective(terms)
    peaks = parallel.max_(
        values.amax(dim=0) if len(values) else values.new_full((len(scales),), -torch.inf)
    )
    if not bool(torch.isfinite(peaks).all()):
        return None, None
    unit = (values - peaks).exp()
    sums = parallel.sum_(unit.sum(dim=0))
    squares = parallel.sum_(unit.square().sum(dim=0))
    importance_ess = (sums.square() / squares).tolist()
    log_mass = peaks + sums.log()
    coefficients = (-log_mass).softmax(dim=0)
    if not bool((coefficients.isfinite() & (coefficients > 0)).all()):
        return None, importance_ess
    return coefficients.tolist(), importance_ess


def statistics_issues(ritz):
    """Explain why numerical uncertainty cannot be used for a Monte Carlo claim."""
    info = ritz.sampling_diagnostics
    if info.get("statistical_status") == "exact_sum":
        return []
    issues: list[str] = list(info.get("invalid_reasons") or ())
    if info.get("statistical_status") != "valid" and not issues:
        issues.append(info.get("statistical_status") or "missing_status")
    if not bool(ritz.energies.isfinite().all()):
        issues.append("nonfinite_energies")
    errors = ritz.energy_errors
    if errors is None or errors.shape != ritz.energies.shape:
        issues.append("missing_root_errors")
    elif not bool(errors.isfinite().all() & (errors >= 0).all()):
        issues.append("invalid_root_errors")
    return issues


def evaluation_quality(ritz, settings):
    """Keep every failed diagnostic. A resolved measurement can still miss the energy goal."""
    info = ritz.sampling_diagnostics
    issues = ["rank_deficient"] if ritz.rank_deficient else []
    if info.get("statistical_status") == "exact_sum":
        return ("rank_deficient" if issues else "exact_sum"), issues
    repeated = info.get("n_chains_with_multiple_draws", 0)
    if repeated > 0 and info.get("n_static_chains") == repeated:
        issues.append("underresolved_mixing")
    if statistics_issues(ritz):
        issues.append("underresolved_statistics")
    coverage = info.get("ritz_importance_ess") or ()
    maxima = info.get("ritz_max_importance_weight") or ()
    if (
        len(coverage) != len(ritz.energies)
        or len(maxima) != len(ritz.energies)
        or any(not math.isfinite(v) or v < settings["min_ritz_ess"] for v in coverage)
        or any(not math.isfinite(v) or v > settings["max_ritz_weight"] for v in maxima)
    ):
        issues.append("underresolved_coverage")
    halves = info.get("ritz_time_halves")
    drift = None if halves is None else halves.get("root_drift")
    if (
        drift is None
        or len(drift) != len(ritz.energies)
        or any(not math.isfinite(v) or abs(v) > settings["max_ritz_drift_eh"] for v in drift)
    ):
        issues.append("underresolved_drift")
    return (issues[0] if issues else "resolved"), issues


def ritz_report(ritz):
    sum_error = ritz.energy_sum_error
    errors = ritz.energy_errors
    return {
        "ritz_roots_eh": ritz.energies.tolist(),
        "ritz_statistics_issues": statistics_issues(ritz),
        "ritz_se_eh": None if errors is None or not errors.isfinite().all() else errors.tolist(),
        "ritz_rank": ritz.effective_rank,
        "ritz_spin_squared": None if ritz.spin_squared is None else ritz.spin_squared.tolist(),
        "ritz_spin_variances": None
        if ritz.spin_variances is None
        else ritz.spin_variances.tolist(),
        "ritz_sum_se_eh": None
        if sum_error is None or not math.isfinite(sum_error)
        else float(sum_error),
        "ritz_sampling": ritz.sampling_diagnostics,
    }


@torch.no_grad()
def evaluate_balanced(engine, rule, settings):
    H, family = engine.H, engine.state.model
    parallel = engine.state.parallel
    device = engine.state.device
    chunk_size = engine.state.chunk_size
    seed = settings["seed"]
    options: dict[str, Any] = dict(
        mode="metropolis", guide=H.space.constrained_proposal, rule=rule, **settings["sampler"]
    )
    chain_count = settings["sampler"]["n_chains"]
    n_pilot = settings["pilot_rows"]
    n_production = settings["n_physical_rows"]
    supplement = settings.get("supplement_rows", 0)
    min_pilot_ess = settings["min_pilot_ess"]
    if (
        min(n_pilot, n_production) <= 0
        or supplement < 0
        or any(n % (chain_count * parallel.size) for n in (n_pilot, n_production, supplement))
    ):
        raise ValueError("balanced Ritz sample budgets must contain whole sweeps on all ranks")

    def draw(sampler, n_rows, generator, state=None):
        _, local = parallel.partition(n_rows)
        return sampler.sample_measure(
            H.space,
            family,
            n_samples=local,
            generator=generator,
            state=state,
            parallel=parallel,
            chunk_size=chunk_size,
        )

    started = perf_counter()
    pilot_rng = torch.Generator(device=device).manual_seed((seed + 2 * parallel.rank) % (1 << 64))
    production_rng = torch.Generator(device=device).manual_seed(
        (seed + 1_000_019 + 2 * parallel.rank) % (1 << 64)
    )
    used_supplement = None
    with coordination_scope(parallel, device):
        training_chains = engine.state.sampler_state
        has_chains = isinstance(training_chains, TupleSamplerState) and bool(
            len(training_chains.configurations)
        )
        start_state = None
        fixed_options = {}
        if int(parallel.sum_(torch.tensor(int(has_chains), device=device))) == parallel.size:
            assert isinstance(training_chains, TupleSamplerState)
            rows = training_chains.configurations.flatten(0, 1)
            starts = rows[torch.arange(chain_count, device=device) % len(rows)]

            def start_peaks():
                peaks = [
                    family(x).real.to(torch.float64).amax(dim=0) for x in starts.split(chunk_size)
                ]
                return torch.stack(peaks).amax(dim=0)

            peaks = before_collective(start_peaks)
            peaks = parallel.max_(peaks)
            if bool(peaks.isfinite().all()):
                start_state = MeasureSamplerState(configurations=starts)
                fixed_options["fixed_component_log_scales"] = peaks.tolist()

        def start_measure(sampler, n_rows, generator):
            state = start_state
            if state is not None:
                # The archived rows provide starts. Only new draws after burn-in enter the estimate.
                state, _ = sampler.warmup_measure(
                    H.space,
                    family,
                    n_sweeps=sampler.n_discard,
                    generator=generator,
                    state=state,
                    parallel=parallel,
                    chunk_size=chunk_size,
                )
            return draw(sampler, n_rows, generator, state)

        pilot = GuidedMixture(**options, **fixed_options)
        pilot_batch, pilot_state = start_measure(pilot, n_pilot, pilot_rng)
        scales = pilot.diagnostics["component_log_scales"]
        coefficients, pilot_ess = balanced_component_weights(
            family, pilot_batch, scales, parallel, chunk_size
        )
        initial_pilot_ess = pilot_ess
        fit_rows = n_pilot
        if supplement and (
            coefficients is None or pilot_ess is None or min(pilot_ess) < min_pilot_ess
        ):
            if coefficients is not None and supplement >= min_pilot_ess:
                # Use a noisy first fit only to propose a better pilot. Draw again
                # under its own measure and never pool the two normalizations.
                retry = GuidedMixture(
                    component_weights=coefficients, fixed_component_log_scales=scales, **options
                )
                pilot_batch, _ = start_measure(retry, supplement, pilot_rng)
                fit_rows = supplement
            else:
                fixed_pilot = GuidedMixture(fixed_component_log_scales=scales, **options)
                more, _ = draw(fixed_pilot, supplement, pilot_rng, pilot_state)
                pilot_batch = extend_measure(
                    pilot_batch, more, n_pilot // (chain_count * parallel.size)
                )
                fit_rows += supplement
            coefficients, pilot_ess = balanced_component_weights(
                family, pilot_batch, scales, parallel, chunk_size
            )
            n_pilot += supplement
            used_supplement = "pilot"
        report = {
            "pilot_rows": n_pilot,
            "pilot_fit_rows": fit_rows,
            "initial_pilot_importance_ess": initial_pilot_ess,
            "pilot_importance_ess": pilot_ess,
            "component_log_scales": scales,
            "component_weights": coefficients,
            "guide_strength": pilot.guide_strength,
            "chain_initialization": "training_rows" if start_state is not None else "guide",
            "supplement_used": used_supplement,
        }
        if coefficients is None or pilot_ess is None or min(pilot_ess) < min_pilot_ess:
            return {
                **report,
                "evaluation_status": "underresolved_coverage",
                "evaluation_issues": ["underresolved_coverage"],
                "seconds": perf_counter() - started,
            }
        sampler = GuidedMixture(
            component_weights=coefficients, fixed_component_log_scales=scales, **options
        )
        production, production_state = start_measure(sampler, n_production, production_rng)
        action = settings.get("action", {})

        def score(batch):
            return estimate_subspace(
                H,
                states=family,
                sampling=batch,
                measure_spin=True,
                seed=seed + 2_000_039,
                parallel=parallel,
                chunk_size=chunk_size,
                n_jackknife_blocks=settings["n_blocks"],
                **action,
            )

        ritz = score(production)
        evaluation_status, issues = evaluation_quality(ritz, settings)
        reference = settings.get("reference_energies_eh")
        if (
            supplement
            and used_supplement is None
            and reference is not None
            and evaluation_status == "resolved"
            and ritz.energy_errors is not None
        ):
            thresholds = torch.tensor(reference, device=device, dtype=ritz.energies.dtype)
            margin = (ritz.energies - thresholds).abs() - settings["accuracy_gate_eh"]
            if bool(
                (margin.abs() <= 2 * ritz.energy_errors).any()
                and (margin <= 2 * ritz.energy_errors).all()
            ):
                more, _ = draw(sampler, supplement, production_rng, production_state)
                production = extend_measure(
                    production, more, n_production // (chain_count * parallel.size)
                )
                n_production += supplement
                ritz = score(production)
                evaluation_status, issues = evaluation_quality(ritz, settings)
                used_supplement = "production"
    return {
        **report,
        "supplement_used": used_supplement,
        "evaluation_status": evaluation_status,
        "evaluation_issues": issues,
        "production_rows": n_production,
        "action": action,
        **ritz_report(ritz),
        "ritz_variances": None if ritz.variances is None else ritz.variances.tolist(),
        "ritz_nes_direct_real_eh": None
        if ritz.nes_direct_eigenvalues is None
        else ritz.nes_direct_eigenvalues.real.tolist(),
        "ritz_nes_direct_imag_eh": None
        if ritz.nes_direct_eigenvalues is None
        else ritz.nes_direct_eigenvalues.imag.tolist(),
        "seconds": perf_counter() - started,
    }


def evaluate(engine, rule, settings):
    if "pilot_rows" in settings:
        return evaluate_balanced(engine, rule, settings)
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
        **ritz_report(ritz),
        "seconds": perf_counter() - start,
    }


def proposal_support(H, walkers, table, directory, device):
    """Read a frozen pilot bank or use the archived configurations and their neighbors."""
    cap = table["max_rows"]
    if type(cap) is not int or cap < 1:
        raise ValueError("max_rows must be a positive integer")
    if (bank := table.get("support")) is not None:
        path = directory / bank["path"]
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != bank["sha256"]:
                raise ValueError("proposal support SHA256 mismatch")
        data = np.load(path, allow_pickle=False, mmap_mode="r")
        if isinstance(data, np.lib.npyio.NpzFile):
            data.close()
            raise ValueError("proposal support must be a single .npy array")
        if data.dtype != np.int64 or data.ndim != 2 or data.shape[1] != len(H.space.dims):
            raise ValueError("proposal support must contain int64 configurations [N,L]")
        if len(data) > cap:
            raise MemoryError("independent proposal exceeds max_rows")
        return torch.tensor(data, device=device)
    support = walkers.flatten(0, 1).unique(dim=0)
    if len(support) > cap:
        raise MemoryError("independent proposal exceeds max_rows")
    for block in support.split(8):
        neighbors = H.connections(block).states
        support = torch.cat((support, neighbors)).unique(dim=0)
        if len(support) > cap:
            raise MemoryError("independent proposal exceeds max_rows")
    return support


@torch.no_grad()
def initialize_from(engine, source, origin, *, resume=False, directory=None):
    """Start a new protocol from weights and, optionally, archived tuple coordinates."""
    table = origin.get("independent_proposal")
    if resume and table is None:
        return None
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != origin["sha256"]:
            raise ValueError("recovery checkpoint SHA256 mismatch")
    use_walkers = origin.get("use_checkpoint_walkers", False)
    if not isinstance(use_walkers, bool):
        raise ValueError("use_checkpoint_walkers must be a boolean")
    state = engine.state
    state.model.load_state_dict(load_model_state(source))
    if not use_walkers and table is None:
        return None
    sampler = state.sampling
    if sampler.mode != "born":
        raise ValueError("archived NES starts require Born sampling")
    bank = None
    if (use_walkers and not resume) or (table is not None and table.get("support") is None):
        bank = load_tuple_configurations(source).to(state.device)
        if bank.shape[1:] != (state.model.n_states, len(engine.H.space.dims)):
            raise ValueError("source walker shape does not match the state count and sites")
        engine.H.space.check(bank.flatten(0, 1))
    report: dict[str, Any] = dict(
        source_sha256=origin["sha256"],
        available_tuples=len(bank) if bank is not None else None,
        start="resume" if resume else ("checkpoint" if use_walkers else "sector"),
    )
    if table is not None:
        # A fixed proposal must be reconstructed from the original source on resume.
        # Current training weights must never change its density mid-chain.
        support = proposal_support(engine.H, bank, table, directory or source.parent, state.device)
        probability = float(table.get("table_probability", 0.5))
        rule = IndependentRule.from_model(
            engine.H.space,
            support,
            state.model,
            chunk_size=table.get("chunk_size", 4096),
            table_probability=probability,
        )
        # Mix whole MH transitions. The independent transition itself still
        # uses the full table/sector density in its Hastings correction.
        share = float(table.get("rule_probability", 1.0))
        if not 0 < share <= 1:
            raise ValueError("rule_probability must lie in (0, 1]")
        sampler.rule = (
            rule if share == 1 else CompositeRule((rule, sampler.rule), (share, 1 - share))
        )
        report.update(
            table_sha256=rule.fingerprint(),
            table_rows=len(support),
            table_probability=probability,
            rule_probability=share,
        )
        if table.get("support") is not None:
            report["support_sha256"] = table["support"]["sha256"]
    if use_walkers and not resume:
        assert bank is not None
        offset = state.parallel.rank * sampler.n_chains
        indices = (torch.arange(sampler.n_chains, device=state.device) + offset) % len(bank)
        state.sampler_state = TupleSamplerState(configurations=bank[indices])
    return report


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
    for stage in stages:
        if "final_learning_rate" in stage and not (
            0 < stage["learning_rate"] < float("inf")
            and 0 < stage["final_learning_rate"] < float("inf")
        ):
            raise ValueError("a geometric learning-rate schedule needs finite positive rates")
    fingerprint = hashlib.sha256(json.dumps((manifest, cfg), sort_keys=True).encode()).hexdigest()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "state.chk"
    if checkpoint.exists() and not args.resume:
        raise FileExistsError(f"checkpoint already exists at {checkpoint}; use --resume")
    engine, rule = build_run(cfg, manifest, integrals, device=device, parallel=parallel)
    # Resolve each stage from the original run settings, including on resume.
    # Keep the fingerprint tied to the unmodified input file.
    defaults = {
        "sweep_size": engine.state.sampling.sweep_size,
        "n_rethermalize": engine.state.sampling.n_rethermalize,
        "action_method": engine.state.action_method,
    }
    stages = [defaults | stage for stage in stages]
    for stage in stages:
        for key, minimum in (("sweep_size", 1), ("n_rethermalize", 0)):
            if type(stage[key]) is not int or stage[key] < minimum:
                raise ValueError(f"{key} must be an integer >= {minimum}")
        if stage["action_method"] not in ("exact", "semistochastic", "direct"):
            raise ValueError("action_method must be 'exact', 'semistochastic' or 'direct'")
    origin = cfg.get("initialize_from")
    recovery = None
    if origin is not None:
        source = (config_path.parent / origin["path"]).resolve()
        with coordination_scope(parallel, device):
            recovery = before_collective(
                initialize_from,
                engine,
                source,
                origin,
                resume=args.resume,
                directory=config_path.parent,
            )
        if recovery and "table_sha256" in recovery:
            digest = recovery["table_sha256"]
            expected = parallel.broadcast_object(digest)
            if parallel.max_(torch.tensor(int(digest != expected), device=device)):
                raise ValueError("proposal tables differ across ranks")
            fingerprint = hashlib.sha256((fingerprint + digest).encode()).hexdigest()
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
            stalled = current_hash == previous_hash
            log(
                dict(
                    event="no_parameter_progress" if stalled else "parameter_progress",
                    from_iteration=previous_iteration,
                    iteration=engine.iteration,
                    parameters_sha256=current_hash,
                )
            )
            if stalled and cfg.get("stop_on_no_parameter_progress", False):
                raise RuntimeError("parameters unchanged since the previous checkpoint")
        monitored = engine.iteration, current_hash

    def check_progress():
        if monitor_updates:
            with coordination_scope(parallel, device):
                before_collective(record_parameter_progress)

    def save():
        save_checkpoint(engine, checkpoint, fingerprint=fingerprint)
        check_progress()

    def stage_at(it):
        start = 0
        for stage in stages:
            if it < stage["until"]:
                return start, stage
            start = stage["until"]
        raise ValueError("iteration exceeds the configured training stages")

    if args.resume:
        saved = load_checkpoint_metadata(checkpoint)
        _, saved_stage = stage_at(max(0, saved["iteration"] - 1))
        configure_stage(engine, saved_stage)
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
            restored_parameters_sha256=parameter_sha256(engine.state.model)
            if args.resume
            else None,
            recovery_origin=origin,
            recovery_sampling=recovery,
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
        start, stage = stage_at(iteration)
        if iteration == start:
            configure_stage(engine, stage)
            warmup = stage.get("warmup_sweeps", 0)
            if iteration == 0 and recovery and recovery["start"] == "checkpoint":
                # The first regular draw will already discard n_rethermalize sweeps.
                warmup = max(warmup, engine.state.sampling.n_discard - stage["n_rethermalize"])
            if warmup:
                warm_start = perf_counter()
                info = engine.state.warmup_chains(warmup)
                log(
                    dict(
                        event="warmup",
                        iteration=iteration,
                        seconds=perf_counter() - warm_start,
                        **info,
                    )
                )

        if "final_learning_rate" in stage:
            fraction = (iteration + 1 - start) / (stage["until"] - start)
            rate = (
                stage["learning_rate"] ** (1 - fraction) * stage["final_learning_rate"] ** fraction
            )
            for group in engine.optimizer.param_groups:
                group["lr"] = rate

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
        payload["learning_rate"] = engine.optimizer.param_groups[0]["lr"]
        payload["action_method"] = engine.state.action_method
        payload["sweep_size"] = engine.state.sampling.sweep_size
        payload["n_rethermalize"] = engine.state.sampling.n_rethermalize
        payload["raw_tuples_global"] = engine.state.n_samples
        payload["retained_physical_rows_global"] = engine.state.n_samples * manifest["n_states"]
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
