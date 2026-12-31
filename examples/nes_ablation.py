"""One cold arm of a matched equal-weight three-root SA-NNBF comparison.

    for arm in RT RM QT QM; do
        python examples/nes_ablation.py "$arm" --out "results/$arm"
    done

R/Q selects real interpolation or spin quadrature. T/M selects the tuple
or marginal Born estimator. Each new directory holds the effective settings,
committed update timings, independent audits and a final checkpoint.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.utils import parameters_to_vector

from nqs_torch import HamiltonianDriver
from nqs_torch.checkpoint import save_checkpoint
from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import ExcitedVMC
from nqs_torch.estimator import reference_overlap
from nqs_torch.models import SpinAdaptedNNBF, StateCollection
from nqs_torch.models.spin import Couple, Spin
from nqs_torch.objective import NES
from nqs_torch.optimizer import MinSR, solve_natural_gradient
from nqs_torch.runtime import runtime_info
from nqs_torch.sampler import ExactSum, GuidedMixture, NESMetropolis
from nqs_torch.sampler.rules import CompositeRule, SpinExchangeRule, UniformExcitationRule
from nqs_torch.vqs import MultiState


def integrals(path):
    if path is None:
        h = -np.diag(np.ones(3), 1)
        g = np.zeros((4,) * 4)
        i = np.arange(4)
        g[i, i, i, i] = 4
        return h + h.T, g, 4, 0.0, None
    with np.load(path, allow_pickle=False) as data:
        return (
            data["h"],
            data["g"],
            int(data["nelec"]),
            float(data["ecore"]),
            data.get("orbital_seed"),
        )


def build(args, parallel, device):
    """Create the same three trainable heads, random streams and workload in every arm."""
    cuda = device.type == "cuda"
    h, g, ne, core, orbitals = integrals(args.input)
    active = min(ne, 2 * len(h) - ne)
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(len(h), target=driver.Q(ne, args.two_s))
    H = driver.get_qc_hamiltonian(h1e=h, g2e=g, ecore=core)
    exact = args.audit_samples == 0
    if exact and H.index.dimension > 10000:
        raise ValueError("use --audit-samples for sectors larger than 10,000 rows")
    decomposition = "spin_quadrature" if args.arm[0] == "Q" else "real_interpolation"
    estimator = "marginal" if args.arm[1] == "M" else "tuple"
    tree = Couple(Spin(active // 2), Spin(active - active // 2), args.two_s)
    heads = []
    for i in range(3):
        torch.manual_seed(args.seed + i)
        heads.append(
            SpinAdaptedNNBF(
                H.space,
                two_s=args.two_s,
                two_sz=args.two_s,
                spin_tree=tree,
                hidden_sizes=(args.width,),
                n_orbital_sets=args.sets,
                decomposition=decomposition,
                dtype=torch.float64,
                memory_budget_bytes=4 << 30 if cuda else None,
            )
        )
    model = StateCollection(heads).to(device)
    # A shared open-shell orbital seed may come from the input integrals.
    if orbitals is not None:
        if (
            orbitals.shape != (len(h), active)
            or np.iscomplexobj(orbitals)
            or not np.isfinite(orbitals).all()
        ):
            raise ValueError("expected finite real orbital_seed[sites, active slots]")
        with torch.no_grad():
            for head in heads:
                layer = head.backbone[-2]
                layer.weight.mul_(0.2)
                layer.bias.mul_(0.2).view(-1, *orbitals.shape).add_(
                    torch.as_tensor(orbitals, device=device)
                )
    model.cuda_graph_safe = True
    params = parameters_to_vector(model.parameters()).detach().cpu().numpy()
    moves = CompositeRule(
        (UniformExcitationRule(include_doubles=False), SpinExchangeRule()), probabilities=(0.9, 0.1)
    )
    sampler = NESMetropolis(
        mode="born",
        rule=moves,
        replica_order="random",
        guide_jump_prob=0.0,
        n_chains=args.tuples // parallel.size,
        n_discard=128,
        n_rethermalize=12,
    )
    state = MultiState(
        H.space,
        model=model,
        sampling=sampler,
        n_samples=args.tuples,
        parallel=parallel,
        seed=args.seed + 3,
        action_method="systematic" if args.threshold else "exact",
        action_threshold=args.threshold,
        action_draws=args.draws,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0, eps=2e-8)
    solver = MinSR(diag_shift=0.01, solver=args.solver)
    pool = estimator == "marginal" and args.coalesce_rows
    loop = ExcitedVMC(
        H,
        state=state,
        objective=NES(born_estimator=estimator, coalesce_rows=pool),
        optimizer=opt,
        preconditioner=solver,
    )
    config = dict(
        vars(args),
        input=hashlib.sha256(args.input.read_bytes()).hexdigest() if args.input else "Hubbard4-U4",
        reference=hashlib.sha256(args.reference.read_bytes()).hexdigest()
        if args.reference
        else None,
        initial=hashlib.sha256(params.tobytes()).hexdigest(),
        parameters=params.size,
        orbital_seed=orbitals is not None,
        terms=heads[0].n_spin_terms,
        decomposition=decomposition,
        estimator=estimator,
        ranks=parallel.size,
        dtype=str(params.dtype),
        hardware=torch.cuda.get_device_name(device) if cuda else "cpu",
        torch=torch.__version__,
        script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    del config["out"]
    return loop, moves, config


def digest(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def audit(loop, moves, args, step):
    """Resolve the physical roots separately from the training tuples."""
    state = loop.state
    H, parallel, device = loop.H, state.parallel, state.device
    exact = args.audit_samples == 0
    seed = args.seed + 10_000_000 + step * 4 * parallel.size
    energies = table = None
    if args.reference:
        with np.load(args.reference, allow_pickle=False) as ref:
            energies = ref["energies"][:3]
            if "table" in ref:
                table = torch.as_tensor(ref["table"][:, :3], device=device)
    report = loop.audit(
        sampling=ExactSum()
        if exact
        else GuidedMixture(
            rule=moves, guide_jump_prob=0.0, n_chains=64, sweep_size=4, n_discard=256
        ),
        n_samples=None if exact else args.audit_samples,
        seed=seed,
        measure_spin=True,
        require_full_rank=True,
        action_method="exact" if exact else state.action_method,
        action_threshold=0.0 if exact else state.action_threshold,
        action_draws=state.action_draws,
        reference_energies=energies,
        tolerance=args.tol if energies is not None else None,
        retain_observations=table is not None or step == args.steps,
    )
    est = report.estimate
    assert est.spin_squared is not None
    angles = None
    if table is not None:
        assert est.observations is not None
        ix = H.index.rank(est.observations.batch.configurations)
        angles = reference_overlap(est, table[ix], parallel=parallel).principal_cosines.tolist()
    if step == args.steps:
        obs = est.observations
        assert obs is not None
        torch.save(
            dict(
                x=obs.batch.configurations,
                log_measure=obs.batch.log_measure,
                weights=obs.weights,
                chains=obs.batch.chain_ids,
                times=obs.batch.time_ids,
                amplitudes=obs.amplitudes,
                actions=obs.actions,
                independent=obs.independent_actions,
                scales=est.log_scales,
                coefficients=est.eigenvectors,
                replicas=est.jackknife_energies,
                covariance=report.root_covariance,
            ),
            args.out / f"audit-{parallel.rank}.pt",
        )
    return dict(
        step=step,
        seed=seed,
        values=report.values.tolist(),
        s2=est.spin_squared.tolist(),
        issues=report.issues,
        half_widths=None if report.half_widths is None else report.half_widths.tolist(),
        errors=None if report.errors is None else report.errors.tolist(),
        passed=report.within_tolerance,
        principal_cosines=angles,
        gap_ess=[s.effective_samples for s in report.gap_mixing],
        gap_r_hat=[
            "infinite" if s.split_r_hat == float("inf") else s.split_r_hat
            for s in report.gap_mixing
        ],
        gap_status=[s.status for s in report.gap_mixing],
        influential_chain_ids=None
        if report.influential_chain_ids is None
        else report.influential_chain_ids.tolist(),
        max_chain_shift=None if report.max_chain_shift is None else report.max_chain_shift.tolist(),
    )


# Compare the actual gradient passed to AdamW with the full-sum MinSR
# direction at the same parameters. Reference work stays outside the timer.
def full_direction(loop):
    H, model, parallel, solver = loop.H, loop.state.model, loop.state.parallel, loop.preconditioner
    full = MultiState(H.space, model=model, sampling=ExactSum(), parallel=parallel)
    ev = NES().evaluate(H, full, need_tangent=True)
    return solve_natural_gradient(
        solver, force=ev.force, tangent=ev.tangent, target=ev.target, parallel=parallel
    ).direction.detach()


def train(args, parallel, device, log):
    def record(kind, **values):
        print(
            json.dumps(dict(kind=kind, rank=parallel.rank, **values), allow_nan=False),
            file=log,
            flush=True,
        )

    cuda = device.type == "cuda"

    def start():
        if parallel.size > 1:
            dist.barrier()
        if cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        return perf_counter()

    def elapsed(begin):
        if cuda:
            torch.cuda.synchronize(device)
        values = [
            perf_counter() - begin,
            torch.cuda.max_memory_allocated(device) if cuda else 0,
            torch.cuda.max_memory_reserved(device) if cuda else 0,
        ]
        seconds, peak, reserved = parallel.max_(
            torch.tensor(values, device=device, dtype=torch.float64)
        ).tolist()
        return dict(
            seconds=seconds,
            local_seconds=values[0],
            peak_bytes=int(peak),
            reserved_bytes=int(reserved),
        )

    begin = start()
    wall = begin
    stack = runtime_info(device)
    loop, moves, config = build(args, parallel, device)
    settings = {
        k: v for k, v in config.items() if k not in {"arm", "terms", "estimator", "decomposition"}
    }
    fingerprint = digest(config)
    setup = elapsed(begin)
    record(
        "config", **config, **setup, pair_id=digest(settings), fingerprint=fingerprint, stack=stack
    )

    training = audits = checks = 0.0
    reached = None
    for step in range(args.steps + 1):
        measure = step == args.steps or step % args.audit_every == 0
        if measure:
            begin = start()
            measurement = audit(loop, moves, args, step)
            timing = elapsed(begin)
            record("audit", **measurement, **timing)
            audits += timing["seconds"]
            if measurement["passed"] and reached is None:
                reached = dict(
                    step=step,
                    training=training,
                    with_audits=setup["seconds"] + training + audits,
                    wall=elapsed(wall)["seconds"],
                )
        if step == args.steps:
            break
        reference = None
        if measure and args.audit_samples == 0:
            begin = start()
            reference = full_direction(loop)
            checks += elapsed(begin)["seconds"]
        begin = start()
        fraction = max(0.0, (step + 1) / args.steps - 0.4) / 0.6
        lr = args.lr * 0.03**fraction
        loop.optimizer.param_groups[0]["lr"] = lr
        result = loop.step(diagnostics=False)
        timing = elapsed(begin)
        training += timing["seconds"]
        assert result.iteration == step + 1
        error = cosine = None
        if reference is not None:
            direction = parameters_to_vector(
                p.grad for p in loop.state.model.parameters() if p.grad is not None
            )
            norm = reference.norm()
            if norm > 0:
                error = float((direction - reference).norm() / norm)
                if direction.norm() > 0:
                    cosine = float(direction @ reference / norm / direction.norm())
        record(
            "update",
            step=step + 1,
            pre_update_trace=result.physical_energy,
            lr=lr,
            attempts=result.attempts_used,
            relative_sr_error=error,
            cosine=cosine,
            **timing,
        )
    begin = start()
    save_checkpoint(loop, args.out / "final.h5", fingerprint=fingerprint)
    record(
        "complete",
        updates=loop.iteration,
        training=training,
        audits=audits,
        reference_checks=checks,
        first_certified=reached,
        checkpoint=elapsed(begin)["seconds"],
        wall=elapsed(wall)["seconds"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("RT", "RM", "QT", "QM"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--input",
        type=Path,
        help="NPZ with h, g, nelec, ecore and optional orbital_seed. Defaults to Hubbard U/t=4.",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        help="NPZ with sorted energies and optional FCI table in space.index order",
    )
    parser.add_argument("--two-s", type=int, default=2, help="highest projection M=S")
    parser.add_argument("--seed", type=int, default=6151)
    parser.add_argument("--tuples", type=int, default=128, help="global Born tuples per update")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--audit-every", type=int, default=50)
    parser.add_argument(
        "--audit-samples", type=int, default=0, help="zero enumerates the small sector"
    )
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--sets", type=int, default=2)
    parser.add_argument("--solver", choices=("cholesky", "auto"), default="cholesky")
    parser.add_argument(
        "--coalesce-rows", action="store_true", help="compress repeated marginal derivatives"
    )
    parser.add_argument("--lr", type=float, default=0.0025)
    parser.add_argument("--tol", type=float, default=1e-3)
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--draws", type=int, default=1024)
    args = parser.parse_args()
    if (
        min(args.steps, args.audit_every, args.tuples, args.draws, args.width, args.sets) < 1
        or args.audit_samples < 0
    ):
        parser.error("expected positive sizes and nonnegative audit samples")
    if not (
        0 < args.lr < float("inf")
        and 0 <= args.threshold < float("inf")
        and 0 <= args.tol < float("inf")
    ):
        parser.error("expected a positive learning rate and finite nonnegative thresholds")
    device = torch.device("cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
    if "RANK" in os.environ:
        if device.type == "cuda":
            dist.init_process_group("nccl", device_id=device)
        else:
            dist.init_process_group("gloo")
    try:
        parallel = SampleParallel(dist.group.WORLD)
        if args.tuples % parallel.size:
            parser.error("tuples must be a multiple of the rank count")
        args.out.mkdir(parents=True, exist_ok=True)
        if (args.out / "final.h5").exists():
            raise FileExistsError("choose a fresh --out directory")
        with (args.out / f"rank-{parallel.rank}.jsonl").open("x") as log:
            train(args, parallel, device, log)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
