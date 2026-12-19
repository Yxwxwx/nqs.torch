"""Single-card Phase XI research worker. No access to reference states.

Run from nqs.torch with PYTHONPATH=src:.:tools:tools/validation.
A supplied input directory contains <case>.json, <case>.npz, and, for full
systems, <case>.lock.json plus the historical NES configuration for that case.
B1 counts inner updates and uses separately gated nearest-spectrum RHS refreshes.
"""

import argparse
import fcntl
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import _st11_outer as outer
import torch
from _st11_born import BornProtocol, cold_start
from _st11_projected import ComplexResponse, ProjectedInverse
from _st11_sampled import SampledTrial
from _st_direct import DirectTrial, family, problem
from _st_pool import CandidatePool
from _st_step import pole_limited_rate
from shifted_full import molecular_problem

from nqs_torch.checkpoint import load_checkpoint, save_checkpoint
from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import ExcitedVMC
from nqs_torch.memory import MemoryPolicy
from nqs_torch.objective import NES
from nqs_torch.optimizer import BoundedSGD, MinSR
from nqs_torch.sampler import GuidedMixture, NESMetropolis
from nqs_torch.vqs import MultiState

SYSTEMS = {
    "O2": (18, 16, 2, 3, 64, 3),
    "Fe2S2": (20, 30, 0, 2, 128, 3),
    "o6": (6, 8, 2, 3, 8, 1),
    "hubbard": (4, 4, 0, 2, 6, 1),
}
B = "b1_projected"
MILESTONES = (128, 512, 1000, 2000, 3000, 4000)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def param_sha(model):
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def put(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))
    os.replace(tmp, path)


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=SYSTEMS, required=True)
    p.add_argument("--arm", choices=["exact_st", "a1", "a2", "nes", B], required=True)
    p.add_argument("--inputs", type=Path, default=Path("inputs"))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument(
        "--until",
        type=int,
        default=4000,
        help="Absolute boundary, auto-resume on next invocation",
    )
    p.add_argument("--save-every", type=int, default=200)
    p.add_argument("--rows", type=int)
    p.add_argument("--measure", choices=["pool", "guided"], default="pool")
    p.add_argument("--draws", type=int)
    p.add_argument("--pilot", type=int)
    p.add_argument("--threshold", type=float)
    p.add_argument("--rate", type=float, default=0.01)
    p.add_argument("--cap", type=float, default=0.12)
    p.add_argument("--eta", type=float)
    a = p.parse_args(argv)
    a.full = a.case in ("O2", "Fe2S2")
    a.rows = a.rows or (36 if a.full else 12)
    a.draws = a.draws or (256 if a.full else 2)
    a.pilot = a.pilot or (512 if a.full else 3)
    a.eta = a.eta if a.eta is not None else (0.05 if a.full else 3.0)
    if a.threshold is None:
        a.threshold = {"hubbard": 1.1, "o6": 0.05}.get(a.case, 0.001)
    if not (
        0 < a.until <= 4000
        and a.save_every > 0
        and a.rows > 4
        and min(a.draws, a.pilot) > 0
        and a.threshold > 0
        and a.eta > 0
    ):
        p.error("invalid training settings")
    if a.arm == B and a.measure != "pool":
        p.error("B1 uses unnormalised quadrature, choose pool")
    return a


def inputs(a):
    n, ne, s, m, width, sets = SYSTEMS[a.case]
    a.heads = m + int(a.arm == "nes")
    a.width, a.sets = width, sets
    if a.case == "hubbard":
        a.omega = -0.7
        return problem({"molecules": {}}, "hubbard"), {}, None
    h, spec = molecular_problem(a.inputs, a.case)
    if (n, ne, s) != (spec["n_sites"], spec["n_electrons"], spec["two_s"]):
        raise ValueError("wrong active space or spin sector")
    a.integral_sha = spec["npz_sha256"]
    a.sector_sha = sha(a.inputs / f"{a.case}.json")
    if not a.full:
        a.omega = -147.6
        return h, spec, None
    lock = json.loads((a.inputs / f"{a.case}.lock.json").read_text())
    if (a.integral_sha, a.sector_sha) != (lock["integral_sha"], lock["sector_sha"]):
        raise ValueError("unregistered physical input")
    a.orbital_order_sha = lock["orbital_order_sha"]
    if sha(a.inputs / f"{a.case}.order.json") != a.orbital_order_sha:
        raise ValueError("invalid orbital hash")
    if a.arm != "nes":
        a.omega = float(lock["given_omega"])
        if not math.isfinite(a.omega):
            raise ValueError("finite given shift required")
        a.shift_role = "given"
        return h, spec, None
    path = a.inputs / f"{a.case}.nes.json"
    a.recipe_sha = sha(path)
    if lock["nes_sha"] != a.recipe_sha or spec["n_states"] != a.heads:
        raise ValueError("wrong NES recipe or number of heads")
    cfg = json.loads(path.read_text())
    if cfg["stages"][-1]["until"] != 4000 or cfg["sampler"]["mode"] != "born":
        raise ValueError("supply the frozen 4000-step Born NES run")
    cfg.update(seed=a.seed * 16, sampler_seed=a.seed)
    a.rows = cfg["stages"][0]["n_tuples"]
    a.draws = cfg["action"]["action_draws"]
    return h, spec, cfg


def make_pool(h, a):
    gen = torch.Generator().manual_seed(a.seed + 1000000)
    dim = h.space.index.dimension
    numbers = []
    while len(numbers) < 4:
        i = int(torch.randint(0, dim, (1,), generator=gen))
        if i not in numbers:
            numbers.append(i)
    core = h.space.index.unrank(torch.tensor(numbers, dtype=torch.int64))
    return CandidatePool(h, core, scheme="physical", multiple=4, iid=True)


class Exact(DirectTrial):
    max_rate: float
    rate: float

    def evaluate(self, *args, **kwargs):
        result = super().evaluate(*args, **kwargs)
        self.rate = pole_limited_rate(self.max_rate, result.diagnostics["poles"])
        return result


class Sampled(SampledTrial):
    max_rate: float
    rate: float

    def evaluate(self, *args, **kwargs):
        result = super().evaluate(*args, **kwargs)
        self.rate = pole_limited_rate(self.max_rate, result.diagnostics["poles"])
        return result


def make_engine(h, model, a):
    mem = MemoryPolicy((18 if a.device == "cuda" else 2) << 30)
    act: dict[str, Any] = {}
    if a.arm == "nes":
        sampler = NESMetropolis(
            mode="born",
            guide=h.space.constrained_proposal,
            n_chains=4,
            sweep_size=2,
            n_discard=4,
        )
        obj = NES(energy_reduction="sum")
        act = dict(
            action_method="semistochastic",
            action_threshold=a.threshold,
            action_draws=a.draws,
        )
    else:
        sampler = (
            make_pool(h, a)
            if a.measure == "pool"
            else GuidedMixture(
                mode="metropolis",
                guide=h.space.constrained_proposal,
                n_chains=math.gcd(a.rows, 36),
                guide_strength=0.001,
                sweep_size=2,
                n_discard=16,
            )
        )
        if a.arm == "exact_st":
            obj = Exact(a.omega, force_estimator="horizontal_zv")
        else:
            obj = Sampled(
                a.omega,
                threshold=a.threshold,
                draws=a.draws,
                forward_draws=a.pilot if a.arm == "a2" else 0,
                analytic=True,
            )
        obj.max_rate = a.rate
    state = MultiState(
        h.space,
        model=model,
        sampling=sampler,
        n_samples=a.rows,
        device=a.device,
        seed=a.seed,
        memory=mem,
        **act,
    )
    opt = BoundedSGD(model.parameters(), lr=a.rate, max_displacement=a.cap)
    if isinstance(obj, (Exact, Sampled)):

        def update_rate(optimizer, _args, _kwargs):
            optimizer.param_groups[0]["lr"] = obj.rate

        opt.register_step_pre_hook(update_rate)
    return ExcitedVMC(
        h,
        state=state,
        objective=obj,
        optimizer=opt,
        preconditioner=MinSR(diag_shift=0.1, memory_budget_bytes="auto"),
        atomic_step=True,
    )


class InverseRun:
    def __init__(self, h, a, net):
        real = net()
        model = ComplexResponse(real, net(8)).eval()
        z = complex(a.omega, a.eta)
        b = ProjectedInverse(
            h,
            model,
            outer.RHS(model, a.heads, a.device),
            z,
            ridge=0.1,
            workspace=2 << 30,
            max_design_bytes=2 << 30,
        )
        b.analytic = True
        self.model, self.z, self.op = model, z, b
        self.accepted = 0
        self.pool = make_pool(h, a)
        self.views = [real.state_view(i) for i in range(a.heads)]
        self.gen = torch.Generator(device=a.device).manual_seed(a.seed)
        self.edge = torch.Generator(device=a.device).manual_seed(a.seed + 2000000)


def run(a, root):
    started = time.perf_counter()
    job = os.getenv("SLURM_JOB_ID", "local")
    torch.set_default_dtype(torch.float64)
    h, spec, cfg = inputs(a)
    conf = {k: v for k, v in vars(a).items() if k not in {"root", "until", "save_every", "inputs"}}
    conf["torch_version"] = str(torch.__version__)

    conf["worker_sha"] = sha(Path(__file__))
    folder = Path(__file__).parent
    files = ["_st_direct", "_st_step", "_st_pool", "shifted_full"]
    if a.arm == "nes":
        files = ["_st11_born", "../nes_sa_nnbf", "shifted_full"]
    if a.arm in ("a1", "a2"):
        files += ["_st11_sampled"]
    if a.arm == B:
        files += ["_st11_projected", "_st11_outer", "_st11_sampled"]
    conf["validation_sha"] = {name: sha(folder / (name + ".py")) for name in files}
    key = hashlib.sha256(json.dumps(conf, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if (root / "config.json").exists():
        if json.loads((root / "config.json").read_text()) != conf:
            raise ValueError("immutable run settings changed")
    else:
        put(root / "config.json", conf)

    def sync():
        if a.device == "cuda":
            torch.cuda.synchronize()

    def net(offset=0):
        return family(
            h,
            a.seed * 16 + offset,
            a.width,
            a.heads,
            sets=a.sets,
            device=a.device,
            execution="auto",
        )

    inverse = None
    engine = None
    protocol = None
    if a.arm == B:
        inverse = InverseRun(h, a, net)
        model = inverse.model
    elif cfg:
        from tools.nes_sa_nnbf import build_run

        engine, _ = build_run(
            cfg,
            spec,
            a.inputs / f"{a.case}.npz",
            device=torch.device(a.device),
            parallel=SampleParallel(),
        )
        model = engine.state.model
    else:
        model = net()
        engine = make_engine(h, model, a)
    if cfg:
        assert engine is not None
        protocol = BornProtocol(engine, cfg, root, key)
    init_sha = param_sha(model)
    if cfg:
        assert engine is not None
        torch.manual_seed(a.seed)
        walkers = cold_start(engine, a.seed)
        put(root / "initial.json", dict(parameters=init_sha, walkers=walkers))
    if a.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    ledger = root / "steps.jsonl"
    mark = root / "sealed.json"
    i = 0
    rec = {}
    if mark.exists():
        rec = json.loads(mark.read_text())
        i = rec["step"]
        path = root / f"state-{i}.chk"
        if (
            rec["key"] != key
            or sha(path) != rec["checkpoint_sha"]
            or rec["initial_sha"] != init_sha
        ):
            raise ValueError("stale or corrupt seal")
        if inverse is not None:
            ck = torch.load(path, map_location="cpu", weights_only=True)
            if ck["step"] != i or ck["key"] != key:
                raise ValueError("B1 restore mismatch")
            model.load_state_dict(ck["response"])
            inverse.op.rhs.load_state_dict(ck["rhs"])
            inverse.accepted = ck["accepted"]
            inverse.gen.set_state(ck["gen"])
            inverse.edge.set_state(ck["edge"])
        else:
            assert engine is not None
            fingerprint = protocol.restore(i) if protocol else key
            load_checkpoint(engine, path, fingerprint=fingerprint)
            if engine.iteration != i:
                raise ValueError("driver iteration mismatch")
        if param_sha(model) != rec["parameter_sha"]:
            raise ValueError("restored parameters changed")
    if i > a.until:
        raise ValueError("boundary behind last seal")
    lines = ledger.read_bytes().splitlines(keepends=True) if ledger.exists() else []
    prefix = b"".join(lines[:i])
    if i and (len(lines) < i or hashlib.sha256(prefix).hexdigest() != rec["steps_sha"]):
        raise ValueError("committed prefix damaged")
    if len(lines) > i:
        (root / f"orphan-{time.time_ns()}.jsonl").write_bytes(b"".join(lines[i:]))
        ledger.write_bytes(prefix)
    sync()
    first = i
    setup = time.perf_counter() - started
    train_s = 0.0
    with ledger.open("a") as log:
        while i < a.until:
            tic = time.perf_counter()
            if inverse is not None:
                batch, _ = inverse.pool.sample_measure(
                    h.space,
                    inverse.views,
                    n_samples=a.rows,
                    generator=inverse.gen,
                    parallel=SampleParallel(),
                    chunk_size=4096,
                )
                previous = torch.nn.utils.parameters_to_vector(model.parameters()).detach()
                result = inverse.op.step(
                    batch.configurations,
                    batch.weights,
                    tau=a.rate,
                    max_displacement=a.cap,
                    threshold=a.threshold,
                    draws=a.draws,
                    generator=inverse.edge,
                )
                diff = torch.nn.utils.parameters_to_vector(model.parameters()).detach() - previous
                delta = float(diff.norm())
                check = None
                if (i + 1) % (200 if a.full else 2) == 0:
                    panels = []
                    for j in range(2):
                        verify = torch.Generator(device=a.device).manual_seed(
                            6000000 + a.seed * 10000 + 2 * i + j
                        )
                        held, _ = inverse.pool.sample_measure(
                            h.space,
                            inverse.views,
                            n_samples=a.rows,
                            generator=verify,
                            parallel=SampleParallel(),
                            chunk_size=4096,
                        )
                        panels.append((held.configurations, held.weights))
                    check = outer.check_outer(inverse.op, inverse.z, panels)
                    inverse.accepted += int(check["promoted"])
                out = dict(
                    work=result.work,
                    outer_control=check,
                    applied_tau=result.applied_tau,
                    relative_pre=result.relative.tolist(),
                    primal=result.primal_error,
                    accepted_outer=inverse.accepted,
                    kind="inner_step",
                )
            else:
                assert engine is not None
                if protocol:
                    res, counters = protocol.step(i)
                else:
                    res = engine.step(monitor_update=True)
                    counters = {}
                if res.iteration != i + 1:
                    raise ValueError("driver did not advance")
                delta = float(res.diagnostics["displacement_norm"])
                work = {
                    k: v
                    for k, v in res.diagnostics.get("work", {}).items()
                    if type(v) in (int, float)
                }
                work.update(counters)
                out = dict(
                    work=work,
                    loss_pre=res.loss,
                    residual=res.solver_residual,
                    attempts=res.attempts_used,
                    rate=engine.optimizer.param_groups[0]["lr"],
                    kind="vmc",
                    peak_allocated=res.peak_gpu_bytes,
                )
            sync()
            secs = time.perf_counter() - tic
            train_s += secs
            if not (math.isfinite(delta) and delta > 0):
                raise ArithmeticError("zero or nonfinite update, no credit")
            i += 1
            if a.device == "cuda":
                out.update(
                    peak_allocated=torch.cuda.max_memory_allocated(),
                    peak_reserved=torch.cuda.max_memory_reserved(),
                )
            out.update(step=i, seconds=secs, job=job, applied=True, displacement=delta)
            log.write(json.dumps(out, allow_nan=False) + "\n")
            log.flush()
            if i in MILESTONES or i % a.save_every == 0 or i == a.until:
                os.fsync(log.fileno())
                path = root / f"state-{i}.chk"
                tmp = path.with_suffix(".writing.chk")
                if inverse is not None:
                    torch.save(
                        dict(
                            response=model.state_dict(),
                            rhs=inverse.op.rhs.state_dict(),
                            accepted=inverse.accepted,
                            gen=inverse.gen.get_state(),
                            edge=inverse.edge.get_state(),
                            step=i,
                            key=key,
                        ),
                        tmp,
                    )
                else:
                    assert engine is not None
                    save_checkpoint(engine, tmp, fingerprint=protocol.identity if protocol else key)
                os.replace(tmp, path)
                rec = dict(
                    step=i,
                    key=key,
                    checkpoint_sha=sha(path),
                    steps_sha=sha(ledger),
                    parameter_sha=param_sha(model),
                    initial_sha=init_sha,
                )
                put(root / f"seal-{i}.json", rec)
                put(mark, rec)
    sync()
    segment = dict(
        job=job,
        start=first,
        stop=i,
        setup=setup,
        train_s=train_s,
        elapsed=time.perf_counter() - started,
        parameters=sum(p.numel() for p in model.parameters()),
        case=a.case,
        arm=a.arm,
        gpu=torch.cuda.get_device_name() if a.device == "cuda" else "cpu",
        gpu_uuid=str(torch.cuda.get_device_properties(0).uuid) if a.device == "cuda" else None,
    )
    with (root / "segments.jsonl").open("a") as f:
        f.write(json.dumps(segment) + "\n")
    print(json.dumps(segment), flush=True)


def main(argv=None):
    a = options(argv)
    root = a.root / a.case / a.arm / str(a.seed)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(a, root)


if __name__ == "__main__":
    main()
