"""Single-process, reference-free Shifted SR quadrature experiment.

Run inside an allocation, for example with a supplied scalar shift

    python tools/validation/shifted_anchor.py --omega -3 --output logs/anchor

Restore requires the same inputs and device. The support sidecar binds the
immutable proposal to the exact driver checkpoint including the training RNG.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import h5py
import torch
from _st_anchor import FrontierPool, PairedPool, choose_core, exterior_table
from _st_direct import DirectTrial, family, problem
from _st_pool import CandidatePool, Pool
from _st_step import pole_limited_rate

from nqs_torch.checkpoint import load_checkpoint, save_checkpoint
from nqs_torch.driver import ExcitedVMC
from nqs_torch.memory import MemoryPolicy
from nqs_torch.optimizer import BoundedSGD, MinSR
from nqs_torch.vqs import MultiState


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_support(path, pool, checkpoint, rng, *, step, epoch, retries, failure=""):
    """Root only. Publish the sidecar after the matching checkpoint is sealed."""
    tmp = path.with_suffix(".tmp")
    with h5py.File(tmp, "w") as f:
        f.attrs.update(
            version=1,
            key=pool.fingerprint(),
            checkpoint=digest(checkpoint),
            step=step,
            epoch=epoch,
            retries=retries,
            failure=failure,
        )
        f["pilot_rng"] = rng.get_state().cpu().numpy()
        parts = pool.parts if isinstance(pool, PairedPool) else (pool,)
        for i, part in enumerate(parts):
            group = f.create_group(f"parts/{i}")
            if part.singlet or part.diagonal is not None or part.scheme != "physical":
                raise ValueError("only unfolded physical scoring can be replayed")
            group.attrs.update(iid=part.iid, multiple=part.multiple)
            group["core"] = part.core.cpu().numpy()
            if isinstance(part, FrontierPool):
                group.attrs.update(slots=part.slots)
                group["table"] = part.table.cpu().numpy()
                group["score"] = part.score.cpu().numpy()
            elif part.omega is not None:
                raise ValueError("shift must be bound by the driver")
        segments = pool.segments if isinstance(pool, PairedPool) else (pool.last,)
        for i, segment in enumerate(segments):
            if segment is not None:
                g = f.create_group(f"segments/{i}")
                for name, value in vars(segment).items():
                    if isinstance(value, torch.Tensor):
                        g[name] = value.cpu().numpy()
                    else:
                        g.attrs[name] = value
    tmp.replace(path)


def _attrs(group) -> dict[str, Any]:
    return {str(key): value for key, value in group.attrs.items()}


def _read_group(g, name):
    group = g[name]
    if not isinstance(group, h5py.Group):
        raise ValueError(f"expected HDF5 group {name}")
    return group


def _read_tensor(group, name, device):
    ds = group[name]
    if not isinstance(ds, h5py.Dataset):
        raise ValueError(f"expected tensor {name}")
    return torch.as_tensor(ds[()], device=device)


def restore_support(path, h, checkpoint, rng):
    """Rebuild from sector ranks. Do not carry any pilot amplitudes forward."""
    with h5py.File(path, "r") as f:
        meta = _attrs(f)
        if meta["version"] != 1 or meta["checkpoint"] != digest(checkpoint):
            raise ValueError("stale or incompatible support")
        parts = []
        for g in _read_group(f, "parts").values():
            if not isinstance(g, h5py.Group):
                raise ValueError("invalid component")
            core = h.space.index.unrank(_read_tensor(g, "core", rng.device))
            kw: dict[str, Any] = dict(
                iid=bool(g.attrs["iid"]), multiple=int(_attrs(g)["multiple"]), scheme="physical"
            )
            if "table" in g:
                table = h.space.index.unrank(_read_tensor(g, "table", rng.device))
                mass = _read_tensor(g, "score", rng.device)
                parts.append(
                    FrontierPool(h, core, table, mass, slots=int(_attrs(g)["slots"]), **kw)
                )
            else:
                parts.append(CandidatePool(h, core, **kw))
        pool = parts[0] if len(parts) == 1 else PairedPool(*parts)
        if pool.fingerprint() != meta["key"]:
            raise ValueError("proposal fingerprint mismatch")
        if "segments" in f:
            draws = [
                Pool(
                    **{str(k): _read_tensor(g, k, rng.device) for k in g},
                    **_attrs(g),
                )
                for g in _read_group(f, "segments").values()
                if isinstance(g, h5py.Group)
            ]
            if isinstance(pool, PairedPool):
                pool.segments = tuple(draws)
            else:
                pool.last = draws[0]
        rng.set_state(_read_tensor(f, "pilot_rng", "cpu"))
    return pool, meta


@torch.no_grad()
def refresh(h, model, rng, n, k, slots, workspace, previous=None):
    """Use only past discoveries and fresh pilot draws. Keep at least half the core."""
    index = h.space.index
    ids = torch.randint(index.dimension, (4 * n,), device=rng.device, generator=rng)
    old = None
    if previous is not None:
        old = index.unrank(previous.core)
        ids = torch.cat((ids, previous.core, previous.last.ranks[previous.last.selected]))
    rows = index.unrank(ids.unique())
    amplitudes = model.amplitude(rows)
    try:
        selected = choose_core(
            h.space,
            rows,
            amplitudes,
            k,
            previous=old,
            retain=(k + 1) // 2 if old is not None else 0,
        )
    except ArithmeticError as err:
        # A table is only a proposal. Keep every head in the downstream solve.
        if previous is None or not amplitudes.isfinite().all():
            raise
        return previous, str(err)
    core = rows[selected]
    if slots:
        try:
            table, mass = exterior_table(h, core, amplitudes[selected], 512, workspace=workspace)
        except MemoryError as err:
            return CandidatePool(h, core, scheme="physical"), str(err)
        return FrontierPool(h, core, table, mass, slots=slots), ""
    return CandidatePool(h, core, scheme="physical"), ""


class Trial(DirectTrial):
    max_rate: float
    rate: float

    def evaluate(self, *args, **kwargs):
        result = super().evaluate(*args, **kwargs)
        self.rate = pole_limited_rate(self.max_rate, result.diagnostics["poles"])
        return result


def run(args):
    start = time.monotonic()
    if args.steps < 1 or not 0 < args.heads <= args.core < args.rows or args.slots < 0:
        raise ValueError("require positive steps, heads <= core < rows and nonnegative slots")
    cfg: dict[str, Any] = (
        json.loads(args.manifest.read_text()) if args.manifest else {"molecules": {}}
    )
    h = problem(cfg, args.case)
    if args.core > h.space.index.dimension:
        raise ValueError("core exceeds the physical sector")
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    model = family(
        h,
        args.seed * 16,
        args.width,
        args.heads,
        shared=args.shared,
        device=args.device,
        execution="auto",
    )
    rng = torch.Generator(device=device).manual_seed(args.seed + 1000000)
    config = {k: str(v) for k, v in vars(args).items() if k not in {"output", "resume", "steps"}}
    if args.manifest:
        config["manifest_sha"] = digest(args.manifest)
    if args.case != "hubbard":
        if args.case == "o6":
            integral = Path(cfg["reduced_input"])
        else:
            folder = cfg["full_inputs" if args.case in cfg["molecules"] else "small_inputs"]
            integral = Path(folder) / (args.case + ".npz")
        config["integral_sha"] = digest(integral)
        if args.case in cfg["molecules"]:
            config["sector_sha"] = digest(integral.with_suffix(".json"))
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    (root / "input.json").write_text(json.dumps(config, indent=2))
    epoch = retries = 0
    sync()
    workspace = min(args.memory, args.workspace)
    failure = ""
    meta = {}
    if args.resume:
        checkpoint = args.resume / "state.chk"
        pool, meta = restore_support(args.resume / "support.h5", h, checkpoint, rng)
        failure = str(meta["failure"])
        epoch, retries = int(meta["epoch"]), int(meta["retries"])
    else:
        pool, failure = refresh(h, model, rng, args.rows, args.core, args.slots, workspace)
    state = MultiState(
        h.space,
        model=model,
        sampling=pool,
        n_samples=args.rows,
        device=device,
        seed=args.seed,
        memory=MemoryPolicy(args.memory),
    )
    target = Trial(args.omega, force_estimator="horizontal_zv")
    target.max_rate = args.rate
    opt = BoundedSGD(model.parameters(), lr=args.rate, max_displacement=args.cap)

    def regulate(optimizer, _args, _kwargs):
        optimizer.param_groups[0]["lr"] = target.rate

    opt.register_step_pre_hook(regulate)
    engine = ExcitedVMC(
        h,
        state=state,
        objective=target,
        optimizer=opt,
        preconditioner=MinSR(diag_shift=0.1, memory_budget_bytes="auto"),
    )
    if args.resume:
        load_checkpoint(engine, args.resume / "state.chk", fingerprint=key)
        if engine.iteration != int(meta["step"]):
            raise ValueError("stale proposal epoch")
    sync()
    setup = time.monotonic() - start
    with (root / "steps.jsonl").open("x") as log:
        for _ in range(args.steps):
            tic = time.monotonic()
            live = state.sampling
            snapshot = live.last
            refresh_due = engine.iteration > 0 and engine.iteration % 8 == 0
            pilot_state = rng.get_state()
            try:
                if refresh_due:
                    state.sampling, failure = refresh(
                        h, model, rng, args.rows, args.core, args.slots, workspace, live
                    )
                sync()
                elapsed = time.monotonic() - tic
                result = engine.step(monitor_update=True)
                sync()
            except Exception:
                rng.set_state(pilot_state)
                live.last = snapshot
                state.sampling = live
                raise
            epoch += int(refresh_due)
            log.write(
                json.dumps(
                    dict(
                        step=engine.iteration,
                        epoch=epoch,
                        loss=float(result.loss),
                        residual=result.solver_residual,
                        seconds=time.monotonic() - tic,
                        setup=setup,
                        build=elapsed,
                        proposal=state.sampling.fingerprint(),
                        fallback=failure,
                    )
                )
                + "\n"
            )
    save_checkpoint(engine, root / "state.chk", fingerprint=key)
    save_support(
        root / "support.h5",
        state.sampling,
        root / "state.chk",
        rng,
        step=engine.iteration,
        epoch=epoch,
        retries=retries,
        failure=failure,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--omega", type=float, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--case", default="hubbard")
    p.add_argument("--shared", action="store_true")
    for name, default in dict(
        heads=2,
        width=12,
        seed=71101,
        rows=16,
        core=4,
        slots=4,
        steps=8,
        workspace=1 << 30,
        memory=2 << 30,
        rate=0.1,
        cap=0.12,
    ).items():
        p.add_argument(f"--{name}", type=type(default), default=default)
    run(p.parse_args())
