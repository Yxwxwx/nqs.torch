"""Small-space, single-process Direct BST validation. Supply only a scalar shift.

Example from the repository root, inside a CPU allocation

    python tools/validation/shifted_direct.py --omega -3 --output logs/small

The input manifest, when supplied, contains paths to numerical Hamiltonians only.
No reference eigenvectors or energies are read. The line search minimizes the
same inverse trace on every trial. Exact enumeration is for small controls only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from _st_block import objective
from _st_direct import DirectTrial, family, problem
from _st_response import OneHop

from nqs_torch.checkpoint import load_checkpoint, save_checkpoint
from nqs_torch.driver import ExcitedVMC
from nqs_torch.memory import MemoryPolicy
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import ExactSum
from nqs_torch.vqs import MultiState


class _TraceSearch:
    """Opt-in small-space SGD line search with the unpreconditioned slope."""

    channels_per_state = 1

    def __init__(self, target, rows, model):
        self.target, self.rows, self.model = target, rows, model
        self.force = None

    def checkpoint_metadata(self):
        return dict(**self.target.checkpoint_metadata(), search="armijo_v1")

    def evaluate(self, H, state, *, need_tangent=False, diagnostics=True):
        result = self.target.evaluate(H, state, need_tangent=need_tangent, diagnostics=diagnostics)
        self.force = result.force
        return result

    @torch.no_grad()
    def value(self):
        x, y = self.rows.evaluate(self.model.amplitude, shift=self.target.omega)
        return objective(x, y, "st", horizontal=False).value

    @torch.no_grad()
    def choose_rate(self, optimizer, _args, _kwargs):
        (group,) = optimizer.param_groups
        params = group["params"]
        old = [p.clone() for p in params]
        direction = torch.cat([p.grad.flatten() for p in params])
        assert self.force is not None
        slope = float(self.force @ direction)
        if not slope > 0:
            raise ArithmeticError("no resolved descent direction")
        rate = min(0.12 / float(direction.norm()), 2 * group["lr"])
        loss = self.value()
        try:
            for attempt in range(25):
                for p, initial in zip(params, old, strict=True):
                    p.copy_(initial - rate * p.grad)
                try:
                    after = self.value()
                except ArithmeticError:
                    after = float("inf")
                if after <= loss - 1e-4 * rate * slope:
                    group.update(lr=rate, backtracks=attempt)
                    return
                rate *= 0.5
            raise ArithmeticError("no resolved decrease in 25 trials")
        finally:
            for p, initial in zip(params, old, strict=True):
                p.copy_(initial)


def run(args):
    config = json.loads(args.manifest.read_text()) if args.manifest else {"molecules": {}}
    if args.case in config["molecules"]:
        raise ValueError("the exact control does not enumerate full molecules")
    h = problem(config, args.case)
    if h.index.dimension > 4096:
        raise ValueError("use the sampled validation worker for large Hilbert spaces")
    model = family(h, args.seed * 16, args.width, 2, shared=args.shared)
    sampler = ExactSum()
    state = MultiState(
        h.space, model=model, sampling=sampler, seed=args.seed, memory=MemoryPolicy(2 << 30)
    )
    x = sampler.configurations(h.space, device=torch.device("cpu"))
    rows = OneHop.build(h, x, torch.ones(len(x), dtype=torch.float64))
    search = _TraceSearch(
        DirectTrial(args.omega, args.metric, force_estimator=args.force_estimator), rows, model
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, foreach=False)
    optimizer.register_step_pre_hook(search.choose_rate)
    engine = ExcitedVMC(
        h,
        state=state,
        objective=search,
        optimizer=optimizer,
        preconditioner=MinSR(diag_shift=0.1, memory_budget_bytes="auto"),
    )
    digest = hashlib.sha256()
    for tensor in (rows.states, rows.diag, rows.bra, rows.ket, rows.values):
        digest.update(tensor.numpy().tobytes())
    digest.update(str(args.seed).encode())
    fingerprint = digest.hexdigest()
    path = args.output
    path.mkdir(parents=True, exist_ok=args.resume)
    checkpoint = path / "state.chk"
    if args.resume:
        load_checkpoint(engine, checkpoint, fingerprint=fingerprint)
    try:
        with (path / "training.jsonl").open("a" if args.resume else "x") as log:
            for _ in range(args.steps):
                step = engine.step(monitor_update=True)
                group = optimizer.param_groups[0]
                row = dict(
                    step=step.iteration,
                    loss_before=step.loss,
                    force_estimator=step.diagnostics["force_estimator"],
                    ritz_before=step.diagnostics["ritz"].tolist(),
                    rate=group["lr"],
                    backtracks=group["backtracks"],
                    residual=step.solver_residual,
                    motion=step.diagnostics["displacement_norm"],
                )
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
    finally:
        if engine.iteration and not engine.uncontinuable:
            save_checkpoint(engine, checkpoint, fingerprint=fingerprint)
    print(f"steps={engine.iteration} final_trace={search.value():.12g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--case", default="hubbard")
    parser.add_argument("--omega", type=float, required=True)
    parser.add_argument("--metric", choices=("physical", "shifted"), default="shifted")
    parser.add_argument(
        "--force-estimator",
        choices=("frozen_two_channel", "horizontal_zv"),
        default="frozen_two_channel",
    )
    parser.add_argument("--shared", action="store_true")
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--width", type=int, default=12)
    parser.add_argument("--seed", type=int, default=71101)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())
