"""Reproduce the archived Born optimization protocol with paired cold seeds."""

import hashlib
from unittest.mock import patch

import torch

from nqs_torch.local_energy import _action
from nqs_torch.sampler import TupleSamplerState
from tools.nes_sa_nnbf import stage_proposal


@torch.no_grad()
def cold_start(engine, seed):
    """Select the first well-conditioned random tuples, before the explicit warmup."""
    state = engine.state
    n = state.sampling.n_chains
    k = state.model.n_states
    rng = torch.Generator().manual_seed(seed)
    x = state.space.constrained_proposal.sample(max(256, n * k * 32), generator=rng)[0]
    x = x.to(state.device)
    eligible = torch.linalg.cond(state.model.amplitude(x).reshape(-1, k, k)) < 100
    bank = x.reshape(-1, k, x.shape[1])[eligible][:n].clone()
    if len(bank) != n:
        raise ArithmeticError("insufficient eligible initial tuples")
    state.sampler_state = TupleSamplerState(configurations=bank)
    return hashlib.sha256(bank.cpu().numpy().tobytes()).hexdigest()


class BornProtocol:
    """The table, moments, warmup and decay clocks use committed update numbers."""

    def __init__(self, engine, recipe, root, key):
        self.engine = engine
        self.recipe = recipe
        self.root = root
        self.key = key
        self.identity = key
        self.base_rule = engine.state.sampling.rule
        self.tables = {
            s["until"]: t["independent_proposal"]
            for s, t in zip(recipe["stages"], recipe["stages"][1:])
            if "independent_proposal" in t
        }

        def scale(optimizer, args, kwargs):
            for group in optimizer.param_groups:
                for p in group["params"]:
                    if p.grad is not None:
                        p.grad.mul_(recipe["direction_scale"])

        engine.optimizer.register_step_pre_hook(scale)

    def enter(self, i, resume=False):
        self.engine.state.sampling.rule = self.base_rule
        self.identity, info = stage_proposal(
            self.engine, i, self.tables[i], self.root, self.key, resume=resume
        )
        return info

    def restore(self, i):
        active = [t for t in self.tables if t < i]
        if active:
            self.enter(max(active), resume=True)
        return self.identity

    def step(self, i, *, diagnostics=False):
        state = self.engine.state
        recipe = self.recipe
        stage = recipe["stages"][0]
        if i == 0:
            state.warmup_chains(stage["warmup_sweeps"])
            state.sampling.n_rethermalize = 0
        info = self.enter(i) if i in self.tables else None
        lr = stage["learning_rate"] * 10 ** (
            -max(0, i + 1 - recipe["constant_steps"]) / recipe["steps_per_decade"]
        )
        self.engine.optimizer.param_groups[0]["lr"] = lr
        blocks = []
        packed = _action._sample_packed_block

        def counted(*args, **kwargs):
            result = packed(*args, **kwargs)
            values = result[4]
            blocks.append((len(args[1]), len(values), torch.count_nonzero(values)))
            return result

        # This single-process measurement hook observes the actual compact event windows.
        with patch.object(_action, "_sample_packed_block", counted):
            result = self.engine.step(diagnostics=diagnostics, monitor_update=True)
        state.sampling.n_rethermalize = recipe["sampler"]["n_rethermalize"]
        work: dict[str, object] = dict(
            chains=state.sampling.n_chains,
            tuples=state.n_samples,
            evaluated_tuples=result.diagnostics["n_evaluated_tuples_local"],
            weak_draws_per_row=state.action_draws,
            refresh=info,
        )
        if blocks:
            rows = sum(v[0] for v in blocks)
            slots = sum(v[1] for v in blocks)
            weak = rows * state.action_draws
            empty = slots - int(torch.stack([v[2] for v in blocks]).sum())
            work.update(
                action_rows=rows, weak_draws=weak, weak_hits=weak - empty, strong_edges=slots - weak
            )
        return result, work
