"""Two-stage Hansen-Hurwitz audit panels for sampled NWO or NES columns.

Score the cheap first-stage pool with amplitudes only. Run expensive H actions
on the returned rows using fresh random streams. The common core is retained.
Estimate uncertainty over independent *whole* pools, not second-stage rows.
"""

from __future__ import annotations

import json
import math
from itertools import product
from operator import index

import torch

from nqs_torch.sampler import MeasureBatch


def _probabilities(log_m: torch.Tensor, columns: torch.Tensor, floor: float):
    """Importance by candidate index. Identical configurations stay distinct."""
    dtype = torch.complex128 if columns.is_complex() else torch.float64
    logs = columns.to(dtype).abs().log()
    log_scores = torch.logsumexp(2 * logs, dim=1) - log_m
    # If every column vanishes, the observation can still contribute to C.
    all_nodes = torch.isneginf(log_scores).all()
    mass = torch.softmax(torch.where(all_nodes, 0.0, log_scores), dim=0)
    p = (1 - floor) * mass + floor / len(log_m)
    if not bool((torch.isfinite(p) & (p > 0)).all()):
        raise ValueError("nonfinite candidate score or lost support")
    return p / p.sum()


def _assemble(batch, core, candidates, prob, selected):
    """Apply both stages' inclusion factors without self-normalization."""
    outer = candidates[selected]
    rows = torch.cat((core, outer))
    log_m = batch.log_measure[rows].to(torch.float64)
    if len(outer):
        log_m[len(core) :] += math.log(len(outer)) + prob[selected].log()
    # A second-stage candidate index has no simple marginal configuration law.
    return MeasureBatch(
        batch.configurations[rows],
        log_m,
        guide_identity="two_stage_hh",
        model_revision=batch.model_revision,
        n_draws_local=len(rows),
        n_draws_global=len(rows),
    )


@torch.no_grad()
def pool_panel(
    batch: MeasureBatch,
    core_mask: torch.Tensor,
    columns: torch.Tensor,
    *,
    draws: int,
    generator: torch.Generator,
    floor: float = 0.20,
) -> tuple[MeasureBatch, dict]:
    """Preserve the absolute first-stage weighted sum in conditional expectation.

    Input is one single-rank ExcitationRankMeasure panel. Its only weights are
    exp(-log_measure). Mark *all* core configurations in core_mask, including
    random zero-weight hits. Supply unnormalized frozen columns [B,k], with any
    desired column rebalancing already applied. Use a dedicated generator on
    the panel device. No random core hits are redrawn.

    Given n positive-weight external occurrences, p_j = floor/n + (1-floor)
    times the normalized w_j ||columns[j]||². The replacement draw has
    weight w_j/(draws*p_j). An empty external pool contributes zero exactly.
    This identity is for linear moments, not ratios or optimized coefficients.
    """
    draws = index(draws)
    if draws <= 0 or not 0 < floor <= 1:
        raise ValueError("require draws > 0 and 0 < floor <= 1")
    if not isinstance(generator, torch.Generator):
        raise TypeError("a dedicated torch.Generator is required")
    if any(x is not None for x in (batch.weights, batch.counts, batch.chain_ids, batch.time_ids)):
        raise ValueError("expected raw single-rank HH draws with weights in log_measure only")
    lm = batch.log_measure.to(torch.float64)
    if batch.n_draws_global is not None and batch.n_draws_global != len(lm):
        raise ValueError("expected one unsharded pool")
    if (
        core_mask.dtype != torch.bool
        or core_mask.shape != lm.shape
        or core_mask.device != lm.device
    ):
        raise ValueError("core_mask must be boolean [B] on the panel device")
    if (
        columns.ndim != 2
        or len(columns) != len(lm)
        or not columns.shape[1]
        or columns.device != lm.device
        or not (columns.is_complex() or columns.is_floating_point())
    ):
        raise ValueError("columns must be real or complex [B,k] on the panel device")
    dropped = torch.isposinf(lm)
    if bool(((~torch.isfinite(lm) & ~dropped) | (core_mask & ~dropped & (lm != 0))).any()):
        raise ValueError("invalid log_measure or nonunit positive core weight")
    core = torch.where(core_mask & ~dropped)[0]
    candidates = torch.where(~core_mask & ~dropped)[0]
    n = len(candidates)
    if n:
        prob = _probabilities(lm[candidates], columns[candidates], floor)
        selected = torch.multinomial(prob, draws, replacement=True, generator=generator)
    else:
        prob = lm.new_empty(0)
        selected = candidates
    out = _assemble(batch, core, candidates, prob, selected)
    return out, {
        "n_pool": len(lm),
        "n_core": len(core),
        "n_zero_weight": len(lm) - n - len(core),
        "n_candidates": n,
        "n_draws": len(selected),
        "n_distinct_indices": int(selected.unique().numel()),
        "floor": float(floor),
        "min_probability": float(prob.min()) if n else None,
        "max_probability": float(prob.max()) if n else None,
        "proposal_ess": float(1 / prob.square().sum()) if n else 0.0,
    }


def self_check():
    """Exhaust both stages, including duplicate rows, common nodes and core hits."""
    result = {}
    # Deterministic row 0 plus two iid first-stage draws, which may also be 0.
    q = torch.tensor([0.2, 0.1, 0.7], dtype=torch.float64)
    for dtype in (torch.float64, torch.complex128):
        columns = torch.tensor([[1.0, 0.2], [0.3, 0.4], [0.0, 0.0]], dtype=dtype)
        if columns.is_complex():
            columns[1, 0] += 0.6j
        h = torch.tensor([[0.0, 0.4, 0.3], [0.4, 0.8, -0.1], [0.3, -0.1, 1.0]], dtype=dtype)
        hx = h @ columns
        # Row 2 is a common node with a nonzero residual.
        c = hx.abs().square().sum(1)
        assert c[2] > 0
        obs = torch.column_stack((columns.conj() * hx, columns.abs().square(), c))
        actual = torch.zeros_like(obs[0])
        mass = 0.0
        outcomes = 0
        for pair in product(range(3), repeat=2):
            ids = torch.tensor([0, *pair])
            logs = torch.cat((q.new_zeros(1), (2 * q[ids[1:]]).log()))
            logs[1:].masked_fill_(ids[1:] == 0, torch.inf)
            batch = MeasureBatch(ids[:, None], logs)
            candidates = torch.where(ids != 0)[0]
            core = torch.tensor([0])
            prob = (
                _probabilities(logs[candidates], columns[ids[candidates]], 0.2)
                if len(candidates)
                else q.new_empty(0)
            )
            # Explicit independent formula checks proposal as well as weights.
            if len(candidates):
                scores = columns[ids[candidates]].abs().square().sum(1) / (2 * q[ids[candidates]])
                expected_prob = (
                    0.8 * scores / scores.sum() + 0.2 / len(scores)
                    if scores.sum() > 0
                    else torch.ones_like(scores) / len(scores)
                )
                torch.testing.assert_close(prob, expected_prob, atol=1e-14, rtol=1e-14)
            for choice in product(range(len(candidates)), repeat=2 if len(candidates) else 0):
                sel = torch.tensor(choice, dtype=torch.int64)
                out = _assemble(batch, core, candidates, prob, sel)
                event = float(q[ids[1:]].prod() * prob[sel].prod())
                actual += event * (
                    (-out.log_measure).exp()[:, None] * obs[out.configurations[:, 0]]
                ).sum(0)
                mass += event
                outcomes += 1
        torch.testing.assert_close(actual, obs.sum(0), atol=1e-13, rtol=1e-13)
        assert abs(mass - 1) < 1e-13
        # Check that public sampling preserves core and does not discard nodes.
        ids = torch.tensor([0, 0, 2])
        batch = MeasureBatch(
            ids[:, None], torch.tensor([0.0, torch.inf, -math.log(2.0)], dtype=torch.float64)
        )
        pooled, stats = pool_panel(
            batch, ids == 0, columns[ids], draws=7, generator=torch.Generator().manual_seed(123)
        )
        assert stats["n_zero_weight"] == 1 and stats["n_core"] == 1
        torch.testing.assert_close((-pooled.log_measure).exp(), q.new_tensor([1.0] + [2 / 7] * 7))
        result[str(dtype)] = {
            "outcomes": outcomes,
            "max_moment_error": float((actual - obs.sum(0)).abs().max()),
            "lost_residual_without_node_support": float(c[2]),
        }
    return result


if __name__ == "__main__":
    print(json.dumps(self_check(), indent=2, allow_nan=False))
