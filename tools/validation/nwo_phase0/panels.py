"""Deterministic panel construction and independent A/B readout streams for NWO Phase 0."""

from __future__ import annotations

from typing import Sequence

import torch

from nqs_torch.estimator import NWOReference
from nqs_torch.sampler import MeasureBatch

from .common import neutral_readout_policy, stream_seed


def draw_neutral_panels(
    H,
    ref: NWOReference,
    *,
    stream: str,
    case_id: str,
    seed: int,
    attempt: int,
    panel_size: int,
    n_panels: int,
    extra: dict | None = None,
    device: str | torch.device = "cpu",
) -> tuple[list[MeasureBatch], list[int]]:
    """Draw ``n_panels`` independent neutral StratifiedMeasure panels from deterministic keys.

    For shared audit streams (``audit_a``, ``audit_b``, ``dev_a``, ``dev_b``), ``extra`` must
    NOT include the arm name so all three arms share identical physical centers.
    """
    pol = neutral_readout_policy(H, ref, panel_size)
    batches: list[MeasureBatch] = []
    keys: list[int] = []
    for pid in range(int(n_panels)):
        payload = {
            "stream": stream,
            "case": case_id,
            "seed": int(seed),
            "attempt": int(attempt),
            "panel_id": pid,
        }
        if extra:
            payload.update(extra)
        k = stream_seed(payload)
        batches.append(pol.draw(H.space, k, device=device))
        keys.append(k)
    return batches, keys


def draw_ab_audit_panels(
    H,
    ref: NWOReference,
    *,
    case_id: str,
    seed: int,
    attempt: int,
    panel_size: int,
    panels_a: int = 4,
    panels_b: int = 8,
    stream_prefix: str = "audit",
    device: str | torch.device = "cpu",
) -> tuple[list[MeasureBatch], list[MeasureBatch], dict[str, Sequence[int]]]:
    """Draw arm-agnostic A and B audit panels for a given (case, seed, attempt)."""
    a_batches, a_keys = draw_neutral_panels(
        H,
        ref,
        stream=f"{stream_prefix}_a",
        case_id=case_id,
        seed=seed,
        attempt=attempt,
        panel_size=panel_size,
        n_panels=panels_a,
        device=device,
    )
    b_batches, b_keys = draw_neutral_panels(
        H,
        ref,
        stream=f"{stream_prefix}_b",
        case_id=case_id,
        seed=seed,
        attempt=attempt,
        panel_size=panel_size,
        n_panels=panels_b,
        device=device,
    )
    return a_batches, b_batches, {"a_keys": a_keys, "b_keys": b_keys}


__all__ = ["draw_ab_audit_panels", "draw_neutral_panels"]
