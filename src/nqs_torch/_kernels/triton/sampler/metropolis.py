"""FP64 Hastings acceptance and rank-local counters on the caller's stream."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _advance(
    x,
    candidate,
    real,
    imag,
    trial_real,
    trial_imag,
    legal,
    correction,
    uniform,
    out,
    out_real,
    out_imag,
    invalid,
    count,
    batch,
    SITES: tl.constexpr,
    X: tl.constexpr,
    CANDIDATE: tl.constexpr,
    LOG: tl.constexpr,
    TRIAL: tl.constexpr,
    LEGAL: tl.constexpr,
    CORRECTION: tl.constexpr,
    OUT_LOG: tl.constexpr,
    POWER: tl.constexpr,
    COMPLEX: tl.constexpr,
    HAS_CORRECTION: tl.constexpr,
    COUNT: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    row = (tl.program_id(0) * ROWS + tl.arange(0, ROWS)).to(tl.int64)
    site = tl.arange(0, COLS)
    active = row < batch
    within = active[:, None] & (site[None, :] < SITES)
    prev = tl.load(real + row * LOG, active, 0.0)
    new = tl.load(trial_real + row * TRIAL, active, 0.0)
    allowed = tl.load(legal + row * LEGAL, active, False)
    finite = libdevice.isfinited(new) != 0
    valid = finite | (new == -float("inf"))
    if COMPLEX:
        phase = tl.load(trial_imag + row * TRIAL, active, 0.0)
        valid &= libdevice.isfinited(phase) != 0
    failed = ~valid
    ratio = tl.full((), POWER, tl.float64) * (new - prev)
    accept = allowed & finite & valid
    if HAS_CORRECTION:
        delta = tl.load(correction + row * CORRECTION, active, 0.0).to(tl.float64)
        correction_finite = libdevice.isfinited(delta) != 0
        failed |= allowed & ~correction_finite & (delta != -float("inf"))
        ratio += delta
        accept &= correction_finite
    u = tl.load(uniform + row, active, 0.0)
    accept &= libdevice.log(u) < ratio

    source = tl.load(x + row[:, None] * X[0] + site[None, :] * X[1], within, 0)
    target = tl.load(
        candidate + row[:, None] * CANDIDATE[0] + site[None, :] * CANDIDATE[1], within, 0
    )
    tl.store(
        out + row[:, None] * SITES + site[None, :],
        tl.where(accept[:, None], target, source),
        within,
    )
    tl.store(out_real + row * OUT_LOG, tl.where(accept, new, prev), active)
    if COMPLEX:
        old_phase = tl.load(imag + row * LOG, active, 0.0)
        tl.store(out_imag + row * OUT_LOG, tl.where(accept, phase, old_phase), active)
    if tl.sum((active & failed).to(tl.int32), 0) > 0:
        tl.atomic_or(invalid, 1, sem="relaxed")
    if COUNT:
        moved = tl.sum(((source != target) & within).to(tl.int32), 1) > 0
        accepted = tl.sum((active & accept & moved).to(tl.int64), 0)
        tl.atomic_add(count, accepted, sem="relaxed")


def advance(x, candidate, logs, trial, legal, correction, uniform, power, invalid, count):
    """Update [chains, sites] configurations and [chains] real or complex logs."""
    out = x.new_empty(x.shape)
    out_logs = logs.new_empty(logs.shape)
    logs, trial = (values.resolve_conj().resolve_neg() for values in (logs, trial))
    complex_logs = logs.is_complex()
    real, trial_real, result = logs.real, trial.real, out_logs.real
    phase, trial_phase, out_phase = (
        (logs.imag, trial.imag, out_logs.imag)
        if complex_logs
        else (
            real,
            trial_real,
            result,
        )
    )
    if correction is not None:
        torch.promote_types(correction.dtype, torch.float64)
        correction = correction.resolve_neg()
    sites = x.shape[1]
    with torch.cuda.device(x.device):
        # One CTA writes disjoint chains. Only the diagnostic scalars share addresses.
        _advance[(triton.cdiv(len(x), 4),)](
            x,
            candidate,
            real,
            phase,
            trial_real,
            trial_phase,
            legal,
            real if correction is None else correction,
            uniform,
            out,
            result,
            out_phase,
            invalid,
            invalid if count is None else count,
            len(x),
            sites,
            x.stride(),
            candidate.stride(),
            real.stride(0),
            trial_real.stride(0),
            legal.stride(0),
            0 if correction is None else correction.stride(0),
            result.stride(0),
            power,
            complex_logs,
            correction is not None,
            count is not None,
            4,
            triton.next_power_of_2(sites),
            num_warps=1 if sites <= 32 else 4,
            enable_fp_fusion=False,
        )
    return out, out_logs
