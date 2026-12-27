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


@triton.jit
def _prepare_born(
    phi,
    rows,
    replica,
    trial,
    peaks,
    duplicates,
    sr,
    sc,
    n,
    K: tl.constexpr,
    T: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    j = tl.arange(0, T)
    valid = i < n
    col = j < K
    row = tl.load(rows + i[:, None] * sr + j[None, :] * sc, valid[:, None] & col[None, :], 0.0)
    peak = tl.max(tl.abs(row), 1)
    peak = tl.where(tl.sum((row != row).to(tl.int32), 1) > 0, float("nan"), peak)
    bad = libdevice.isfinited(peak) == 0
    tl.store(peaks + i, peak, valid)
    r = tl.load(replica + i, valid, 0)
    pos = (i[:, None, None] * K + j[None, :, None]) * K + j[None, None, :]
    mask = valid[:, None, None] & col[None, :, None] & col[None, None, :]
    current = tl.load(phi + pos, mask, 0.0)
    row = tl.where(bad[:, None], 0.0, row)
    v = tl.where(j[None, :, None] == r[:, None, None], row[:, None, :], current)
    tl.store(trial + pos, v, mask)
    left = v[:, :, None, :]
    right = v[:, None, :, :]
    same = tl.sum((left != right).to(tl.int32), 3) == 0
    opposite = tl.sum((left != -right).to(tl.int32), 3) == 0
    pair = (j[None, :, None] < j[None, None, :]) & col[None, None, :]
    any_pair = tl.sum(tl.sum(((same | opposite) & pair).to(tl.int32), 2), 1) > 0
    tl.store(duplicates + i, any_pair, valid)


def prepare_born(phi, rows, replica):
    """Update one replica and check exact signed duplicates before ordinary pivoted LU."""
    n, k, _ = phi.shape
    if rows.shape != (n, k) or rows.device != phi.device:
        raise ValueError("expected one amplitude per chain and state on the proposal device")
    trial = torch.empty_like(phi)
    peak = phi.new_empty(n)
    duplicates = phi.new_empty(n, dtype=torch.bool)
    t = triton.next_power_of_2(k)
    # At most 512 pairwise component comparisons per program for K <= 8.
    b = min(16, 512 // t**3)
    with torch.cuda.device(phi.device):
        _prepare_born[(triton.cdiv(n, b),)](
            phi, rows, replica, trial, peak, duplicates, *rows.stride(), n, k, t, b, num_warps=1
        )
    det = torch.linalg.slogdet(trial).logabsdet
    return trial, peak, det.masked_fill_(duplicates, -torch.inf)


@triton.jit
def _accept_born(
    x,
    lu,
    phi,
    replica,
    row,
    new_lu,
    new_phi,
    det,
    peak,
    legal,
    correction,
    uniform,
    tally,
    n,
    k: tl.constexpr,
    sites: tl.constexpr,
    B: tl.constexpr,
    L: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    j = tl.arange(0, L)
    valid = i < n
    proposal = tl.load(new_lu + i, valid, 0.0)
    ratio = proposal - tl.load(lu + i, valid, 0.0)
    if correction is not None:
        ratio += tl.load(correction + i, valid, 0.0)
    u = tl.load(uniform + i, valid, 1.0)
    allowed = tl.load(legal + i, valid, False)
    finite = libdevice.isfinited(proposal) != 0
    accept = (
        allowed & finite & (libdevice.log(tl.maximum(u, tl.full((), 1e-300, tl.float64))) < ratio)
    )
    amplitude = tl.load(peak + i, valid, 0.0)
    singular = tl.load(det + i, valid, 0.0) == -float("inf")
    m = i[:, None] * (k * k) + j[None, :]
    values = tl.load(new_phi + m, valid[:, None] & (j[None, :] < k * k), 1.0)
    # Retry eagerly if a singular tuple may contain a scaled-away component.
    lost = singular & (tl.sum((values == 0.0).to(tl.int32), 1) > 0)
    retry = allowed & (
        lost
        | (amplitude == 0)
        | (libdevice.isfinited(amplitude) == 0)
        | (~finite & (proposal != -float("inf")))
    )
    r = tl.load(replica + i, valid, 0)
    a = (i * k + r)[:, None] * sites + j[None, :]
    mask = valid[:, None] & (j[None, :] < sites)
    before = tl.load(x + a, mask, 0)
    after = tl.load(row + i[:, None] * sites + j[None, :], mask, 0)
    moved = tl.sum((before != after).to(tl.int32), 1) > 0
    tl.store(x + a, after, accept[:, None] & (j[None, :] < sites))
    tl.store(phi + m, values, accept[:, None] & (j[None, :] < k * k))
    tl.store(lu + i, proposal, accept)
    # An accepted null move counts as an acceptance but not a change.
    tl.store(tally + i, tl.load(tally + i, valid, 0) + accept.to(tl.int64), valid)
    tl.store(tally + n + i, tl.load(tally + n + i, valid, 0) + (accept & moved).to(tl.int64), valid)
    tl.store(tally + 2 * n + i, tl.load(tally + 2 * n + i, valid, 0) + retry.to(tl.int64), valid)


def advance_born(
    x, lu, phi, replica, row, new_lu, new_phi, det, peak, legal, correction, uniform, tally
):
    """Advance contiguous graph-private Born tuples after the ordinary determinant check."""
    n, k, sites = x.shape
    width = triton.next_power_of_2(max(sites, k * k))
    b = min(16, 128 // width)
    with torch.cuda.device(x.device):
        _accept_born[(triton.cdiv(n, b),)](
            x,
            lu,
            phi,
            replica,
            row,
            new_lu,
            new_phi,
            det,
            peak,
            legal,
            correction,
            uniform,
            tally,
            n,
            k,
            sites,
            b,
            width,
        )
