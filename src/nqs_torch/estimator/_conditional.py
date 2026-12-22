"""Streaming conditional weak forms with an optional deterministic core."""

import torch
import torch.distributed as dist

from ._product_forms import _sum, _weight


def _batches(x, weights, site, levels, core, chunk, group):
    # Only sampled spectator tuples get local IDs. No global Fock-space key.
    if core is None:
        core = x[:0]
    if (
        core.dtype != x.dtype
        or core.ndim != 2
        or core.shape[1:] != x.shape[1:]
        or core.device != x.device
    ):
        raise ValueError("expected matching core and sample layouts")
    core = torch.unique(core, dim=0)
    if len(core) and ((core[:, site] < 0) | (core[:, site] >= levels)).any():
        raise ValueError("invalid core occupation")
    if group is None:
        local = core
    else:
        local = core[dist.get_rank(group) :: dist.get_world_size(group)]
    for i in range(0, len(local), chunk):
        rows = local[i : i + chunk]
        yield rows, weights.new_ones(len(rows))
    if not len(x):
        return
    compressed, inv = torch.unique(x, dim=0, return_inverse=True)
    mass = weights.new_zeros(len(compressed)).index_add_(0, inv, weights)
    projected = core.clone()
    projected[:, site] = 0
    _, labels = torch.unique(torch.cat((projected, compressed)), dim=0, return_inverse=True)
    first, last = labels.split((len(core), len(compressed)))
    exact = (first * levels + core[:, site]).sort().values
    for start in range(0, len(compressed) * levels, chunk):
        stop = min(len(compressed) * levels, start + chunk)
        idx = torch.arange(start, stop, device=x.device)
        row = idx // levels
        occ = idx % levels
        if len(exact):
            key = last[row] * levels + occ
            pos = torch.searchsorted(exact, key).clamp_max(len(exact) - 1)
            keep = exact[pos] != key
            row, occ = row[keep], occ[keep]
        if len(row):
            batch = compressed[row]
            batch[:, site] = occ
            yield batch, mass[row]


@torch.no_grad()
def conditional_forms(
    action, x, log_prob, site: int, levels: int, *, core=None, chunk=2048, group=None
):
    """Return F†F and F†HF with one full local sum per sampled spectator.

    Pass IID rows and log densities from a spectator proposal, including
    duplicates and a zero placeholder at the summed site. The complete local
    ladder must be admissible at each spectator. The same optional set of
    exact core rows is supplied on every rank. Its intersection with a draw
    contributes only to the exact term. All draws count in the denominator.

    The callback returns two [rows, columns] arrays, F and HF, before
    importance weighting. It must accept an empty batch on empty ranks.
    """
    if (
        x.dtype != torch.int64
        or x.ndim != 2
        or not 0 <= site < x.shape[1]
        or levels < 1
        or chunk < 1
    ):
        raise ValueError("invalid configuration layout or ladder size")
    if (
        log_prob.dtype != torch.float64
        or log_prob.shape != (len(x),)
        or log_prob.device != x.device
    ):
        raise ValueError("expected one FP64 log probability per spectator")
    # Propagate invalid local placeholders through the collective weight check.
    w = _weight(log_prob.masked_fill(x[:, site] != 0, torch.nan), group)
    s = k = None
    for rows, mass in _batches(x, w, site, levels, core, chunk, group):
        f, hf = action(rows)
        if f.ndim != 2 or f.shape != hf.shape or len(f) != len(rows):
            raise ValueError("invalid action layout")
        bra = f.mH * mass
        if s is None or k is None:
            s, k = bra @ f, bra @ hf
        else:
            s.addmm_(bra, f)
            k.addmm_(bra, hf)
    if s is None or k is None:
        template, _ = action(x[:0])
        s = template.new_zeros((template.shape[1],) * 2)
        k = torch.zeros_like(s)
    return _sum(s, group), _sum(k, group)
