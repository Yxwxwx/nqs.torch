"""Small weak-form matrices from IID bra rows or independent factor pools."""

import torch
import torch.distributed as dist


def _sum(x, group):
    if group is not None:
        x = x.contiguous().clone()
        dist.all_reduce(x, group=group)
    return x


def _weight(log_prob, group):
    # Reduce validity with the count so one bad shard cannot strand the other ranks.
    inv = (-log_prob).exp()
    invalid = (~torch.isfinite(inv) | (inv <= 0)).any()
    count, bad = _sum(torch.stack((inv.new_tensor(len(inv)), invalid.to(inv.dtype))), group)
    if count <= 0 or bad:
        raise ValueError("empty global pool or invalid density")
    return inv / count


def evaluate_columns(u, v, cores):
    return torch.einsum("ia,kab,ib->ik", u, cores, v)


def row_action(operator, x, values, tau, edge_chunk=8192):
    """Apply H to all frozen columns. The centers can include exact nodes."""
    diag, offsets, ket, element = operator.connections(x, tau)
    q = values(x)
    hq = diag[:, None] * q
    owner = torch.arange(len(x), device=x.device).repeat_interleave(
        offsets.diff(), output_size=len(ket)
    )
    for start in range(0, len(ket), edge_chunk):
        sl = slice(start, start + edge_chunk)
        hq.index_add_(0, owner[sl], element[sl, None] * values(ket[sl]))
    return q, hq


@torch.no_grad()
def joint_forms(operator, values, x, log_prob, tau, *, chunk=128, group=None):
    """Return S and K using an exact one-hop action on each sampled row."""
    w = _weight(log_prob, group)
    # Preserve the correct shape and dtype on an empty rank.
    z = values(x[:0])
    s = z.new_zeros((z.shape[1],) * 2)
    k = torch.zeros_like(s)
    for start in range(0, len(x), chunk):
        sl = slice(start, start + chunk)
        q, hq = row_action(operator, x[sl], values, tau)
        bra = q.mH * w[sl]
        s += bra @ q
        k += bra @ hq
    return _sum(s, group), _sum(k, group)


def _merge_occupations(rows, weights):
    """Sum individual quadrature weights of repeated oscillator strings on this rank."""
    if len(rows) < 2 or not rows.numel() or rows.device.type not in ("cpu", "cuda"):
        return rows, weights
    unique, inverse, counts = torch.unique(rows, dim=0, return_inverse=True, return_counts=True)
    if len(unique) == len(rows):
        return rows, weights
    # Keep a fixed addition order within each string. The segment lengths
    # come from this same inverse map and sum to the original local size.
    order = inverse.argsort(stable=True)
    return unique, torch.segment_reduce(weights[order], "sum", lengths=counts, unsafe=True)


@torch.no_grad()
def pool_forms(operator, electronic, vibration, cores, e_pool, v_pool, tau, *, group=None):
    """Reduce each side globally before contracting. The Cartesian grid is implicit."""
    d, le = e_pool
    y, lv = v_pool
    we, wv = _weight(le, group), _weight(lv, group)
    # Only the Cartesian form permits independent regrouping. Normalize
    # with the global number of draws before evaluating each distinct row.
    y, wv = _merge_occupations(y, wv)
    u, v = electronic(d), vibration(y)
    lhs = u.mH * we
    rhs = v.mH * wv
    left = cores.flatten(1).conj()

    def contract(x, z):
        a = _sum(lhs @ x, group)
        b = _sum(rhs @ z, group)
        if cores.ndim == 2:
            return cores.mH @ (a * b) @ cores
        transformed = (a @ cores) @ b.T
        return left @ transformed.flatten(1).T

    s = contract(u, v)
    k = torch.zeros_like(s)
    for weight, au, bv in operator.factor_actions(d, y, u, v, electronic, vibration, tau):
        k += weight * contract(au, bv)
    return s, k


@torch.no_grad()
def paired_forms(operator, electronic, vibration, cores, e_pool, v_pool, tau, *, group=None):
    """Evaluate independent joint rows by zipping the same two factor pools.

    Unlike pool_forms, this estimates N matched rows only. It uses the same
    one-body evaluations to enable equal-cost comparisons and handles nodes
    without evaluating any local amplitude ratio.
    """
    d, le = e_pool
    y, lv = v_pool
    if len(d) != len(y):
        raise ValueError("joint evaluation needs one oscillator row per electronic row")
    w = _weight(le + lv, group)
    u, v = electronic(d), vibration(y)

    def contract(a, b):
        return (a * b) @ cores if cores.ndim == 2 else evaluate_columns(a, b, cores)

    q = contract(u, v)
    hq = torch.zeros_like(q)
    for weight, au, bv in operator.factor_actions(d, y, u, v, electronic, vibration, tau):
        hq += weight * contract(au, bv)
    left = q.mH * w
    return _sum(left @ q, group), _sum(left @ hq, group)
