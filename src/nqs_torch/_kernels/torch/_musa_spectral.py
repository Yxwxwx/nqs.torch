"""Cyclic Hermitian and one-sided Jacobi for a runtime which copies spectral factors to host."""

import math

import torch

from .musa import where


def maxabs(x, dim):
    # All magnitudes are nonnegative, so their int64 bit patterns have the same order.
    z = x.abs().contiguous().view(torch.int64)
    return z.amax(dim=dim, keepdim=True).contiguous().view(torch.float64)


def col_norm(x):
    scale = maxabs(x, -2)
    y = x / where(scale == 0, 1, scale)
    return (y.abs().square().sum(-2, keepdim=True).sqrt() * scale).squeeze(-2)


def pairs(n, device):
    """Round-robin indices are shape metadata. Only the rotations inspect matrix data."""
    order = list(range(n + (n & 1)))
    size = len(order)
    rounds = []
    for _ in range(size - 1):
        pq = [
            (left, right)
            for left, right in zip(order[: size // 2], reversed(order[size // 2 :]))
            if max(left, right) < n
        ]
        rounds.append(pq)
        order = [order[0], order[-1], *order[1:-1]]
    return torch.tensor(rounds, device=device, dtype=torch.int64).unbind() if n > 1 else ()


def rotate(x, p, q, c, s):
    a, b = x[..., p], x[..., q]
    x[..., p] = a * c[..., None, :] - b * s.conj().resolve_conj()[..., None, :]
    x[..., q] = a * s[..., None, :] + b * c[..., None, :]


def sorted_columns(x, order):
    return torch.gather(x, -1, order.unsqueeze(-2).expand(*x.shape[:-1], order.shape[-1]))


def decompose(x, *, hermitian=False, upper=False, full=False):
    """Hermitian eigensystem or one-sided SVD of [..., M, N], in working precision.

    A sweep visits disjoint pairs in parallel. The SVD rotates the original
    columns, retaining relative precision in small singular values.
    """
    m, n = x.shape[-2:]
    batch = x.shape[:-2]
    if not hermitian and m < n:
        v, s, uh = decompose(x.mH.resolve_conj(), full=full)
        return uh.mH.resolve_conj(), s, v.mH.resolve_conj()
    eye = torch.eye(n, device=x.device, dtype=x.dtype).expand(*batch, n, n)
    if n == 0 or not math.prod(batch):
        if hermitian:
            return x.real.new_empty((*batch, n)), eye.clone()
        u = torch.eye(m, n if not full else m, device=x.device, dtype=x.dtype).expand(
            *batch, m, m if full else n
        )
        return u.clone(), x.real.new_empty((*batch, n)), eye.clone()
    v = eye.clone(memory_format=torch.contiguous_format)
    if hermitian:
        i = torch.arange(n, device=x.device)
        h = where((i[:, None] < i) if upper else (i[:, None] > i), x, 0)
        a = (h + h.mH.resolve_conj()).contiguous()
        a.diagonal(dim1=-2, dim2=-1).copy_(x.diagonal(dim1=-2, dim2=-1).real.to(x.dtype))
    else:
        a = x.resolve_conj().contiguous().clone()
    if not bool(torch.isfinite(a).all()):
        raise torch.linalg.LinAlgError("Jacobi decomposition requires finite entries")
    if not hermitian:
        norms = col_norm(a)
        a = a / where(norms == 0, 1, norms).unsqueeze(-2)
    schedule = pairs(n, x.device)
    eps = torch.finfo(torch.float64).eps
    for _ in range(40):
        any_change = torch.zeros((), device=x.device, dtype=torch.bool)
        for pair in schedule:
            p, q = pair.unbind(-1)
            if hermitian:
                ap, aq = a[..., p, p].real, a[..., q, q].real
                cross = a[..., p, q]
                mag = cross.abs()
                # Pair-local scaling avoids overflow when diagonal signs differ.
                scale = torch.maximum(torch.maximum(ap.abs(), aq.abs()), mag)
                scale = where(scale == 0, 1, scale)
                d = (aq / scale - ap / scale) * 0.5
                off = mag / scale
                use = off > eps
            else:
                left, right = a[..., p], a[..., q]
                ap, aq = norms[..., p], norms[..., q]
                cross = (left.conj().resolve_conj() * right).sum(-2)
                mag = cross.abs()
                scale = torch.maximum(ap, aq)
                scale = where(scale == 0, 1, scale)
                al, be = ap / scale, aq / scale
                d = (be - al) * (be + al) * 0.5
                off = mag * al * be
                use = (mag > eps * 2) & (ap != 0) & (aq != 0)
            any_change |= use.any()
            denom = d.abs() + torch.hypot(d, off)
            t = where(use, where(d < 0, -off, off) / where(denom == 0, 1, denom), 0)
            c = (1 + t.square()).sqrt().reciprocal()
            s = (cross / where(mag == 0, 1, mag)) * (c * t)
            rotate(v, p, q, c, s)
            if hermitian:
                rotate(a, p, q, c, s)
                # Apply the conjugate transpose of the same rotation to the rows.
                left = a[..., p, :].clone()
                right = a[..., q, :].clone()
                a[..., p, :] = c[..., None] * left - s[..., None] * right
                a[..., q, :] = s.conj().resolve_conj()[..., None] * left + c[..., None] * right
                # A Jacobi rotation annihilates this pair exactly. Storing the
                # analytic pivot block avoids iterating on roundoff in a null eigenspace.
                a[..., p, p], a[..., q, q] = (ap - t * mag).to(x.dtype), (aq + t * mag).to(x.dtype)
                remaining = where(use, 0, cross)
                a[..., p, q], a[..., q, p] = remaining, remaining.conj().resolve_conj()
            else:
                # Rotate unit columns. Cancel the small norm analytically before rounding
                # the tangent, preserving the direction even at a subnormal singular value.
                signed = where(d < 0, -cross, cross)
                ratio = where(use, signed, 0) / where(use, denom, 1)
                next_left = (
                    left - right * (ratio.conj().resolve_conj() * be.square()).unsqueeze(-2)
                ) * c.unsqueeze(-2)
                next_right = (right + left * (ratio * al.square()).unsqueeze(-2)) * c.unsqueeze(-2)
                nl, nr = col_norm(next_left), col_norm(next_right)
                norms[..., p], norms[..., q] = ap * nl, aq * nr
                a[..., p] = next_left / where(nl == 0, 1, nl).unsqueeze(-2)
                a[..., q] = next_right / where(nr == 0, 1, nr).unsqueeze(-2)
        if not bool(any_change):
            break
    else:
        raise torch.linalg.LinAlgError("Jacobi sweeps did not converge")
    if hermitian:
        vals = a.diagonal(dim1=-2, dim2=-1).real.contiguous()
        bits = vals.view(torch.int64)
        keys = bits ^ ((bits >> 63) & 0x7FFFFFFFFFFFFFFF)
        order = keys.argsort(-1)
        return vals.gather(-1, order), sorted_columns(v, order)
    vals = norms.contiguous()
    order = vals.view(torch.int64).argsort(dim=-1, descending=True)
    vals = vals.gather(-1, order)
    u = where((vals != 0).unsqueeze(-2), sorted_columns(a, order), 0)
    # Nonzero columns already form left singular vectors. Complete an exact null
    # subspace by orthogonal projection of a well-conditioned canonical direction.
    if full and m > n:
        u = torch.cat((u, u.new_zeros((*batch, m, m - n))), -1)
    if (full and m > n) or bool((vals == 0).any()):
        live = vals > 0
        if full and m > n:
            live = torch.cat(
                (live, torch.zeros((*batch, m - n), device=x.device, dtype=torch.bool)), -1
            )
        for j in range(u.shape[-1]):
            if not bool((~live[..., j]).any()):
                continue
            rem = 1 - u.abs().square().sum(-1)
            ix = rem.clamp_min(0).contiguous().view(torch.int64).argmax(-1)
            z = (torch.arange(m, device=x.device) == ix[..., None]).to(x.dtype)[..., None]
            for _ in range(2):
                coeff = (u.conj().resolve_conj() * z).sum(-2, keepdim=True)
                z = z - (u * coeff).sum(-1, keepdim=True)
            norm = col_norm(z)
            z = z.squeeze(-1) / where(norm == 0, 1, norm)
            u[..., j] = where(live[..., j, None], u[..., j], z)
    return u, vals, sorted_columns(v, order).mH.resolve_conj()
