"""Spin-projected control variates for a deterministic stratum and its IID tail."""

from __future__ import annotations

from collections import defaultdict
from math import comb

import numpy as np
import torch


class SpinMeasure:
    """Change row coordinates without changing expected Gram matrices.

    Use only for highest-weight S=Ms spin-pure channels in the spatial
    0/alpha/beta/pair basis. H and every derivative must preserve this sector.
    Input rows already include sqrt(weight). The first core rows are exact
    and distinct. The rest are full-support draws on the complement with
    weight 1/(m q). Rebuild this map for each batch, keeping the same core.

    For core restriction R and spin projector P, select resolved positive
    modes of A = R P R†. With D the inverse on these modes and zero elsewhere,
    Pi = P R† D R P is an orthogonal projector. On the core amplify selected
    modes by 1/sqrt(lambda), leaving others intact. On the tail measure
    (I-Pi) psi by subtracting the prediction from the core. Then the squared
    core norm is ||Pi psi||² + ||R (I-Pi) psi||². IID quadrature estimates
    the remaining norm without bias for fixed columns. The same identity
    holds for all cross terms by polarization, not for nonlinear ratios.
    """

    def __init__(self, rows, weights, core, *, max_group=256):
        if (
            rows.ndim != 2
            or not rows.shape[1]
            or rows.dtype != torch.long
            or weights.shape != (len(rows),)
            or weights.dtype != torch.float64
            or not 0 < core <= len(rows)
            or max_group < 1
        ):
            raise ValueError("expected spatial configurations, FP64 weights and a core size")
        self.size = len(rows)
        x = rows.detach().cpu().numpy()
        w = weights.detach().cpu().numpy()
        if not np.isfinite(w).all() or (w <= 0).any() or (w[:core] != 1).any():
            raise ValueError("expected unit core and positive finite tail weights")
        if (x < 0).any() or (x > 3).any():
            raise ValueError("invalid spatial configuration")
        beta = x == 2
        nb = beta.sum(1)
        na = (x == 1).sum(1)
        pairs = (x == 3).sum(1)
        if na[0] < nb[0] or np.ptp(na + pairs) or np.ptp(nb + pairs):
            raise ValueError("expected a common highest-weight electron sector")
        _, ids = np.unique(x, axis=0, return_inverse=True)
        ids = ids.ravel()
        if len(np.unique(ids[:core])) != core or np.isin(ids[core:], ids[:core]).any():
            raise ValueError("core must be unique and disjoint from the tail")
        _, charges, counts = np.unique(
            (x & 1) + (x >> 1), axis=0, return_inverse=True, return_counts=True
        )
        order = charges.ravel().argsort(kind="stable")
        buckets = defaultdict(list)
        for indices in np.split(order, counts.cumsum()[:-1]):
            n = int(np.searchsorted(indices, core))
            if not n or n > max_group:
                continue
            i = indices[0]
            a, b = int(na[i]), int(nb[i])
            if n == comb(a + b, b):
                continue
            # Matrix elements of P depend on the number of exchanged spins.
            table = np.array([(a - b + 1) / (a + 1) * (-1) ** d / comb(a, d) for d in range(b + 1)])
            mask = beta[indices].astype(np.int64)
            kernel = table[b - mask @ mask[:n].T]
            eig, u = np.linalg.eigh(kernel[:n])
            # Retain poorly resolved modes in the ordinary estimator. This
            # decision must depend only on deterministic rows, never tail hits.
            keep = eig > 1.0e-7
            u = u[:, keep]
            inv = 1 / np.sqrt(eig[keep])
            change = (u * (inv - 1)) @ u.T
            predict = -(kernel[n:] @ u * inv**2) @ u.T
            predict *= np.sqrt(w[indices[n:], None])
            shape = (1 << (n - 1).bit_length(), 1 << (len(indices) - 1).bit_length())
            buckets[shape].append((indices, np.vstack((change, predict))))
        self.blocks = []
        for (width, height), parts in buckets.items():
            mat = np.zeros((len(parts), height, width))
            at = np.zeros((len(parts), height), dtype=np.int64)
            valid = np.zeros_like(at, dtype=bool)
            for j, (index, block) in enumerate(parts):
                m, n = block.shape
                mat[j, :m, :n] = block
                at[j, :m] = index
                valid[j, :m] = True
            # Zero padding contributes neither to the action nor its adjoint.
            for_matrix = torch.as_tensor(mat, device=rows.device)
            self.blocks.append(
                (
                    torch.as_tensor(at, device=rows.device),
                    torch.as_tensor(valid, device=rows.device),
                    for_matrix,
                )
            )

    def __call__(self, data, *, adjoint=False):
        """Apply to [..., rows, heads] or pull a cotangent back to weighted rows."""
        if (
            data.ndim < 2
            or data.shape[-2] != self.size
            or data.dtype not in (torch.float64, torch.complex128)
        ):
            raise ValueError("expected FP64 or complex128 channels on the bound rows")
        z = data.movedim(-2, 0)
        source = z.reshape(self.size, -1)
        result = source.clone()
        for at, valid, mat in self.blocks:
            if at.device != data.device:
                raise ValueError("row map and channels must share a device")
            if adjoint:
                mat = mat.mT
            m, n = mat.shape[1:]
            src = at[:, :n]
            dest = at[:, :m]
            delta = mat.to(data.dtype) @ source[src]
            mask = valid[:, :m]
            # In adjoint mode some of the short groups have tail rows
            # within the padded output width. Their correction is zero.
            result[dest[mask]] += delta[mask]
        return result.view(z.shape).movedim(0, -2)
