"""Fixed-order single-layer boundary MPS for open rectangular PEPS."""

from math import prod

import numpy as np
import torch
from torch import nn

from nqs_torch._wavefunction import _require

from ._contraction import rescale
from ._graded import _graded_layout, _sign


def _kept_space(rho, chi):
    # Only the spectral projector matters. Its differential couples retained
    # and discarded spaces, never two eigenvectors within the same space.
    # This avoids eigenvector gauge derivatives and repeated null eigenvalues.
    # Batched CUDA eigh can return non-orthogonal vectors on rank-deficient
    # complex inputs. For positive semidefinite rho use its left singular space.
    if rho.is_cuda and rho.is_complex():
        vectors, values, _ = torch.linalg.svd(rho.detach(), full_matrices=False)
        vectors, values = vectors.flip(-1), values.flip(-1)
    else:
        values, vectors = torch.linalg.eigh(rho.detach())
    keep = vectors[..., -chi:]
    floor = 64 * torch.finfo(values.dtype).eps * values[..., -1:].abs()
    # A split inside a positive degenerate multiplet does not define a
    # differentiable, reproducible projector. Null tails are harmless.
    edge = values[..., -chi]
    _require(
        ((edge - values[..., -chi - 1] > floor[..., 0]) | (edge <= floor[..., 0])).all(),
        "unresolved PEPS truncation gap, increase boundary_chi",
    )
    basis = keep
    if torch.is_grad_enabled() or torch._C._are_functorch_transforms_active():
        rest = vectors[..., :-chi]
        gap = values[..., None, -chi:] - values[..., :-chi, None]
        resolved = gap > floor[..., None]
        inverse = torch.where(resolved, gap, 1.0).reciprocal() * resolved
        coupling = rest.mH @ ((rho - rho.detach()) @ keep)
        basis = keep + rest @ (coupling * inverse)
    mass = values.clamp_min(0)
    total = mass.sum(-1)
    loss = mass[..., :-chi].sum(-1) / torch.where(total == 0, 1.0, total)
    return basis, loss


def _compress(row, chi):
    """Left-to-right spectral truncation using the full right norm environments."""
    last = max((j for j, a in enumerate(row) if a.shape[-1] > chi), default=-1)
    if last < 0:
        return row, row[0].real.new_zeros(len(row[0]))
    right = [None] * len(row)
    b = len(row[0])
    env = row[-1].new_ones((b, 1, 1))
    for j in range(len(row) - 1, 0, -1):
        a = row[j]
        env = (a.flatten(1, 2) @ env).view_as(a).flatten(2) @ a.flatten(2).mH
        env, _ = rescale(env)
        right[j - 1] = env

    out = []
    lost = row[0].real.new_zeros(b)
    carry = None
    for j, a in enumerate(row):
        if carry is not None:
            a = (carry @ a.flatten(2)).reshape(b, -1, *a.shape[2:])
        left, d = a.shape[1:3]
        carry = None
        # Even narrow bonds before the last cut must be left-isometric
        # for the reduced density matrix and discarded weight to be valid.
        if j > last:
            out.append(a)
            continue
        matrix = a.flatten(1, 2)
        if left * d <= chi:
            # Move the entire left space through the cut without a factorization.
            basis = torch.eye(left * d, dtype=a.dtype, device=a.device).expand(b, -1, -1)
            carry = matrix
        else:
            rho = matrix @ right[j] @ matrix.mH
            basis, loss = _kept_space(rho, chi)
            lost = lost + (1 - lost) * loss
            carry = basis.mH @ matrix
        out.append(basis.reshape(b, left, d, -1))
    return out, lost


def _axes(tn, tensors, inds):
    if not hasattr(tn, "Lx") or not hasattr(tn, "Ly") or len(tensors) != len(inds):
        raise ValueError("boundary_chi requires one tensor per site on an open PEPS")
    grid = [[tn.site_ind(i, j) for j in range(tn.Ly)] for i in range(tn.Lx)]
    if tn.Lx < tn.Ly:
        grid = list(zip(*grid, strict=True))
    if {name for row in grid for name in row} != set(inds):
        raise ValueError("PEPS physical indices do not match site_inds")
    owner = {name: i for i, t in enumerate(tensors) for name in t.inds if name in inds}
    if len(owner) != len(inds) or len(set(owner.values())) != len(tensors):
        raise ValueError("boundary_chi requires exactly one physical leg per site tensor")
    order = []
    for i, row in enumerate(grid):
        for j, name in enumerate(row):
            tid = owner[name]
            t = tensors[tid]
            bonds = []
            for u, v in ((i, j - 1), (i - 1, j), (i + 1, j), (i, j + 1)):
                if not (0 <= u < len(grid) and 0 <= v < len(row)):
                    bonds.append(None)
                    continue
                common = set(t.inds).intersection(tensors[owner[grid[u][v]]].inds)
                if len(common) != 1:
                    raise ValueError("expected one bond between adjacent PEPS sites")
                bonds.append(common.pop())
            names = [k for k in bonds if k is not None]
            if len(names) != len(t.inds) - 1 or set(names) != set(t.inds) - {name}:
                raise ValueError("boundary_chi requires open rectangular nearest-neighbor bonds")
            order.append((tid, inds.index(name), bonds))
    return len(grid[0]), order


class BoundaryMPS(nn.Module):
    """Sweep along the longer axis. Each selected tensor is left, up, down, right."""

    parity: torch.Tensor
    swaps: torch.Tensor

    def __init__(self, tn, tensors, inds, space, reference, device, chi, budget):
        super().__init__()
        self.chi = chi
        self.width, order = _axes(tn, tensors, inds)
        self.fixed_bytes = 0
        self.row_bytes = 0
        self.sites = []
        self.graded = reference is not None

        def keep(name, array):
            t = torch.as_tensor(np.ascontiguousarray(array), device=device)
            self.register_buffer(name, t, persistent=False)
            self.fixed_bytes += t.nbytes
            return name

        if self.graded:
            parity = np.zeros((len(inds), max(space.dims)), dtype=np.int64)
            for i, charges in enumerate(space.charges):
                parity[i, : len(charges)] = [q.is_fermion for q in charges]
            keep("parity", parity)
            seq = [site for _, site, _ in reversed(order)]
            swaps = [(a, b) for i, a in enumerate(seq) for b in seq[:i] if b > a]
            keep("swaps", np.array(swaps, dtype=np.int64).reshape(-1, 2))
            self.row_bytes += 64 * (len(swaps) + len(seq))
        max_rank = 1
        max_bond = max(max(t.shape) for t in tensors)
        for k, (tid, site, bonds) in enumerate(order):
            t = tensors[tid]
            if self.fixed_bytes + 10 * prod(t.shape) > budget:
                raise MemoryError("PEPS selection tables exceed memory budget")
            names = [n for n in bonds if n is not None]
            shape = tuple(t.shape[t.inds.index(n)] if n is not None else 1 for n in bonds)
            if self.graded:
                a = t.data
                if not a.fermionic or a.dummy_modes or a.symmetry.parity(a.charge):
                    raise ValueError(
                        "sparse boundary contraction requires even fermionic tensors without dummy modes"
                    )
                _, lookup, legs, _ = _graded_layout(t, reference)
                # Bring incoming legs together in reversed graded order, then
                # undo the reversal numerically. Reverse dual pair orientations.
                incoming = [n for n in bonds[:2] if n is not None]
                perm = [list(legs).index(n) for n in names]
                rev = perm[: len(incoming)][::-1] + perm[len(incoming) :]
                flips = [list(legs).index(n) for n in incoming if legs[n][0]]
                sign = _sign(list(legs.values()), rev, flips)
                if len(incoming) == 2:
                    sign = sign.swapaxes(0, 1)
                table = lookup.transpose(0, *(n + 1 for n in perm)) * sign
                odd = legs[bonds[1]][1] if bonds[1] is not None else np.zeros(1, bool)
                keep(f"up{k}", odd)
            else:
                perm = [t.inds.index(n) for n in [inds[site], *names]]
                table = np.arange(1, prod(t.shape) + 1).reshape(t.shape).transpose(perm)
            table = table.reshape(-1, *shape)
            keep(f"idx{k}", np.maximum(abs(table) - 1, 0))
            if self.graded:
                keep(f"sgn{k}", np.sign(table).astype(np.int8))
            self.sites.append((tid, site))
            horizontal, _, d, r = shape
            # Account for absorbed MPO, environments, spectral work and reverse AD.
            j = k % self.width
            left = horizontal * max_rank if j else 1
            right = r * max_rank if j + 1 < self.width else 1
            cut = chi * d if j and j + 1 < self.width and max_rank * max_bond > chi else d
            if j + 1 == self.width:
                max_rank = min(chi, max_rank * max_bond)
            self.row_bytes += 16 * (
                10 * left * d * right + 8 * right**2 + 12 * cut**2 + 8 * prod(t.shape)
            )
        if self.fixed_bytes + self.row_bytes > budget:
            raise MemoryError("one boundary MPS and its contraction workspace exceed memory budget")

    def forward(self, arrays, x, exponent, corrections=None, *, diagnostics=False):
        b = len(x)
        scale = x.new_full((b,), exponent, dtype=torch.float64)
        worst = torch.zeros_like(scale)
        p = None
        if self.graded:
            p = self.parity[torch.arange(x.shape[1], device=x.device), x]
        boundary = []
        for start in range(0, len(self.sites), self.width):
            row = []
            prefix = x.new_zeros(b)
            for j in range(self.width):
                k = start + j
                tid, site = self.sites[k]
                idx = getattr(self, f"idx{k}")[x[:, site]]
                a = arrays[tid]
                base = torch.cat([v.flatten() for v in a.values()]) if self.graded else a.flatten()
                selected = base[idx]
                if corrections is not None:
                    selected = selected + corrections[tid].gather(1, idx.flatten(1)).reshape_as(idx)
                if p is not None:
                    # Crossing the unabsorbed upper legs gives the XOR of
                    # physical parities to the left times the incoming parity.
                    phase = 1 - 2 * (prefix[:, None] & getattr(self, f"up{k}"))
                    selected = (
                        selected
                        * getattr(self, f"sgn{k}")[x[:, site]]
                        * phase[:, None, :, None, None]
                    )
                    prefix = prefix ^ p[:, site]
                selected, norm = rescale(selected)
                scale = scale + norm
                if not boundary:
                    row.append(selected.squeeze(2))
                else:
                    merged = torch.einsum("baic,blidr->baldcr", boundary[j], selected)
                    value, norm = rescale(merged.flatten(1, 2).flatten(-2))
                    row.append(value)
                    scale = scale + norm
            if start + self.width == len(self.sites):
                value = row[0].squeeze(2)
                for t in row[1:]:
                    value, norm = rescale(value @ t.squeeze(2))
                    scale = scale + norm
                value = value.reshape(b)
                if p is not None:
                    sign = (p[:, self.swaps[:, 0]] & p[:, self.swaps[:, 1]]).sum(1)
                    value = value * (1 - 2 * (sign % 2))
                return (value, scale, worst) if diagnostics else (value, scale)
            boundary, loss = _compress(row, self.chi)
            worst = torch.maximum(worst, loss)
        raise ValueError("empty PEPS")
