"""Spin-resolved state and transition densities of physical Ritz vectors."""

from dataclasses import dataclass

import torch

from nqs_torch._precision.failure import before_collective

from ._spin import _one_body_edges


@dataclass(frozen=True)
class OneBodyDensity:
    """Electron densities in the original spatial orbital order.

    ``transitions[i,j,s,p,q]`` is <i|c†_(q,s) c_(p,s)|j> for s=0 (alpha)
    or 1 (beta). Keep raw MC asymmetry for diagnostics. Natural orbitals
    diagonalize the Hermitian part of the spin sum separately for each root.
    Columns are ordered by decreasing occupation, without clipping noise.
    """

    transitions: torch.Tensor
    natural_occupations: torch.Tensor
    natural_orbitals: torch.Tensor

    @property
    def spin_resolved(self) -> torch.Tensor:
        """Return [root, spin, p, q] without averaging between roots."""
        return self.transitions.diagonal(dim1=0, dim2=1).movedim(-1, 0)

    @property
    def spatial(self) -> torch.Tensor:
        """Return the spin-summed [root, p, q] density."""
        return self.spin_resolved.sum(dim=1)


def _local_density(space, rows, left, right, evaluate, chunk, execution):
    sites = rows.shape[1]
    k = left.shape[1]
    out = left.new_zeros(2, sites, sites, k, k)
    orbital = torch.arange(sites, device=rows.device)
    # Limit both the list of row/pair candidates and the number of neighbor
    # amplitudes live at once. Never build a separate operator per matrix entry.
    tile = max(1, chunk // max(1, sites**2))
    off = torch.triu_indices(sites, sites, 1, device=rows.device)
    pairs = torch.cat((off, off.flip(0)), 1)
    for start in range(0, len(rows), tile):
        x = rows[start : start + tile]
        bra = left[start : start + tile]
        product = (bra[:, :, None] * right[start : start + tile, None, :]).flatten(1)
        for spin in (0, 1):
            occ = ((x >> spin) & 1).to(product.dtype)
            out[spin, orbital, orbital] += (occ.T @ product).view(sites, k, k)
        for p, q in pairs.split(chunk, dim=1):
            for spin, r, t, y, sign in _one_body_edges(space, x, p, q, (0, 1), execution):
                if not len(r):
                    continue
                ket = evaluate(y, start + r)
                product = (sign[:, None] * bra[r]).unsqueeze(2) * ket[:, None, :]
                out[spin].flatten(0, 1).index_add_(0, q[t] * sites + p[t], product)
    return out


def measure_density(
    space, rows, weights, psi, active, inverse, evaluate, chunk_size, execution, parallel
):
    def local():
        right = psi if active is None else psi[active]
        mass = weights if active is None else weights[active]
        if inverse is not None:
            # The existing frozen-row map only merges equal measures.
            representative = inverse.new_empty(len(rows))
            representative.scatter_(0, inverse, torch.arange(len(inverse), device=inverse.device))
            right = right[representative]
            mass = mass.new_zeros(len(rows)).scatter_add_(0, inverse, mass)
        left = mass[:, None] * right.conj()
        return _local_density(space, rows, left, right, evaluate, chunk_size, execution)

    block = parallel.sum_(before_collective(local)).permute(3, 4, 0, 1, 2)
    if not block.isfinite().all():
        raise ValueError("nonfinite one-body density")
    spatial = block.diagonal(dim1=0, dim2=1).movedim(-1, 0).sum(1)
    occ, orbitals = torch.linalg.eigh((spatial + spatial.mH) * 0.5)
    return OneBodyDensity(block, occ.flip(-1), orbitals.flip(-1))
