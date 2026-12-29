"""Compile tensor products and evaluate batched bra rows on CPU or CUDA."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from math import prod
from typing import NamedTuple

import numpy as np
import torch
from numpy.typing import NDArray

from nqs_torch._backend import resolve_device
from nqs_torch.hilbert import Q


class Connections(NamedTuple):
    """Compressed rows. Only coalesced nonzero off-diagonals use states/values."""

    diagonal: torch.Tensor
    row_offsets: torch.Tensor
    states: torch.Tensor
    values: torch.Tensor


@dataclass
class LocalDefinition:
    charges: tuple[tuple[Q, ...], ...]
    operators: tuple[dict[str, NDArray[np.float64 | np.complex128]], ...]
    parity: tuple[tuple[int, ...] | None, ...]


def _product(term, odd, definition, parities, cache):
    """Factor Jordan–Wigner strings into active local matrices and inactive signs."""
    odd_sites = [site for site, name in term if name in odd]
    if not odd_sites:
        by_site = {}
        for site, name in term:
            matrix = definition.operators[site][name]
            by_site[site] = by_site[site] @ matrix if site in by_site else matrix
        return tuple(sorted(by_site.items())), ()
    active = sorted({site for site, _ in term})
    factors = []
    for site in active:
        sequence = []
        for pos, name in term:
            if pos == site:
                sequence.append(definition.operators[pos][name])
            elif pos > site and name in odd:
                sequence.append(None)
        parity = parities[site]
        key = tuple(map(id, sequence)), tuple(parity) if any(x is None for x in sequence) else ()
        if key not in cache:
            matrix = None
            for part in sequence:
                if part is None:
                    matrix = np.diag(parity) if matrix is None else matrix * parity
                else:
                    matrix = part if matrix is None else matrix @ part
            cache[key] = matrix
        factors.append((site, cache[key]))
    inactive = tuple(
        site
        for site, parity in enumerate(parities)
        if site not in active and (parity < 0).any() and sum(j > site for j in odd_sites) % 2
    )
    return tuple(factors), inactive


class _LocalFactor:
    """Cached sparse row slots and normalized primal/adjoint signatures of one local matrix."""

    def __init__(self, matrix, width):
        self.matrix = matrix
        if not np.isfinite(matrix).all():
            raise ValueError("a compiled local product is nonfinite")
        self.scalar = None
        scale = matrix[0, 0]
        if np.array_equal(matrix, scale * np.eye(len(matrix))):
            self.scalar = scale.item()
            return
        self.indices = tuple(zip(*np.nonzero(matrix)))
        self.signatures = []
        for m in (matrix, matrix.conj().T):
            pivot = m.flat[np.abs(m).argmax()]
            self.signatures.append((tuple((m / pivot).flat), pivot.item()))
        targets = [np.flatnonzero(row) for row in matrix]
        count = max(map(len, targets))
        states = np.tile(np.arange(width), (count, 1))
        weights = np.zeros((count, width), dtype=matrix.dtype)
        for bra, kets in enumerate(targets):
            states[: len(kets), bra] = kets
            weights[: len(kets), bra] = matrix[bra, kets]
        self.slots = tuple(zip(states, weights))
        self.deltas = {}


class RowPlan:
    """Fixed-count transition slots grouped by product arity for batched gathers."""

    def __init__(self, definition, expression, space):
        parities = []
        validated = set()
        for site, (charges, ops, explicit) in enumerate(
            zip(definition.charges, definition.operators, definition.parity)
        ):
            odd_here = expression.odd.intersection(ops)
            parity = explicit
            if parity is None:
                if space.legacy_parity:
                    parity = tuple(q.n % 2 if odd_here else 0 for q in charges)
                else:
                    parity = tuple(int(q.is_fermion) for q in charges)
            for name, matrix in ops.items():
                odd = name in expression.odd
                key = id(matrix), parity, odd
                if key in validated:
                    continue
                r, c = np.nonzero(matrix)
                if any((parity[i] ^ parity[j]) != odd for i, j in zip(r, c)):
                    raise ValueError(f"site {site}, operator {name!r}: inconsistent fermion parity")
                validated.add(key)
            parities.append(1 - 2 * np.asarray(parity, dtype=np.int64))
        self._parities = tuple(parities)

        groups = defaultdict(list)
        signature, adjoint_signature = defaultdict(complex), defaultdict(complex)
        self.possible_leak = None
        constant = expression.constant
        values = [constant]
        self.max_width = max(space.dims)
        locals_by_id, products = {}, {}
        for term, c in expression.terms:
            for site, name in term:
                if site >= len(space.dims) or name not in definition.operators[site]:
                    raise ValueError(f"unknown operator {name!r} at site {site}")
            if c == 0:
                continue
            factors, inactive = _product(term, expression.odd, definition, parities, products)
            active = []
            for site, matrix in factors:
                if id(matrix) not in locals_by_id:
                    locals_by_id[id(matrix)] = _LocalFactor(matrix, self.max_width)
                factor = locals_by_id[id(matrix)]
                if factor.scalar is None:
                    active.append((site, factor))
                else:
                    c *= factor.scalar
            if c == 0:
                continue
            if not active and not inactive:
                constant += c
                continue
            for adj, signatures in enumerate((signature, adjoint_signature)):
                elements = []
                scale = c.conjugate() if adj else c
                for site, factor in active:
                    normalized, pivot = factor.signatures[adj]
                    elements.append((site, normalized))
                    scale *= pivot
                signatures[inactive, tuple(elements)] += scale
            if space.axes and self.possible_leak is None:
                total = (0,) * len(space.axes)
                for site, factor in active:
                    local = space.local[site]
                    if local not in factor.deltas:
                        factor.deltas[local] = {
                            space.add(local[i], local[j], sign=-1) for i, j in factor.indices
                        }
                    deltas = factor.deltas[local]
                    if len(deltas) != 1:
                        break
                    total = space.add(total, next(iter(deltas)))
                else:
                    if not any(total):
                        total = None
                if total is not None:
                    self.possible_leak = term
            values.append(c)
            slots = [[(site, s, w) for s, w in factor.slots] for site, factor in active]
            groups[len(active), len(inactive)].extend(
                (branch, inactive, c) for branch in product(*slots)
            )

        if not np.isfinite(constant):
            raise ValueError("compiled scalar energy offset is nonfinite")
        values.append(constant)
        values.extend(f.matrix for f in locals_by_id.values() if f.scalar is None)
        self.dtype = (
            torch.complex128 if any(np.any(np.imag(a) != 0) for a in values) else torch.float64
        )
        self.hermitian = np.imag(constant) == 0 and all(
            signature[key] == adjoint_signature[key]
            for key in set(signature).union(adjoint_signature)
        )
        self.row_capacity = sum(map(len, groups.values()))
        numpy_dtype = np.complex128 if self.dtype == torch.complex128 else np.float64
        self._groups = []
        for (arity, n_parity), entries in groups.items():
            n = len(entries)
            sites, targets, weights = [], [], []
            coeffs, parity_sites = [], []
            for branch, inactive, coeff in entries:
                for site, state, weight in branch:
                    sites.append(site)
                    targets.append(state)
                    weights.append(weight if self.dtype == torch.complex128 else weight.real)
                coeffs.append(coeff if self.dtype == torch.complex128 else np.real(coeff))
                parity_sites.append(inactive)
            self._groups.append(
                (
                    np.asarray(sites, dtype=np.int64).reshape(n, arity),
                    np.asarray(targets, dtype=np.int64).reshape(n, arity, self.max_width),
                    np.asarray(weights, dtype=numpy_dtype).reshape(n, arity, self.max_width),
                    np.asarray(coeffs, dtype=numpy_dtype),
                    np.asarray(parity_sites, dtype=np.int64).reshape(n, n_parity),
                )
            )
        self._dims = space.dims
        self._total = prod(space.dims)
        stride = self._total
        strides = []
        for dim in space.dims:
            stride //= dim
            strides.append(stride)
        self._strides = tuple(strides)
        self.constant = constant
        if self.dtype == torch.float64:
            self.constant = float(np.real(self.constant))
        self._cache = {}

    def _on(self, device):
        if device not in self._cache:
            if device.type not in ("cpu", "cuda"):
                resolve_device(device, self.dtype)
            groups = [tuple(torch.as_tensor(a, device=device) for a in g) for g in self._groups]
            width = self.max_width
            parity = torch.ones((len(self._parities), width), dtype=torch.int64, device=device)
            for i, p in enumerate(self._parities):
                parity[i, : len(p)] = torch.as_tensor(p, device=device)
            strides = (
                torch.tensor(self._strides, device=device) if self._total <= 2**63 - 1 else None
            )
            self._cache[device] = groups, parity, strides
        return self._cache[device]

    def rows(self, x):
        """Evaluate valid [B,L] int64 states with no hints from the sector index."""
        device = x.device
        groups, parity, strides = self._on(device)
        b, n_sites = x.shape
        packed = strides is not None and b * self._total <= 2**63 - 1
        diagonal = torch.full((b,), self.constant, dtype=self.dtype, device=device)
        targets, weights = [], []
        for sites, states, vals, coeffs, parity_sites in groups:
            terms, arity = sites.shape
            bra = x[:, sites]
            ids = torch.arange(terms, device=device)[:, None]
            axes = torch.arange(arity, device=device)[None, :]
            ket = states[ids, axes, bra]
            weight = vals[ids, axes, bra].prod(dim=-1) * coeffs
            if parity_sites.shape[1]:
                weight = weight * parity[parity_sites, x[:, parity_sites]].prod(dim=-1)
            changed = (ket != bra).any(dim=-1)
            diagonal += torch.where(changed, 0, weight).sum(dim=1)
            row, term = torch.where(changed & (weight != 0))
            weights.append(weight[row, term])
            if packed and strides is not None:
                diffs = ((ket[row, term] - bra[row, term]) * strides[sites[term]]).sum(-1)
                targets.append(row * self._total + (x[row] * strides).sum(-1) + diffs)
            else:
                y = x[row]
                y.scatter_(1, sites[term], ket[row, term])
                targets.append(torch.cat((row[:, None], y), dim=1))
        if not targets:
            return Connections(
                diagonal,
                x.new_zeros(b + 1),
                x.new_empty((0, n_sites)),
                diagonal.new_empty(0),
            )

        keys, inverse = torch.unique(
            torch.cat(targets), dim=None if packed else 0, return_inverse=True
        )
        coalesced = diagonal.new_zeros(len(keys))
        coalesced.index_add_(0, inverse, torch.cat(weights))
        keep = coalesced != 0
        keys, coalesced = keys[keep], coalesced[keep]
        if packed:
            rows = keys // self._total
            key = keys % self._total
            states = key[:, None] // strides % torch.tensor(self._dims, device=device)
        else:
            rows, states = keys[:, 0].contiguous(), keys[:, 1:].contiguous()
        counts = x.new_zeros(b + 1)
        counts.index_add_(0, rows + 1, torch.ones_like(rows))
        return Connections(diagonal, counts.cumsum(0), states, coalesced)

    def packed_cpu_rows(self, x):
        """Pack a bounded CPU batch into row-local keys before CSR column numbering."""
        b = len(x)
        dtype = np.complex128 if self.dtype == torch.complex128 else np.float64
        strides = np.asarray(self._strides, dtype=np.int64)
        bra_code = x @ strides
        diagonal = np.full(b, self.constant, dtype=dtype)
        targets, weights = [], []
        parity = np.ones((len(self._parities), self.max_width), dtype=np.int64)
        for i, p in enumerate(self._parities):
            parity[i, : len(p)] = p
        for sites, states, vals, coeffs, parity_sites in self._groups:
            terms, arity = sites.shape
            bra = x[:, sites]
            ids = np.arange(terms)[:, None]
            axes = np.arange(arity)[None, :]
            ket = states[ids, axes, bra]
            weight = vals[ids, axes, bra].prod(axis=-1) * coeffs
            if parity_sites.shape[1]:
                weight *= parity[parity_sites, x[:, parity_sites]].prod(axis=-1)
            changed = (ket != bra).any(axis=-1)
            diagonal += np.where(changed, 0, weight).sum(axis=1)
            rows, terms = np.nonzero(changed & (weight != 0))
            delta = ((ket[rows, terms] - bra[rows, terms]) * strides[sites[terms]]).sum(-1)
            targets.append(rows * self._total + bra_code[rows] + delta)
            weights.append(weight[rows, terms])
        if not targets:
            return (
                diagonal,
                np.zeros(b + 1, dtype=np.int64),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=dtype),
            )
        keys, inv = np.unique(np.concatenate(targets), return_inverse=True)
        coalesced = np.zeros(len(keys), dtype=dtype)
        np.add.at(coalesced, inv, np.concatenate(weights))
        keep = coalesced != 0
        keys, coalesced = keys[keep], coalesced[keep]
        counts = np.bincount(keys // self._total + 1, minlength=b + 1)
        outgoing = keys % self._total
        columns = np.searchsorted(bra_code, outgoing)
        if np.any(bra_code[columns.clip(max=b - 1)] != outgoing):
            raise ValueError("compiled CPU rows leave the selected sector")
        return diagonal, np.cumsum(counts), columns, coalesced

    def reference_row(self, x, definition, expression):
        """Execute factors in original order, evaluating JW signs on each intermediate bra."""
        row = defaultdict(complex)
        row[x] = complex(expression.constant)
        for term, coeff in expression.original:
            current = {x: complex(coeff)}
            for site, name in term:
                next_states = defaultdict(complex)
                matrix = definition.operators[site][name]
                for bra, value in current.items():
                    sign = 1
                    if name in expression.odd:
                        for j in range(site):
                            sign *= int(self._parities[j][bra[j]])
                    for ket in np.flatnonzero(matrix[bra[site]]):
                        y = (*bra[:site], int(ket), *bra[site + 1 :])
                        next_states[y] += value * sign * matrix[bra[site], ket]
                current = next_states
            for y, value in current.items():
                row[y] += value
        return {y: value for y, value in row.items() if value != 0}
