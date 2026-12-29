"""Symbolic ordered products and the Abelian block2 coefficient input conventions."""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Integral
from typing import Self

import numpy as np
from numpy.typing import ArrayLike

_TOKEN = re.compile(r"[A-Za-z](?:_(?:[A-Za-z0-9]|\{[A-Za-z0-9]+\}))?")


def tokens(expr: str) -> tuple[str, ...]:
    if not isinstance(expr, str):
        raise TypeError("operator expression must be a string")
    names = tuple(_TOKEN.findall(expr))
    if "".join(names) != expr:
        raise ValueError(
            f"unsupported Abelian operator syntax {expr!r}; SU(2) coupling is unavailable"
        )
    return names


def numeric(value):
    array = np.asarray(value)
    if array.dtype.kind not in "biufc" or not np.isfinite(array).all():
        raise ValueError(
            "coefficients and local matrices must contain finite real or complex numbers"
        )
    return array.astype(np.complex128 if np.iscomplexobj(array) else np.float64)


def _cutoff(cutoff):
    value = np.asarray(cutoff)
    if (
        not np.isscalar(cutoff)
        or value.dtype.kind not in "biuf"
        or not np.isfinite(value)
        or value < 0
    ):
        raise ValueError("cutoff must be finite and nonnegative")
    return cutoff


def _site_ids(idx, limit):
    array = np.asarray(idx)
    if array.size and (array.dtype.kind not in "iu" or (array < 0).any() or (array >= limit).any()):
        raise ValueError(f"site indices must be integers in [0, {limit})")
    return array.astype(np.int64)


type _Term = tuple[tuple[tuple[int, str], ...], complex | float]


@dataclass(frozen=True)
class Expression:
    """Immutable operator products before and after ordering and merging."""

    terms: tuple[_Term, ...]
    original: tuple[_Term, ...]
    constant: complex | float
    odd: frozenset[str]


class ExprBuilder:
    """Build sums of scalar coefficients times left-to-right operator products."""

    def __init__(self, n_sites: int) -> None:
        self._n_sites = n_sites
        self._terms: list[_Term] = []
        self._constant = 0.0

    def _extend(self, names, rows, coefficients) -> Self:
        self._terms.extend(
            (tuple(zip(map(int, row), names)), value.item())
            for row, value in zip(rows, coefficients)
        )
        return self

    def add_const(self, value: ArrayLike) -> Self:
        """Add a scalar offset to the diagonal."""
        c = numeric(value)
        if c.ndim:
            raise ValueError("energy offset must be scalar")
        self._constant = numeric(self._constant + c.item()).item()
        return self

    def add_term(self, expr: str, idx: ArrayLike, val: ArrayLike) -> Self:
        """Add one coefficient or one per product of the named site operators."""
        names = tokens(expr)
        ids, vals = _site_ids(idx, self._n_sites), numeric(val)
        if ids.ndim == 2 and names and ids.shape[1] == len(names):
            ids = ids.ravel()
        if ids.ndim != 1:
            raise ValueError("expected flat site indices or one row per operator product")
        if not names:
            if ids.size or vals.size != 1 or vals.ndim > 1:
                raise ValueError("empty expression requires no indices and one coefficient")
            return self.add_const(vals.item())
        if ids.size % len(names):
            raise ValueError("flat site count must be a multiple of the operator token count")
        rows = ids.reshape(-1, len(names))
        if not vals.ndim:
            vals = np.broadcast_to(vals, (len(rows),))
        if vals.shape != (len(rows),):
            raise ValueError("coefficients must align one-to-one with operator products")
        return self._extend(names, rows, vals)

    def add_terms(self, expr: str, arr: ArrayLike, idx: ArrayLike, cutoff: float = 1e-12) -> Self:
        """Add indexed products with coefficient magnitude above the cutoff."""
        names = tokens(expr)
        vals, ids = numeric(arr), _site_ids(idx, self._n_sites)
        if vals.ndim != 1 or ids.shape != (len(vals), len(names)):
            raise ValueError("expected a coefficient vector and [terms, tokens] site matrix")
        mask = np.abs(vals) > _cutoff(cutoff)
        if not names:
            return self.add_const(vals[mask].sum())
        return self._extend(names, ids[mask], vals[mask])

    def add_sum_term(
        self,
        expr: str,
        arr: ArrayLike,
        cutoff: float = 1e-12,
        fast: bool = True,
        factor: ArrayLike = 1.0,
        perm: Iterable[int] | None = None,
    ) -> Self:
        """Sum a coefficient tensor with one axis per operator token."""
        names = tokens(expr)
        vals, scale = numeric(arr), numeric(factor)
        if vals.ndim != len(names) or scale.ndim:
            raise ValueError("expected one tensor axis per token and a scalar factor")
        if perm is not None:
            order = tuple(perm)
            if any(not isinstance(i, Integral) for i in order) or sorted(order) != list(
                range(vals.ndim)
            ):
                raise ValueError("perm must be a permutation of the coefficient axes")
            vals = vals.transpose(order)
        if any(n > self._n_sites for n in vals.shape):
            raise ValueError("coefficient axis exceeds the number of sites")
        mask = np.abs(vals) > _cutoff(cutoff)
        if not names:
            return self.add_const(vals.item() * scale.item() if mask else 0.0)
        return self._extend(names, np.argwhere(mask), numeric(vals[mask] * scale))

    def finalize(
        self,
        adjust_order: bool = True,
        merge: bool = True,
        fermionic_ops: Iterable[str] | None = None,
        *,
        is_drt: bool = False,
    ) -> Expression:
        """Freeze products and optionally order sites with fermionic signs."""
        if is_drt:
            raise ValueError("DRT ordering is unsupported in the Abelian expression builder")
        if fermionic_ops is None:
            if adjust_order and any("_" in name for term, _ in self._terms for _, name in term):
                raise ValueError("explicit fermionic_ops required to reorder subscripted names")
            odd = frozenset("cdCD")
        elif isinstance(fermionic_ops, str):
            odd = frozenset(tokens(fermionic_ops))
        else:
            names = tuple(fermionic_ops)
            if any(tokens(name) != (name,) for name in names):
                raise ValueError("fermionic_ops entries must be single operator tokens")
            odd = frozenset(names)
        terms = []
        merged = {}
        for term, coefficient in self._terms:
            if adjust_order:
                odd_sites = [site for site, name in term if name in odd]
                swaps = sum(a > b for j, a in enumerate(odd_sites) for b in odd_sites[j + 1 :])
                term = tuple(sorted(term, key=lambda factor: factor[0]))
                if swaps % 2:
                    coefficient = -coefficient
            if merge:
                merged[term] = merged.get(term, 0) + coefficient
            else:
                terms.append((term, coefficient))
        if merge:
            terms = [(term, numeric(c).item()) for term, c in merged.items() if c != 0]
        return Expression(tuple(terms), tuple(self._terms), self._constant, odd)
