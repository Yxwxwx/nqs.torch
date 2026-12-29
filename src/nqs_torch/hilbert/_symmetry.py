"""Abelian charges in block2 group order."""

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from numbers import Integral
from typing import SupportsIndex

_XOR = -1
_SUM = 0
_GROUPS = {
    "U1": (_SUM, False),
    "U1Fermi": (_SUM, True),
    "LZ": (_SUM, False),  # m_l in units of ℏ
    "JZ": (_SUM, False),  # doubled m_j
    "AbelianPG": (_XOR, False),
}


@dataclass(frozen=True, slots=True)
class _Axis:
    group: str
    operation: int
    fermionic: bool

    def normalize(self, value):
        if not isinstance(value, Integral) or isinstance(value, bool):
            raise TypeError(f"charge for {self.group} must be an integer")
        value = int(value)
        if self.operation == _XOR and value < 0:
            raise ValueError("the XOR irrep must be nonnegative")
        return value % self.operation if self.operation > 0 else value


def _charge_axes(groups):
    axes = []
    for group in groups:
        if not isinstance(group, str):
            raise TypeError("symmetry groups must be strings")
        if group in _GROUPS:
            operation, fermi = _GROUPS[group]
        elif cyclic := re.fullmatch(r"Z([1-9][0-9]*)(Fermi)?", group):
            operation, fermi = int(cyclic[1]), bool(cyclic[2])
        else:
            raise ValueError(f"unsupported Abelian symmetry group {group!r}")
        axes.append(_Axis(group, operation, fermi))
    return tuple(axes)


_LEGACY_AXES = _charge_axes(("U1Fermi", "U1", "AbelianPG"))
_LEGACY_CHARGES = ("n", "two_sz", "pg")


def _combine(x, y, operations, sign):
    return tuple(
        a ^ b if op == _XOR else (a + sign * b) % op if op else a + sign * b
        for a, b, op in zip(x, y, operations)
    )


@dataclass(frozen=True, slots=True, init=False)
class Q:
    """Immutable labels for an ordered product of Abelian symmetry groups."""

    _axes: tuple[_Axis, ...] = field(hash=False)
    values: tuple[int, ...]

    def __init__(
        self, *values: SupportsIndex, groups: Iterable[str] | None = None, **charges: SupportsIndex
    ) -> None:
        if charges:
            remaining = _LEGACY_CHARGES[len(values) :]
            if groups is not None or charges.keys() != set(remaining):
                raise TypeError("specify custom charges in group order")
            values += tuple(charges[name] for name in remaining)
        self._init(_LEGACY_AXES if groups is None else _charge_axes(groups), values)

    def _init(self, axes, values):
        if not values:
            values = (0,) * len(axes)
        if len(values) != len(axes):
            raise ValueError(f"expected {len(axes)} charges, got {len(values)}")
        object.__setattr__(self, "_axes", axes)
        object.__setattr__(
            self, "values", tuple(axis.normalize(v) for axis, v in zip(axes, values))
        )

    @classmethod
    def _from_axes(cls, axes, values):
        q = object.__new__(cls)
        q._init(axes, values)
        return q

    @property
    def types(self) -> tuple[str, ...]:
        return tuple(axis.group for axis in self._axes)

    @property
    def is_fermion(self) -> bool:
        """Fock parity is the XOR of the low bits of the Fermi-labelled charges."""
        return bool(sum(v for axis, v in zip(self._axes, self.values) if axis.fermionic) & 1)

    @property
    def n(self) -> int:
        return next(
            (v for axis, v in zip(self._axes, self.values) if axis.group in ("U1Fermi", "U1")), 0
        )

    @property
    def two_sz(self) -> int:
        if self._axes != _LEGACY_AXES:
            raise AttributeError("read custom charges by position")
        return self.values[1]

    @property
    def pg(self) -> int:
        return next((v for axis, v in zip(self._axes, self.values) if axis.operation == _XOR), 0)

    def as_tuple(self) -> tuple[int, ...]:
        return self.values

    def __repr__(self) -> str:
        charges = ", ".join(f"{axis.group}={value}" for axis, value in zip(self._axes, self.values))
        return f"Q({charges})"

    def _apply(self, other, sign):
        if not isinstance(other, Q):
            return NotImplemented
        if self._axes != other._axes:
            raise ValueError("cannot combine charges with different symmetry groups")
        values = _combine(self.values, other.values, (axis.operation for axis in self._axes), sign)
        return Q._from_axes(self._axes, values)

    def __add__(self, other: "Q") -> "Q":
        return self._apply(other, 1)

    def __sub__(self, other: "Q") -> "Q":
        return self._apply(other, -1)

    def __neg__(self) -> "Q":
        return Q._from_axes(self._axes, ()) - self
