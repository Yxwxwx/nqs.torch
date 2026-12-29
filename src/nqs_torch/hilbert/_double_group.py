"""AutoQC Cartesian double-group labels as ordered cyclic charges."""

from collections.abc import Iterable
from numbers import Integral
from typing import SupportsIndex

_ROTATION = ((0,), (2,), (3,), (1,))
# External label order is fixed by the Cartesian lifts U(Rπ) = −iσ.
_TABLES = {
    "C1*": (0, ("Z2",), ((0,), (1,))),
    "Ci*": (1, ("Z2", "Z2"), ((0, 0), (0, 1), (1, 0), (1, 1))),
    "C2*": (2, ("Z4",), _ROTATION),
    "Cs*": (3, ("Z4",), _ROTATION),
    "C2h*": (4, ("Z4", "Z2"), ((0, 0), (2, 1), (0, 1), (2, 0), (3, 0), (1, 0), (3, 1), (1, 1))),
}


class AbelianDoubleGroup:
    """Convert a versioned AutoQC irrep to charges for a driver's Q product."""

    groups: tuple[str, ...]
    group: str
    convention: int

    def __init__(self, group: str, *, convention: SupportsIndex | None = None) -> None:
        if group not in _TABLES:
            raise ValueError(f"unsupported Abelian double group {group!r}")
        offset, self.groups, self._labels = _TABLES[group]
        self.group = group
        self.convention = 0x4151434447000100 + offset
        if convention is not None and (
            not isinstance(convention, Integral) or convention != self.convention
        ):
            raise ValueError(f"unknown {group} convention {convention!r}")

    def encode(self, irrep: SupportsIndex, *, spinor: bool = False) -> tuple[int, ...]:
        """Return canonical charges. A single spinor must change sign under 2π."""
        if not isinstance(irrep, Integral) or isinstance(irrep, bool):
            raise TypeError("irrep must be an integer")
        irrep = int(irrep)
        if not 0 <= irrep < len(self._labels):
            raise ValueError(f"invalid {self.group} irrep {irrep}")
        charges = self._labels[irrep]
        if spinor and not charges[0] % 2:
            raise ValueError(f"{self.group} irrep {irrep} has positive central sign")
        return charges

    def decode(self, charges: Iterable[SupportsIndex]) -> int:
        """Return the external irrep for a canonical cyclic-charge tuple."""
        charges = tuple(charges)
        if any(not isinstance(x, Integral) or isinstance(x, bool) for x in charges):
            raise TypeError("double-group charges must be integers")
        if charges not in self._labels:
            raise ValueError(f"invalid canonical charges {charges} for {self.group}")
        return self._labels.index(charges)
