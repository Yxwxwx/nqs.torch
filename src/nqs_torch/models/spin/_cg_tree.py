"""Clebsch–Gordan trees on ordered spin-1/2 slots, in the Condon–Shortley convention."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import comb, factorial, prod, sqrt
from operator import index


@dataclass(frozen=True)
class Spin:
    """A symmetric block of `two_s` consecutive spin-1/2 slots."""

    two_s: int

    def __post_init__(self) -> None:
        spin = index(self.two_s)
        if spin < 0:
            raise ValueError("two_s must be nonnegative")
        object.__setattr__(self, "two_s", spin)

    @property
    def slots(self) -> int:
        return self.two_s


@dataclass(frozen=True)
class Couple:
    """Couple the left and right subtrees to the specified integer 2S."""

    left: Spin | Couple
    right: Spin | Couple
    two_s: int

    def __post_init__(self) -> None:
        if not isinstance(self.left, (Spin, Couple)) or not isinstance(self.right, (Spin, Couple)):
            raise TypeError("a coupling requires Spin or Couple children")
        spin = index(self.two_s)
        left, right = self.left.two_s, self.right.two_s
        if not abs(left - right) <= spin <= left + right or (left + right - spin) % 2:
            raise ValueError("coupling violates the spin triangle or parity condition")
        object.__setattr__(self, "two_s", spin)

    @property
    def slots(self) -> int:
        return self.left.slots + self.right.slots


def validate_tree(slots: int, two_s: int, two_sz: int, tree: Spin | Couple | None) -> Spin | Couple:
    if not abs(two_sz) <= two_s <= slots or (slots - two_s) % 2 or (slots - two_sz) % 2:
        raise ValueError("total spin or its projection is incompatible with the active slots")
    if tree is None:
        left, right = Spin((slots + two_s) // 2), Spin((slots - two_s) // 2)
        return Couple(left, right, two_s) if right.slots else left
    if not isinstance(tree, (Spin, Couple)) or tree.slots != slots or tree.two_s != two_s:
        raise ValueError("spin_tree must match the active slot count and target two_s")
    return tree


def compact(tree):
    """Collapse locally maximal subtrees to their normalized symmetric blocks."""
    if isinstance(tree, Spin) or tree.two_s == tree.slots:
        return Spin(tree.two_s)
    return Couple(compact(tree.left), compact(tree.right), tree.two_s)


def blocks(tree: Spin | Couple) -> tuple[int, ...]:
    if isinstance(tree, Spin):
        return (tree.slots,)
    return (*blocks(tree.left), *blocks(tree.right))


type _TreeData = int | tuple[_TreeData, _TreeData, int]


def tree_data(tree: Spin | Couple) -> _TreeData:
    if isinstance(tree, Spin):
        return tree.two_s
    return (tree_data(tree.left), tree_data(tree.right), tree.two_s)


def tree_from_data(data):
    if isinstance(data, (tuple, list)):
        left, right, two_s = data
        return Couple(tree_from_data(left), tree_from_data(right), two_s)
    return Spin(data)


@lru_cache(maxsize=16384)
def clebsch(left, ml, right, mr, total):
    """Return <left ml, right mr | total ml+mr> with all arguments doubled."""
    m = ml + mr
    if abs(m) > total:
        return 0.0
    a, b, c = (left + right - total) // 2, (left - ml) // 2, (right + mr) // 2
    d, e = (total - right + ml) // 2, (total - left - mr) // 2
    # Sum exact rationals before converting: alternating factorial terms can
    # almost cancel even when the final coefficient is well resolved in FP64.
    coef = sum(
        Fraction((-1) ** k, prod(map(factorial, (k, a - k, b - k, c - k, d + k, e + k))))
        for k in range(max(0, -d, -e), min(a, b, c) + 1)
    )
    if not coef:
        return 0.0
    prefactor_sq = Fraction(
        (total + 1)
        * prod(
            map(
                factorial,
                (
                    a,
                    (total + left - right) // 2,
                    (total + right - left) // 2,
                    (total + m) // 2,
                    (total - m) // 2,
                    b,
                    (left + ml) // 2,
                    c,
                    (right - mr) // 2,
                ),
            )
        ),
        factorial((left + right + total) // 2 + 1),
    )
    return (-1 if coef < 0 else 1) * sqrt(float(prefactor_sq * coef * coef))


def string_coefficient(tree, counts):
    """Return the projection and amplitude of one string with given block beta counts."""
    if isinstance(tree, Spin):
        count = next(counts)
        return tree.two_s - 2 * count, 1.0 / sqrt(comb(tree.slots, count))
    ml, a = string_coefficient(tree.left, counts)
    mr, b = string_coefficient(tree.right, counts)
    if not a or not b:
        return ml + mr, 0.0
    return ml + mr, a * b * clebsch(tree.left.two_s, ml, tree.right.two_s, mr, tree.two_s)
