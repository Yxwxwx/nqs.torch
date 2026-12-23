"""Opt-in paths for an open Peierls chain in three coupling coordinates."""

from copy import copy
from dataclasses import dataclass
from math import isfinite

from .vibronic import PeierlsChain


@dataclass(frozen=True)
class Coupling:
    electronic: float
    vibration: float
    peierls: float

    def __post_init__(self):
        if not all(
            isfinite(x) and 0 <= x <= 1 for x in (self.electronic, self.vibration, self.peierls)
        ):
            raise ValueError("couplings must lie in [0, 1]")

    def apply(self, chain: PeierlsChain):
        """Scale the interactions once. Keep bare frequencies and hopping invariant."""
        scaled = copy(chain)
        scaled.u = chain.u * self.electronic
        scaled.repulsion = chain.repulsion * self.electronic
        scaled.spring = chain.spring * self.vibration
        scaled.force = chain.force * self.vibration
        scaled.g = chain.g * self.peierls
        return scaled
