"""Natural-gradient directions independent of the parameter-update optimizer."""

from ._adamsr import MARCH, AdamSR
from ._bounded_sgd import BoundedSGD
from ._diis import DIIS
from ._excited_solver import solve_natural_gradient
from ._matrix_free import MatrixFreeSR
from ._minsr import MinSR
from ._qgt import QGT
from ._rayleigh import RayleighMatrices
from ._sr import SR

__all__ = [
    "MARCH",
    "AdamSR",
    "BoundedSGD",
    "DIIS",
    "RayleighMatrices",
    "MatrixFreeSR",
    "MinSR",
    "QGT",
    "SR",
    "solve_natural_gradient",
]
