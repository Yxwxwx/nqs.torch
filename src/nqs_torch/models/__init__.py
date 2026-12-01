"""Built-in wavefunctions implementing the ordinary PyTorch module contract."""

from .jastrow import Jastrow
from .nnbf import NNBF
from .rbm import RBM
from .slater import MultiSlater, Slater
from .spin_adapted_nnbf import SpinAdaptedNNBF

__all__ = ["NNBF", "RBM", "Jastrow", "Slater", "MultiSlater", "SpinAdaptedNNBF"]
