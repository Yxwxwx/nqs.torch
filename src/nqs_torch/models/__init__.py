"""Built-in wavefunctions implementing the ordinary PyTorch module contract."""

from .autoregressive import Autoregressive
from .jastrow import Jastrow
from .nnbf import NNBF
from .rbm import RBM
from .slater import MultiSlater, Slater
from .spin_adapted_nnbf import SpinAdaptedNNBF

__all__ = ["Autoregressive", "NNBF", "RBM", "Jastrow", "Slater", "MultiSlater", "SpinAdaptedNNBF"]
