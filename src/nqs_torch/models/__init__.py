"""Built-in wavefunctions implementing the ordinary PyTorch module contract."""

from .autoregressive import Autoregressive
from .composite import ProductWavefunction
from .jastrow import Jastrow
from .nnbf import NNBF
from .rbm import RBM
from .slater import MultiSlater, Slater
from .spin_adapted_nnbf import SpinAdaptedNNBF
from .tensor_network import TensorNetworkWavefunction
from .transformer import Transformer

__all__ = [
    "Autoregressive",
    "Transformer",
    "TensorNetworkWavefunction",
    "ProductWavefunction",
    "NNBF",
    "RBM",
    "Jastrow",
    "Slater",
    "MultiSlater",
    "SpinAdaptedNNBF",
]
