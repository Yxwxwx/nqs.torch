"""Built-in wavefunctions implementing the ordinary PyTorch module contract."""

from ._phase import MLPPhase, phase_spread_diagnostics
from .autoregressive import Autoregressive
from .composite import ProductWavefunction
from .jastrow import Jastrow
from .multistate import (
    FrozenState,
    LinearCombinationWavefunction,
    MultiStateCapabilities,
    SharedBackboneStates,
    StateCollection,
    as_multistate,
    multistate_capabilities,
)
from .nnbf import NNBF
from .rbm import RBM
from .slater import MultiSlater, Slater
from .spin_adapted_nnbf import SpinAdaptedNNBF
from .tensor_network import TensorNetworkWavefunction
from .transformer import Transformer

__all__ = [
    "Autoregressive",
    "FrozenState",
    "Jastrow",
    "LinearCombinationWavefunction",
    "MLPPhase",
    "MultiSlater",
    "MultiStateCapabilities",
    "NNBF",
    "ProductWavefunction",
    "RBM",
    "SharedBackboneStates",
    "Slater",
    "SpinAdaptedNNBF",
    "StateCollection",
    "TensorNetworkWavefunction",
    "Transformer",
    "as_multistate",
    "multistate_capabilities",
    "phase_spread_diagnostics",
]
