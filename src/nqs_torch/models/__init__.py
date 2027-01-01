"""Built-in wavefunctions implementing the ordinary PyTorch module contract."""

from ._phase import MLPPhase, phase_spread_diagnostics
from ._refinement import RefinedWavefunction
from .autoregressive import Autoregressive, AutoregressiveMixture
from .composite import ProductWavefunction
from .jastrow import Jastrow
from .kramers_adapted_nnbf import KramersAdaptedNNBF, KramersPairedStates
from .mps_rnn import MPSRNN
from .multistate import (
    FrozenState,
    LinearCombinationWavefunction,
    MultiStateCapabilities,
    SharedBackboneStates,
    StateCollection,
    as_multistate,
    multistate_capabilities,
)
from .neural_tensor_network import NeuralTensorNetwork
from .nnbf import NNBF
from .rbm import RBM
from .rnn import RNN
from .slater import MultiSlater, Slater
from .spin_adapted_nnbf import SpinAdaptedNNBF
from .spin_adapted_transformer import SpinAdaptedTransformer
from .symmetry_projected import SymmetryProjected
from .tensor_network import TensorNetworkWavefunction
from .transformer import Transformer

__all__ = [
    "Autoregressive",
    "AutoregressiveMixture",
    "FrozenState",
    "Jastrow",
    "KramersAdaptedNNBF",
    "KramersPairedStates",
    "LinearCombinationWavefunction",
    "MLPPhase",
    "MPSRNN",
    "MultiSlater",
    "MultiStateCapabilities",
    "NNBF",
    "NeuralTensorNetwork",
    "ProductWavefunction",
    "RBM",
    "RNN",
    "RefinedWavefunction",
    "SharedBackboneStates",
    "Slater",
    "SpinAdaptedNNBF",
    "SpinAdaptedTransformer",
    "StateCollection",
    "SymmetryProjected",
    "TensorNetworkWavefunction",
    "Transformer",
    "as_multistate",
    "multistate_capabilities",
    "phase_spread_diagnostics",
]
