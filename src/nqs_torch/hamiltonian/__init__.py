"""Hamiltonian construction, bra-row evaluation and external operator adapters."""

from nqs_torch.hilbert import Q

from ._builder import HamiltonianDriver
from ._operator import Hamiltonian
from ._packed import PackedConnections, PaddedConnections
from ._proposal import ConnectionEvents
from ._providers import PackedRows, PreparedRows, prepare_connections, prepare_rows
from ._rows import Connections

__all__ = [
    "Q",
    "ConnectionEvents",
    "Connections",
    "Hamiltonian",
    "HamiltonianDriver",
    "PackedConnections",
    "PaddedConnections",
    "PackedRows",
    "PreparedRows",
    "prepare_rows",
    "prepare_connections",
]
