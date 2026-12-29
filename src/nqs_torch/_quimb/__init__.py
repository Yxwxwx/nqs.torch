"""Adapters for the optional quimb and symmray tensor-network representations."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from quimb.tensor import MatrixProductState as MatrixProductState
    from quimb.tensor import TensorNetwork as TensorNetwork
