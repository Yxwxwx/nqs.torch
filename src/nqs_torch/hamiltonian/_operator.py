"""Compiled Abelian bra rows, packed representations and direct proposal dispatch."""

from __future__ import annotations

from functools import cached_property
from math import isfinite
from typing import TYPE_CHECKING, Literal, TypedDict, Unpack, cast

import torch

from nqs_torch._dispatch import use_nvidia_triton, use_triton_molecular_direct, validate_execution

from ._packed import PackedConnections, PaddedConnections
from ._rows import Connections, LocalDefinition, RowPlan

if TYPE_CHECKING:
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import LinearOperator

    from nqs_torch.exact import Eigenpairs
    from nqs_torch.hilbert import SectorIndex, Space

    from ._expression import Expression
    from ._proposal import _DirectProposal
    from ._qc import MolecularRows


class _LinearOptions(TypedDict, total=False):
    chunk_size: int
    memory_budget_bytes: int


class _CSROptions(_LinearOptions, total=False):
    execution: str


class _EigenOptions(TypedDict, total=False):
    k: int
    tol: float
    maxiter: int | None
    which: str
    device: torch.device | str
    representation: str
    memory_budget_bytes: int | Literal["auto"]
    seed: int
    chunk_size: int
    dense_max_dimension: int
    assume_hermitian: bool
    execution: str
    process_group: torch.distributed.ProcessGroup | None


class Hamiltonian:
    """Compiled Abelian operator providing local queries and optional full-sector ED."""

    def __init__(
        self,
        definition: LocalDefinition | None,
        expression: Expression | None,
        space: Space,
        *,
        plan: MolecularRows | None = None,
    ) -> None:
        self.space = space
        self._definition = definition
        self._expression = expression
        self._plan = RowPlan(definition, expression, space) if plan is None else plan
        if self._plan.possible_leak is not None:
            dimension = self.index.dimension
            # shortcut: exact fallback is small-sector only; decompose larger models by charge delta.
            work = dimension * max(1, self._plan.row_capacity) * len(space.dims)
            if work > 2_000_000:
                raise ValueError(
                    f"cannot prove conservation in D={dimension}; example {self._plan.possible_leak!r}. "
                    "Decompose local operators into definite charge transfers."
                )
            for x in self.index.iter_chunks(chunk_size=64):
                try:
                    space.check(self._plan.rows(x).states)
                except ValueError as error:
                    raise ValueError(
                        f"Hamiltonian leaks from the selected sector; "
                        f"example candidate term {self._plan.possible_leak!r}"
                    ) from error

    @property
    def index(self) -> SectorIndex:
        """Lazy lexicographic sector index, used for ED and eigenvector interpretation."""
        return self.space.index

    @property
    def dtype(self) -> torch.dtype:
        """Float64 or complex128 coefficients and row values."""
        return self._plan.dtype

    def connections(self, x: torch.Tensor, *, execution: str = "auto") -> Connections:
        """Query H[x,y] for integer local state IDs [B,L] on a PyTorch device.

        All outputs stay on the input device. States and offsets are int64.
        Diagonal holds one value per row. Nonzero off-diagonals use offsets
        [B+1], states [M,L], and values [M]. No global indexing is used.
        Pass execution="torch" to use the generic tensor path on any device.
        """
        return self._rows_checked(self.space.check(x, execution=execution), execution)

    def _rows_checked(self, x, execution="auto"):
        with torch.cuda.device_of(x):
            packed = self._packed_rows(x, execution)
            if packed is None:
                return self._plan.rows(x)
            _, rows, bits = packed
            assert isinstance(rows, PackedConnections)
            unpacked = rows.unpack(x.shape[1], bits)
            return unpacked._replace(diagonal=unpacked.diagonal.to(self.dtype))

    def prepare_connections(
        self, *, threshold: float, device: torch.device | str, execution: str = "auto"
    ) -> _DirectProposal:
        """Prepare a read-only direct proposal for validated states on the given device."""
        threshold = float(threshold)
        if not isfinite(threshold) or threshold < 0:
            raise ValueError("threshold must be finite and nonnegative")
        validate_execution(execution)
        if isinstance(self._plan, RowPlan):
            if self._plan.possible_leak is not None:
                raise ValueError(
                    "direct connections require individually sector-conserving paths; "
                    "use method='semistochastic' to coalesce sector cancellations"
                )
            from ._row_proposal import RowProposal

            build = RowProposal
            specialized = (use_nvidia_triton(torch.device(device), execution),)
        elif self._plan.ne is not None:
            from ._qc_proposal import MolecularProposal

            build = MolecularProposal
            specialized = (use_triton_molecular_direct(torch.device(device), execution),)
        else:
            raise ValueError(
                "molecular direct connections require a fixed electron count; "
                "use method='semistochastic' for exact-row sampling"
            )
        key = (threshold, torch.device(device), *specialized)
        cached = getattr(self, "_direct_proposal", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        proposal = build(self._plan, *key)
        self._direct_proposal = key, proposal
        return proposal

    def _packed_rows(
        self, x, execution, *, padded=False
    ) -> tuple[torch.Tensor, PackedConnections | PaddedConnections, int] | None:
        nvidia = use_nvidia_triton(x.device, execution)
        if execution != "auto" or (not nvidia and x.device.type != "cpu"):
            return None
        if self._definition is None:
            plan = cast("MolecularRows", self._plan)
            result = plan.packed(x, nvidia, padded=padded)
            bits = plan.bits
        elif self._hubbard is not None:
            result, bits = self._hubbard.packed(x, nvidia, padded=padded), 2
        elif self._exchange is not None:
            result, bits = self._exchange.packed(x, nvidia, padded=padded), 1
        else:
            return None
        return (result[0], result[1], bits) if result is not None else None

    @cached_property
    def _hubbard(self):
        from ._hubbard import lower_hubbard

        return lower_hubbard(self) if self._definition is not None else None

    @cached_property
    def _exchange(self):
        from ._exchange import lower_exchange

        return lower_exchange(self)

    def padded_fermion_connections(
        self, occupations: torch.Tensor, *, validate: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """CUDA rows for supported Hubbard models, in the padded interleaved 0/1 uint8 format.

        Returns (ket occupancies [B*S,2L], FP64 values [B*S], int64 offsets
        [B+1]). Slot zero is diagonal and each edge owns one slot per spin.
        Inactive slots return the input configuration and weight zero.
        With validate=False the caller guarantees binary entries and sector membership.
        """
        modes = 2 * len(self.space.dims)
        if (
            not isinstance(occupations, torch.Tensor)
            or occupations.ndim != 2
            or occupations.shape[1] != modes
            or occupations.dtype != torch.uint8
        ):
            raise TypeError(f"expected uint8 occupations [B, {modes}]")
        if not use_nvidia_triton(occupations.device):
            raise RuntimeError("padded Hubbard rows require the NVIDIA Triton implementation")
        if self._hubbard is None:
            raise ValueError("padded fermion connections require a supported real Hubbard model")
        if validate:
            if bool((occupations > 1).any()):
                raise ValueError("occupations must be binary")
            self.space.check(occupations[:, ::2] + 2 * occupations[:, 1::2])
        with torch.cuda.device_of(occupations):
            return self._hubbard.padded(occupations, dense=True)

    def reference_connections(self, x: torch.Tensor) -> Connections:
        """Use the factor-by-factor CPU oracle for custom H, or portable tensor QC rows."""
        x = self.space.check(x)
        if x.device.type != "cpu":
            raise ValueError("reference_connections requires CPU input")
        if self._definition is None:
            return self._plan.rows(x)
        diagonal, offsets, states, values = [], [0], [], []

        def coefficient(value):
            return value if self.dtype == torch.complex128 else value.real

        plan = cast(RowPlan, self._plan)
        for bra in map(tuple, x.tolist()):
            row = plan.reference_row(bra, self._definition, self._expression)
            diagonal.append(coefficient(row.pop(bra, 0)))
            for ket in sorted(row):
                states.append(ket)
                values.append(coefficient(row[ket]))
            offsets.append(len(states))
        return Connections(
            torch.tensor(diagonal, dtype=self.dtype),
            torch.tensor(offsets, dtype=torch.int64),
            torch.tensor(states, dtype=torch.int64).reshape(-1, x.shape[1]),
            torch.tensor(values, dtype=self.dtype),
        )

    def to_scipy_csr(self, **options: Unpack[_CSROptions]) -> csr_matrix:
        """Assemble the sector matrix in lexicographic row order on CPU."""
        from nqs_torch.exact._operator import to_scipy_csr

        return to_scipy_csr(self, **options)

    def as_linear_operator(self, **options: Unpack[_LinearOptions]) -> LinearOperator:
        """Expose the rows as a matrix-free SciPy operator."""
        from nqs_torch.exact._operator import as_linear_operator

        return as_linear_operator(self, **options)

    def diagonalize(self, **options: Unpack[_EigenOptions]) -> Eigenpairs:
        """Compute low eigenpairs and residuals with the shared exact solver."""
        from nqs_torch.exact import diagonalize

        return diagonalize(self, **options)
