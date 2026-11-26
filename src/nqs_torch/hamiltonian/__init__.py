"""Block2-style custom Hamiltonians independent of eigensolvers and wavefunctions."""

from functools import cached_property
from numbers import Integral

import numpy as np
import torch

from nqs_torch._backend import use_nvidia_triton

from ._expression import ExprBuilder, Expression, numeric, tokens
from ._rows import Connections, LocalDefinition, RowPlan
from ._space import _LEGACY_AXES, _LEGACY_CHARGES, Q, Space, _charge_axes

__all__ = ["Q", "Connections", "Hamiltonian", "HamiltonianDriver"]


class HamiltonianDriver:
    """Define an ordered local basis, then compile independently reusable expressions."""

    def __init__(self):
        self.n_sites = None
        self.ghamil = None
        self._charge_axes = _LEGACY_AXES

    def set_symmetry_groups(self, *groups):
        """Set the ordered Abelian groups using Block2's SAny group names."""
        self._charge_axes = _charge_axes(groups)
        self.n_sites = None
        self.ghamil = None

    def Q(self, *values):
        """Build a charge label for this driver's groups, defaulting to their identity."""
        return Q._from_axes(self._charge_axes, values)

    def initialize_system(self, n_sites, target=None, *, sector=None):
        """Select a full Q target, a subset by zero-based position, or the full space."""
        if not isinstance(n_sites, Integral) or isinstance(n_sites, bool) or n_sites < 1:
            raise ValueError("n_sites must be a positive integer")
        if target is not None and sector is not None:
            raise ValueError("specify target or sector, not both")
        if target is not None:
            if not isinstance(target, Q):
                raise TypeError("target must be Q or None")
            if target._axes != self._charge_axes:
                raise ValueError("target must match the driver's symmetry groups")
            selected = dict(enumerate(target.values))
        else:
            selected = {}
            legacy = self._charge_axes is _LEGACY_AXES
            for key, value in (dict(sector) if sector is not None else {}).items():
                axis = key
                if legacy and key in _LEGACY_CHARGES:
                    axis = _LEGACY_CHARGES.index(key)
                if (
                    not isinstance(axis, Integral)
                    or isinstance(axis, bool)
                    or not 0 <= axis < len(self._charge_axes)
                ):
                    raise ValueError(f"unknown conserved charge position {key!r}")
                if axis in selected:
                    raise ValueError(f"duplicate conserved charge position {axis}")
                try:
                    selected[int(axis)] = self._charge_axes[axis].normalize(value)
                except TypeError as error:
                    raise ValueError(f"invalid target {value!r} for charge {key!r}") from error
        self.n_sites = int(n_sites)
        self._sector = selected
        self.ghamil = None

    def _initialized(self):
        if self.n_sites is None:
            raise RuntimeError("call initialize_system first")

    def get_custom_hamiltonian(self, site_basis, site_ops, *, site_parity=None):
        """Copy bra-ket matrices in declared order and validate optional Abelian delta labels.

        Explicit symmetry groups derive site parity from all Fermi-labelled
        charges, including spectator sites. site_parity overrides the default.
        """
        self._initialized()
        if len(site_basis) != self.n_sites or len(site_ops) != self.n_sites:
            raise ValueError("site_basis and site_ops must contain one entry per site")
        if site_parity is None:
            site_parity = (None,) * self.n_sites
        if len(site_parity) != self.n_sites:
            raise ValueError("site_parity must contain one entry per site")
        charges, operators, parities = [], [], []
        matrix_tables = {}
        for site, (blocks, ops, parity) in enumerate(zip(site_basis, site_ops, site_parity)):
            local = []
            for q, count in blocks:
                if (
                    not isinstance(q, Q)
                    or not isinstance(count, Integral)
                    or isinstance(count, bool)
                    or count < 1
                ):
                    raise ValueError(f"site {site}: expected (Q, positive multiplicity) blocks")
                if q._axes != self._charge_axes:
                    raise ValueError(
                        f"site {site}: local Q must match the driver's symmetry schema"
                    )
                local.extend([q] * count)
            d = len(local)
            if d == 0:
                raise ValueError(f"site {site}: empty local basis")
            if parity is not None:
                parity = tuple(parity)
                if len(parity) != d or any(p not in (0, 1) for p in parity):
                    raise ValueError(f"site {site}: expected one 0/1 parity per local state")
                parity = tuple(map(int, parity))
            key = id(ops), tuple(local)
            if key not in matrix_tables:
                validated = {}
                for name, supplied in ops.items():
                    if name != "" and tokens(name) != (name,):
                        raise ValueError(f"site {site}: invalid local operator name {name!r}")
                    delta = None
                    if (
                        isinstance(supplied, tuple)
                        and len(supplied) == 2
                        and isinstance(supplied[0], Q)
                    ):
                        delta, supplied = supplied
                        if delta._axes != self._charge_axes:
                            raise ValueError(
                                f"site {site}, operator {name!r}: incompatible charge delta schema"
                            )
                    matrix = numeric(supplied)
                    if matrix.shape != (d, d):
                        raise ValueError(f"site {site}, operator {name!r}: expected shape {(d, d)}")
                    if delta is not None and any(
                        local[i] - local[j] != delta for i, j in zip(*np.nonzero(matrix))
                    ):
                        raise ValueError(
                            f"site {site}, operator {name!r}: invalid charge delta {delta}"
                        )
                    matrix.flags.writeable = False
                    validated[name] = matrix
                if "" not in validated or not np.array_equal(validated[""], np.eye(d)):
                    raise ValueError(f"site {site}: the empty-name matrix must be the identity")
                matrix_tables[key] = validated
            charges.append(tuple(local))
            operators.append(matrix_tables[key])
            parities.append(parity)
        return LocalDefinition(tuple(charges), tuple(operators), tuple(parities))

    def expr_builder(self):
        self._initialized()
        return ExprBuilder(self.n_sites)

    def get_hamiltonian(self, expression):
        """Compile a finalized expression independently of later driver/builder mutations."""
        if not isinstance(self.ghamil, LocalDefinition):
            raise RuntimeError("assign get_custom_hamiltonian(...) to driver.ghamil first")
        if len(self.ghamil.charges) != self.n_sites:
            raise ValueError("local definition and initialized site count differ")
        if not isinstance(expression, Expression):
            raise TypeError("get_hamiltonian expects a finalized expression")
        definition = LocalDefinition(
            self.ghamil.charges,
            tuple(dict(ops) for ops in self.ghamil.operators),
            self.ghamil.parity,
        )
        for term, _ in expression.original:
            for site, name in term:
                if site >= self.n_sites or name not in definition.operators[site]:
                    raise ValueError(f"unknown operator {name!r} at site {site}")
        return Hamiltonian(
            definition, expression, Space(definition.charges, self._sector, self._charge_axes)
        )


class Hamiltonian:
    """Compiled Abelian operator providing local queries and optional full-sector ED."""

    def __init__(self, definition, expression, space):
        self.space = space
        self._definition = definition
        self._expression = expression
        self._plan = RowPlan(definition, expression, space)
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
    def index(self):
        """Lazy lexicographic sector index, used for ED and eigenvector interpretation."""
        return self.space.index

    @property
    def dtype(self):
        """Float64 or complex128 coefficients and row values."""
        return self._plan.dtype

    def connections(self, x, *, execution="auto"):
        """Query H[x,y] for integer local state IDs [B,L] on a PyTorch device.

        All outputs stay on the input device. States and offsets are int64.
        Diagonal holds one value per row. Nonzero off-diagonals use offsets
        [B+1], states [M,L], and values [M]. No global indexing is used.
        Pass execution="torch" to use the generic tensor path on any device.
        """
        x = self.space.check(x)
        if use_nvidia_triton(x.device, execution) and self._hubbard is not None:
            return self._hubbard.compact(x)
        return self._plan.rows(x)

    @cached_property
    def _hubbard(self):
        from ._hubbard import lower_hubbard

        return lower_hubbard(self)

    def padded_fermion_connections(self, occupations, *, validate=True):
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
        return self._hubbard.padded(occupations, dense=True)

    def reference_connections(self, x):
        """Slow independent CPU oracle evaluating the original product factor by factor."""
        x = self.space.check(x)
        if x.device.type != "cpu":
            raise ValueError("reference_connections requires CPU input")
        diagonal, offsets, states, values = [], [0], [], []

        def coefficient(value):
            return value if self.dtype == torch.complex128 else value.real

        for bra in map(tuple, x.tolist()):
            row = self._plan.reference_row(bra, self._definition, self._expression)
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

    def to_scipy_csr(self, **options):
        from nqs_torch.exact._operator import to_scipy_csr

        return to_scipy_csr(self, **options)

    def as_linear_operator(self, **options):
        from nqs_torch.exact._operator import as_linear_operator

        return as_linear_operator(self, **options)

    def diagonalize(self, **options):
        from nqs_torch.exact import diagonalize

        return diagonalize(self, **options)
