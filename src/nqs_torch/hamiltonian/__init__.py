"""Block2-style custom Hamiltonians independent of eigensolvers and wavefunctions."""

from functools import cached_property, partial
from inspect import Parameter, signature
from math import isfinite
from numbers import Integral
from typing import TYPE_CHECKING, Callable, NamedTuple, cast

import numpy as np
import torch

from nqs_torch._dispatch import use_nvidia_triton, use_triton_molecular_direct, validate_execution
from nqs_torch._extensions import _operation
from nqs_torch.hilbert import Q, Space
from nqs_torch.hilbert._symmetry import _LEGACY_AXES, _LEGACY_CHARGES, _charge_axes

from ._expression import ExprBuilder, Expression, numeric, tokens
from ._packed import PackedConnections, PaddedConnections, compact_torch
from ._proposal import ConnectionEvents
from ._rows import Connections, LocalDefinition, RowPlan

if TYPE_CHECKING:
    from ._qc import MolecularRows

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


class PackedRows(NamedTuple):
    """Low-site-first center and target codes, [N] or int64 [words, N]."""

    centers: torch.Tensor
    connections: PackedConnections | PaddedConnections
    bits: int

    def compact_connections(self) -> PackedConnections:
        """Discard padding in row order, keeping the word axis even on empty batches."""
        rows = self.connections
        if isinstance(rows, PaddedConnections):
            codes = rows.states.reshape(*self.centers.shape[:-1], *rows.values.shape)
            return compact_torch(rows.diagonal, codes, rows.values)
        return rows


class PreparedRows(NamedTuple):
    """Device-local evaluator and optional upper bound on off-diagonal entries per row."""

    evaluate: Callable[[torch.Tensor], Connections | PackedRows]
    capacity: int | None = None


@_operation
def prepare_rows(prepare, *, device, execution):
    """Select an optional exact-row evaluator, or return None to use connections."""
    return prepare(device=device, execution=execution)


def _uses_compiled_rows(h):
    """Private row plans may bypass only an unmodified built-in provider."""
    return type(h) is Hamiltonian and "connections" not in vars(h)


def _with_execution(method, execution, *, opaque_keyword=False):
    """Bind the optional selector once, without catching errors from user code."""
    try:
        parameters = signature(method).parameters.values()
    except (TypeError, ValueError):
        accepts_keyword = opaque_keyword  # Preserve the caller's established native signature.
    else:
        accepts_keyword = any(
            p.kind == Parameter.VAR_KEYWORD
            or (
                p.name == "execution"
                and p.kind in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)
            )
            for p in parameters
        )
    return partial(method, execution=execution) if accepts_keyword else method


@_operation
def prepare_connections(prepare, *, threshold, device, execution="auto"):
    """Resolve a direct proposal supplied by the operator or a registered adapter."""
    if getattr(prepare, "__func__", None) is Hamiltonian.prepare_connections:
        if getattr(prepare.__self__.connections, "__func__", None) is not Hamiltonian.connections:
            return None
        return prepare(threshold=threshold, device=device, execution=execution)
    return _with_execution(prepare, execution)(threshold=threshold, device=device)


def _row_query(h, execution, *, validated=False, opaque_keyword=False):
    if _uses_compiled_rows(h):
        return partial(h._rows_checked if validated else h.connections, execution=execution)
    return _with_execution(h.connections, execution, opaque_keyword=opaque_keyword)


class HamiltonianDriver:
    """Define an ordered local basis, then compile independently reusable expressions."""

    def __init__(self):
        self.n_sites = None
        self.ghamil: LocalDefinition | None = None
        self._charge_axes = _LEGACY_AXES
        self._orb_sym = None

    def set_symmetry_groups(self, *groups):
        """Set the ordered Abelian groups using Block2's SAny group names."""
        self._charge_axes = _charge_axes(groups)
        self.n_sites = None
        self.ghamil = None
        self._orb_sym = None

    def Q(self, *values):
        """Build a charge label for this driver's groups, defaulting to their identity."""
        return Q._from_axes(self._charge_axes, values)

    def initialize_system(self, n_sites, target=None, *, sector=None, orb_sym=None):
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
                    or not 0 <= int(axis) < len(self._charge_axes)
                ):
                    raise ValueError(f"unknown conserved charge position {key!r}")
                if axis in selected:
                    raise ValueError(f"duplicate conserved charge position {axis}")
                try:
                    selected[int(axis)] = self._charge_axes[axis].normalize(value)
                except TypeError as error:
                    raise ValueError(f"invalid target {value!r} for charge {key!r}") from error
        if orb_sym is not None:
            orb_sym = tuple(orb_sym)
            split = len(orb_sym) == 2 and all(
                isinstance(g, (tuple, list, np.ndarray)) for g in orb_sym
            )
            labels = tuple(map(tuple, orb_sym)) if split else (orb_sym,)
            if any(
                len(row) != n_sites
                or any(
                    not isinstance(g, Integral)
                    or isinstance(g, (bool, np.bool_))
                    or not 0 <= int(g) <= 7
                    for g in row
                )
                for row in labels
            ):
                raise ValueError("orb_sym must contain one normalized XOR irrep (0..7) per orbital")
            if not any(a.group == "AbelianPG" for a in self._charge_axes) and any(map(any, labels)):
                raise ValueError("nonzero orbital irreps require an AbelianPG axis")
            labels = tuple(tuple(map(int, row)) for row in labels)
            orb_sym = labels if split else labels[0]
        self.n_sites = int(n_sites)
        self._sector = selected
        self._orb_sym = orb_sym
        self.ghamil = None

    def get_qc_hamiltonian(
        self,
        *,
        h1e,
        g2e,
        ecore=0.0,
        iprint=0,
        orbital_layout=None,
        orbital_charges=None,
        integral_layout=None,
    ):
        """Build Slater–Condon bra rows from spatial or spinor chemist integrals.

        Supply a layout and one complete Q per interleaved fermion mode for
        general_s1. Omitting all three keywords preserves the legacy packed layouts.
        """
        from ._qc import MolecularRows

        n_sites = self._initialized()
        if orbital_layout is None and orbital_charges is None and integral_layout is None:
            charges, irreps, ne, ms2 = self._legacy_qc_basis(h1e)
            bits = len(irreps)
            modes = None
        else:
            from nqs_torch.hilbert._configuration import fixed_spin_projection

            if orbital_layout not in ("spatial", "spinor") or orbital_charges is None:
                raise ValueError(
                    "supply orbital_layout ('spatial' or 'spinor') and orbital_charges"
                )
            if integral_layout not in (None, "general_s1"):
                raise ValueError("explicit orbital charges require general_s1 integrals")
            if self._orb_sym is not None:
                raise ValueError("orbital_charges and orb_sym cannot be combined")
            fermi = [i for i, axis in enumerate(self._charge_axes) if axis.fermionic]
            if len(fermi) != 1 or self._charge_axes[fermi[0]].group != "U1Fermi":
                raise ValueError("electronic mode charges require exactly one Fermi axis, U1Fermi")
            bits = 2 if orbital_layout == "spatial" else 1
            modes = tuple(orbital_charges)
            if len(modes) != bits * n_sites:
                raise ValueError("orbital_charges must contain one complete Q per fermion mode")
            angular = [i for i, axis in enumerate(self._charge_axes) if axis.group == "JZ"]
            for i, q in enumerate(modes):
                if not isinstance(q, Q) or q._axes != self._charge_axes:
                    raise ValueError(f"mode {i}: orbital Q must match the driver's ordered groups")
                if q.values[fermi[0]] != 1 or any(q.values[j] % 2 == 0 for j in angular):
                    raise ValueError(
                        f"mode {i}: electron number must be 1 and each two_mj must be odd"
                    )
            zero = self.Q()
            if bits == 2:
                charges = tuple(
                    (zero, a, b, a + b) for a, b in zip(modes[::2], modes[1::2], strict=True)
                )
            else:
                charges = tuple((zero, q) for q in modes)
            ne = self._sector.get(fermi[0])
            ms2 = fixed_spin_projection(charges, self._sector) if bits == 2 else None
            irreps = None
        capacity = bits * n_sites
        if ne is not None and not 0 <= ne <= capacity:
            raise ValueError("electron number is outside the orbital space")
        if ms2 is not None and (
            abs(ms2) > n_sites
            or ne is not None
            and ((ne - ms2) % 2 or abs(ms2) > min(ne, capacity - ne))
        ):
            raise ValueError("spin projection is incompatible with the electron and orbital counts")
        space = Space(charges, self._sector, self._charge_axes)
        plan = MolecularRows(h1e, g2e, ecore, bits, ne, ms2, irreps=irreps, charges=modes)
        if iprint:
            print(
                f"QC: {self.n_sites} orbitals, sector {self._sector}, "
                f"{plan.n_singles} single and {plan.n_doubles} double templates, "
                f"ecore={plan.constant:.16g} Eh, "
                f"discarded {plan.forbidden_count} charge-forbidden integrals "
                f"(max {plan.forbidden_max:.3g} Eh)"
            )
            if plan.permutation_roundoff is not None:
                count, maximum = plan.permutation_roundoff
                print(
                    f"symmetrized {count} allowed integral entries (max correction {maximum:.3g} Eh)"
                )
        return Hamiltonian(None, None, space, plan=plan)

    def _legacy_qc_basis(self, h1e):
        groups = tuple(a.group for a in self._charge_axes)
        pg = groups[-1:] == ("AbelianPG",)
        charges_only = groups[:-1] if pg else groups
        if charges_only not in (("U1Fermi", "U1"), ("U1Fermi",)):
            raise ValueError("QC requires U1Fermi, optional U1 for SZ, then optional AbelianPG")
        if pg and self._orb_sym is None and self._charge_axes is not _LEGACY_AXES:
            raise ValueError("QC with AbelianPG requires orb_sym, including explicit zeros for C1")
        if pg and not 0 <= self._sector.get(len(groups) - 1, 0) <= 7:
            raise ValueError("the normalized target irrep must be in 0..7")
        sz = len(charges_only) == 2
        ne, ms2 = self._sector.get(0), self._sector.get(1) if sz else None
        orbital_labels = self._orb_sym if self._orb_sym is not None else (0,) * self._initialized()
        split = isinstance(orbital_labels[0], tuple)
        if split and (not sz or np.ndim(h1e) != 3):
            raise ValueError("separate alpha/beta irreps require unrestricted SZ integrals")

        def q(*values, irrep=0):
            return self.Q(*values, irrep) if pg else self.Q(*values)

        if sz:
            irreps = orbital_labels if split else (orbital_labels, orbital_labels)
            charges = tuple(
                (q(0, 0), q(1, 1, irrep=a), q(1, -1, irrep=b), q(2, 0, irrep=a ^ b))
                for a, b in zip(*irreps, strict=True)
            )
        else:
            irreps = (orbital_labels,)
            charges = tuple((q(0), q(1, irrep=g)) for g in cast(tuple[int, ...], orbital_labels))
        return charges, irreps, ne, ms2

    def _initialized(self):
        if self.n_sites is None:
            raise RuntimeError("call initialize_system first")
        return self.n_sites

    def get_custom_hamiltonian(self, site_basis, site_ops, *, site_parity=None):
        """Copy bra-ket matrices in declared order and validate optional Abelian delta labels.

        Explicit symmetry groups derive site parity from all Fermi-labelled
        charges, including spectator sites. site_parity overrides the default.
        """
        n_sites = self._initialized()
        if len(site_basis) != n_sites or len(site_ops) != n_sites:
            raise ValueError("site_basis and site_ops must contain one entry per site")
        if site_parity is None:
            site_parity = (None,) * n_sites
        if len(site_parity) != n_sites:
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
                        local[i] - local[j] != delta
                        for i, j in zip(*np.where(matrix != 0), strict=True)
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
        return ExprBuilder(self._initialized())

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

    def __init__(self, definition, expression, space, *, plan=None):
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

    def prepare_connections(self, *, threshold, device, execution="auto"):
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
        with torch.cuda.device_of(occupations):
            return self._hubbard.padded(occupations, dense=True)

    def reference_connections(self, x):
        """Use the factor-by-factor CPU oracle for custom H, or portable tensor QC rows."""
        x = self.space.check(x)
        if x.device.type != "cpu":
            raise ValueError("reference_connections requires CPU input")
        if self._definition is None:
            return self._plan.rows(x)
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
