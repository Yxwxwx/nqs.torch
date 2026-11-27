"""Block2-style custom Hamiltonians independent of eigensolvers and wavefunctions."""

from functools import cached_property
from numbers import Integral

import numpy as np
import torch

from nqs_torch._dispatch import use_nvidia_triton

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
                    or not 0 <= axis < len(self._charge_axes)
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
            if len(orb_sym) != n_sites or any(
                not isinstance(g, Integral) or isinstance(g, (bool, np.bool_)) or not 0 <= g <= 7
                for g in orb_sym
            ):
                raise ValueError("orb_sym must contain one normalized XOR irrep (0..7) per orbital")
            if not any(a.group == "AbelianPG" for a in self._charge_axes) and any(orb_sym):
                raise ValueError("nonzero orbital irreps require an AbelianPG axis")
            orb_sym = tuple(map(int, orb_sym))
        self.n_sites = int(n_sites)
        self._sector = selected
        self._orb_sym = orb_sym
        self.ghamil = None

    def get_qc_hamiltonian(self, *, h1e, g2e, ecore=0.0, iprint=0):
        """Build a real molecular Hamiltonian from chemist s1, s4 or s8 ERIs."""
        from ._qc import MolecularRows

        self._initialized()
        groups = tuple(a.group for a in self._charge_axes)
        pg = groups == ("U1Fermi", "U1", "AbelianPG")
        if not pg and groups != ("U1Fermi", "U1"):
            raise ValueError("QC requires U1Fermi, U1, and optionally AbelianPG in this order")
        if pg and self._orb_sym is None:
            raise ValueError("QC with AbelianPG requires orb_sym, including explicit zeros for C1")
        if pg and not 0 <= self._sector.get(2, 0) <= 7:
            raise ValueError("the normalized target irrep must be in 0..7")
        ne, ms2 = self._sector.get(0), self._sector.get(1)
        if ne is not None and not 0 <= ne <= 2 * self.n_sites:
            raise ValueError("electron number is outside the orbital space")
        if ms2 is not None and (
            abs(ms2) > self.n_sites
            or (ne is not None and ((ne - ms2) % 2 or abs(ms2) > min(ne, 2 * self.n_sites - ne)))
        ):
            raise ValueError("spin projection is incompatible with the electron and orbital counts")
        irreps = self._orb_sym if pg else (0,) * self.n_sites
        charges = tuple(
            tuple(
                self.Q(n, s, *([g if n == 1 else 0] if pg else []))
                for n, s in ((0, 0), (1, 1), (1, -1), (2, 0))
            )
            for g in irreps
        )
        space = Space(charges, self._sector, self._charge_axes)
        plan = MolecularRows(h1e, g2e, ecore, irreps, ne, ms2)
        if iprint:
            print(
                f"QC: {self.n_sites} orbitals, sector {self._sector}, "
                f"{plan.n_singles} single and {plan.n_doubles} double templates, "
                f"ecore={plan.constant:.16g} Eh, "
                f"discarded {plan.forbidden_count} PG-forbidden integrals "
                f"(max {plan.forbidden_max:.3g} Eh)"
            )
        return Hamiltonian(None, None, space, plan=plan)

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
        packed = self._packed_rows(x, execution)
        if packed is None:
            return self._plan.rows(x)
        _, rows, bits = packed
        return rows.unpack(x.shape[1], bits)

    def _packed_rows(self, x, execution, *, padded=False):
        nvidia = use_nvidia_triton(x.device, execution)
        if execution != "auto" or (not nvidia and x.device.type != "cpu"):
            return None
        if self._definition is None:
            result, bits = self._plan.packed(x, nvidia, padded=padded), 2
        elif self._hubbard is not None:
            result, bits = self._hubbard.packed(x, nvidia, padded=padded), 2
        elif self._exchange is not None:
            result, bits = self._exchange.packed(x, nvidia, padded=padded), 1
        else:
            return None
        return (*result, bits) if result is not None else None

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
