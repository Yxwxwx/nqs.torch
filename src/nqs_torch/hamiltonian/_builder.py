"""Build charge sectors, integral operators and local expressions independently of evaluation."""

from collections.abc import Iterable, Mapping, Sequence
from numbers import Integral
from typing import SupportsIndex, cast

import numpy as np
from numpy.typing import ArrayLike

from nqs_torch.hilbert import Q as _Charge
from nqs_torch.hilbert import Space
from nqs_torch.hilbert._symmetry import _LEGACY_AXES, _LEGACY_CHARGES, _charge_axes

from ._expression import ExprBuilder, Expression, numeric, tokens
from ._operator import Hamiltonian
from ._rows import LocalDefinition

type _Sector = (
    Mapping[int, SupportsIndex]
    | Mapping[str, SupportsIndex]
    | Mapping[int | str, SupportsIndex]
    | Iterable[tuple[int | str, SupportsIndex]]
)
type _Irreps = Iterable[SupportsIndex]
type _Operator = ArrayLike | tuple[_Charge, ArrayLike]


class HamiltonianDriver:
    """Define an ordered local basis, then compile independently reusable expressions."""

    def __init__(self) -> None:
        self.n_sites: int | None = None
        self.ghamil: LocalDefinition | None = None
        self._charge_axes = _LEGACY_AXES
        self._orb_sym = None

    def set_symmetry_groups(self, *groups: str) -> None:
        """Set the ordered Abelian groups using Block2's SAny group names."""
        self._charge_axes = _charge_axes(groups)
        self.n_sites = None
        self.ghamil = None
        self._orb_sym = None

    def Q(self, *values: SupportsIndex) -> _Charge:
        """Build a charge label for this driver's groups, defaulting to their identity."""
        return _Charge._from_axes(self._charge_axes, values)

    def initialize_system(
        self,
        n_sites: SupportsIndex,
        target: _Charge | None = None,
        *,
        sector: _Sector | None = None,
        orb_sym: _Irreps | Iterable[_Irreps] | None = None,
    ) -> None:
        """Select a full Q target, a subset by zero-based position, or the full space."""
        if not isinstance(n_sites, Integral) or isinstance(n_sites, bool) or n_sites < 1:
            raise ValueError("n_sites must be a positive integer")
        if target is not None and sector is not None:
            raise ValueError("specify target or sector, not both")
        if target is not None:
            if not isinstance(target, _Charge):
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
            raw = tuple(orb_sym)
            split = len(raw) == 2 and all(isinstance(g, (tuple, list, np.ndarray)) for g in raw)
            labels = (
                tuple(map(tuple, cast(tuple[_Irreps, _Irreps], raw)))
                if split
                else (cast(tuple[SupportsIndex, ...], raw),)
            )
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
        h1e: ArrayLike,
        g2e: ArrayLike,
        ecore: ArrayLike = 0.0,
        iprint: int = 0,
        orbital_layout: str | None = None,
        orbital_charges: Iterable[_Charge] | None = None,
        integral_layout: str | None = None,
    ) -> Hamiltonian:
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
                if not isinstance(q, _Charge) or q._axes != self._charge_axes:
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
            irreps = cast(
                tuple[tuple[int, ...], ...],
                orbital_labels if split else (orbital_labels, orbital_labels),
            )
            charges = tuple(
                (q(0, 0), q(1, 1, irrep=a), q(1, -1, irrep=b), q(2, 0, irrep=a ^ b))
                for a, b in zip(*irreps, strict=True)
            )
        else:
            flat = cast(tuple[int, ...], orbital_labels)
            irreps = (flat,)
            charges = tuple((q(0), q(1, irrep=g)) for g in flat)
        return charges, irreps, ne, ms2

    def _initialized(self) -> int:
        if self.n_sites is None:
            raise RuntimeError("call initialize_system first")
        return self.n_sites

    def get_custom_hamiltonian(
        self,
        site_basis: Sequence[Iterable[tuple[_Charge, SupportsIndex]]],
        site_ops: Sequence[Mapping[str, _Operator]],
        *,
        site_parity: Sequence[Iterable[SupportsIndex] | None] | None = None,
    ) -> LocalDefinition:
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
                    not isinstance(q, _Charge)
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
                        and isinstance(supplied[0], _Charge)
                    ):
                        delta, supplied = supplied[0], supplied[1]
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

    def expr_builder(self) -> ExprBuilder:
        """Start a fresh expression for the initialized site count."""
        return ExprBuilder(self._initialized())

    def get_hamiltonian(self, expression: Expression) -> Hamiltonian:
        """Compile a finalized expression independently of later driver/builder mutations."""
        if not isinstance(self.ghamil, LocalDefinition):
            raise RuntimeError("assign get_custom_hamiltonian(...) to driver.ghamil first")
        n_sites = len(self.ghamil.charges)
        if n_sites != self.n_sites:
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
                if site >= n_sites or name not in definition.operators[site]:
                    raise ValueError(f"unknown operator {name!r} at site {site}")
        return Hamiltonian(
            definition, expression, Space(definition.charges, self._sector, self._charge_axes)
        )
