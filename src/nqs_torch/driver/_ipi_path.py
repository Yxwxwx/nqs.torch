"""Label-free molecular paths and finite supports for inverse iteration."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from math import comb
from operator import index
from typing import Literal

import numpy as np
import torch

from nqs_torch.hamiltonian import HamiltonianDriver
from nqs_torch.local_energy._one_hop import OneHop
from nqs_torch.models import SharedBackboneStates
from nqs_torch.models._ipi import AnchoredAmplitudes, spin_heads
from nqs_torch.sampler import StratifiedMeasure


@dataclass(frozen=True)
class IPIBranch:
    """A single zeroth-order configuration and its same-spin ordinal, starting at zero."""

    anchor: tuple[int, ...]
    root: int

    @property
    def roots(self):
        return (self.root,)

    @property
    def anchors(self):
        return (self.anchor,)


@dataclass(frozen=True)
class IPICluster:
    """Complete initial shell and the ordinals to retain after slope splitting."""

    anchors: tuple[tuple[int, ...], ...]
    roots: tuple[int, ...]


def _occupation(x):
    return (x & 1) + (x >> 1)


def _shell(eps, ne, ms, energy, *, coupled=False):
    """Bounded low-energy occupation search with highest-weight multiplicities."""
    order = np.argsort(eps, kind="stable")
    levels = eps[order]
    n = len(levels)
    tol = 1e-9
    lower = 0
    rows = []

    def visit(i, left, value, occ):
        nonlocal lower
        if left < 0 or left > 2 * (n - i):
            return
        pairs, unpaired = divmod(left, 2)
        bound = value + 2 * sum(levels[i : i + pairs])
        if unpaired:
            bound += levels[i + pairs]
        if bound > energy + tol:
            return
        if i < n:
            for k in range(min(2, left), -1, -1):
                visit(i + 1, left - k, value + k * levels[i], occ + (k,))
            return
        single = occ.count(1)
        if single < ms:
            return
        wrong = (single - ms) // 2
        multiplicity = comb(single, wrong) - (comb(single, wrong - 1) if wrong else 0)
        if value < energy - tol:
            lower += multiplicity
        elif wrong and not coupled:
            raise ValueError("anchor_unresolved: shell requires explicit spin coupling")
        else:
            row = [0] * n
            for orbital, count in zip(order, occ, strict=True):
                row[orbital] = count
            rows.extend(_partners(row, ms))

    visit(0, ne, 0.0, ())
    return lower, tuple(sorted(rows))


def _partners(occ, ms):
    singles = [i for i, v in enumerate(occ) if v == 1]
    for beta in combinations(singles, (len(singles) - ms) // 2):
        yield tuple(3 if v == 2 else 2 if i in beta else v for i, v in enumerate(occ))


def _ranked_groups(states, amplitudes):
    groups, inverse = torch.unique(_occupation(states), dim=0, return_inverse=True)
    mass = amplitudes.abs().square().sum(1)
    norms = mass.new_zeros(len(groups)).index_add_(0, inverse, mass).sqrt()
    pairs = sorted(
        zip(map(tuple, groups.tolist()), norms.tolist(), strict=True),
        key=lambda item: (-item[1], item[0]),
    )
    if not pairs or pairs[0][1] == 0:
        return []
    return [(key, score) for key, score in pairs if score >= pairs[0][1] * 1e-8]


def _candidates(ranked, ms, limit, exclude, *, whole=False):
    rows = []
    for group, _ in ranked:
        members = sorted(set(_partners(group, ms)) - exclude)
        if whole and len(rows) + len(members) > limit:
            continue
        rows.extend(members[: limit - len(rows)])
        if len(rows) == limit:
            break
    return rows


@dataclass
class IPISupport:
    """Frozen deterministic shell and importance strata. No target eigendata."""

    path: MolecularPath
    target: IPIBranch | IPICluster
    core: torch.Tensor
    coefficients: torch.Tensor
    slopes: torch.Tensor
    first: list
    second: list
    first_hop: set
    source_rows: torch.Tensor
    first_order: torch.Tensor
    metadata: dict

    def sampling(self, n_samples, *, first, second=0, capacity):
        """Build disjoint spatial layers with an implicit, full-support complement."""
        idx = self.path.space.index

        def ranks(rows):
            if not rows:
                return ()
            return tuple(idx.rank(torch.tensor(rows, dtype=torch.long)).tolist())

        if index(capacity) < 1:
            raise ValueError("stratum capacity must be positive")
        layers = []
        for groups, quota, excluded in (
            (self.first, first, set(self.target.anchors)),
            (self.second, second, self.first_hop),
        ):
            if not quota:
                continue
            rows = _candidates(groups, self.path.ms, capacity, excluded)
            layers.append((ranks(rows), quota))
        return StratifiedMeasure(
            idx.dimension, tuple(idx.rank(self.core).tolist()), tuple(layers), n_samples
        )

    def driver(
        self,
        sampling,
        *,
        seed,
        floor=1.0,
        shared=True,
        rcond=1e-8,
        lift: Literal["euclidean", "ket", "sampled_ket"] = "euclidean",
        guard_ridge_rel=0.01,
        guard_rows=None,
        device="cpu",
        parallel=None,
        width=32,
        sets=3,
    ):
        """Compose a standard ExcitedVMC from the same anchor used to draw panels."""
        from nqs_torch.distributed import SampleParallel
        from nqs_torch.objective import BlockIPI
        from nqs_torch.optimizer import IPISolver
        from nqs_torch.vqs import MultiState

        from ._excited_vmc import ExcitedVMC

        model = self.model(seed, floor=floor, shared=shared, width=width, sets=sets, device=device)
        state = MultiState(
            self.path.space,
            model=model,
            sampling=sampling,
            n_samples=sampling.n_samples,
            parallel=parallel or SampleParallel(),
            seed=seed,
        )
        opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1.0)
        return ExcitedVMC(
            self.path.final,
            state=state,
            objective=BlockIPI(),
            preconditioner=IPISolver(
                rcond=rcond, lift=lift, guard_ridge_rel=guard_ridge_rel, guard_rows=guard_rows
            ),
            optimizer=opt,
        )

    @torch.no_grad()
    def model(self, seed, *, floor=1.0, shared=True, width=32, sets=3, device="cpu"):
        """Build equal initial wavefunctions for shared and independent backbones."""
        if not 0 < floor <= 1:
            raise ValueError("envelope floor must be in (0,1]")
        n = len(self.target.roots)
        live = spin_heads(
            self.path.space,
            n,
            stream_key(seed, "model", 0),
            shared=shared,
            width=width,
            sets=sets,
            device=device,
        )
        indexer = self.path.space.index
        rng = torch.Generator().manual_seed(stream_key(seed, "scale", 0))
        probe = indexer.unrank(torch.randint(indexer.dimension, (16,), generator=rng))
        sample = torch.cat((self.core, probe)).to(device)
        beta = live.amplitude(sample).abs().square().mean().sqrt()
        if not torch.isfinite(beta) or beta <= 0:
            raise ArithmeticError("unresolved amplitude scale")
        envelope = {key: max(floor, (score / self.first[0][1]) ** 0.5) for key, score in self.first}
        envelope.update({tuple(row): 1.0 for row in _occupation(self.core).tolist()})
        net = AnchoredAmplitudes(
            live,
            self.core,
            self.coefficients,
            beta.reciprocal(),
            torch.tensor(list(envelope)),
            torch.tensor(list(envelope.values()), dtype=torch.float64),
            floor if self.first else 1.0,
        ).to(device)
        net.support_identity = self.metadata["sha256"]
        net.transport_identity = (self.path.fingerprint, self.target, seed)
        net.slopes = tuple(self.slopes.tolist())
        net.lower = self.metadata["lower"]
        return SharedBackboneStates(net, n_states=n, space=self.path.space).eval()


def stream_key(seed, stream, counter):
    """Independent counter-based streams, invariant to rank and choice of control arm."""
    key = f"ipi-v1/{index(seed)}/{stream}/{index(counter)}".encode()
    return int.from_bytes(sha256(key).digest()[:8], "little") % (2**63 - 1)


def _shell_mixing(v, u, slopes, which, outside):
    """Solve the target/guard Sylvester equation in the slope eigenbasis."""
    guard = [i for i in range(len(slopes)) if i not in which]
    if not guard:
        return torch.zeros_like(u[:, which])
    gap = slopes[which] - slopes[guard, None]
    if (gap.abs() <= 1.0e-8).any():
        raise ValueError("anchor_unresolved: slope boundary")
    g = u[:, guard]
    return g @ (((v @ g).mH @ outside) / gap)


class MolecularPath:
    """Linear interpolation from a diagonal orbital Hamiltonian to spatial QC integrals."""

    def __init__(self, *, eps, ne, c0, h1e, g2e, ecore=0.0):
        a, b = map(index, ne)
        self.ne = (a, b)
        self.ms = a - b
        self.c0, self.ecore = float(c0), float(ecore)
        if not np.isfinite((self.c0, self.ecore)).all() or np.iscomplexobj(eps):
            raise ValueError("finite offsets and real orbital energies required")
        self.eps = np.array(eps, dtype=np.float64)
        self.h1e, self.g2e = np.array(h1e), np.array(g2e)
        if self.eps.ndim != 1 or not 0 <= b <= a <= len(self.eps):
            raise ValueError("expected orbital energies and a highest-weight (alpha,beta) sector")
        digest = sha256(repr((self.ne, self.c0, self.ecore)).encode())
        for data in (self.eps, self.h1e, self.g2e):
            if not np.isfinite(data).all():
                raise ValueError("nonfinite path coefficients")
            digest.update(repr((data.shape, data.dtype.str)).encode())
            digest.update(data.tobytes())
            data.flags.writeable = False
        self.fingerprint = digest.hexdigest()
        self._driver = HamiltonianDriver()
        self._driver.set_symmetry_groups("U1Fermi", "U1")
        self._driver.initialize_system(len(self.eps), target=self._driver.Q(a + b, a - b))
        self.final = self._at(1.0)
        self.space = self.final.space

    def _at(self, lam):
        return self._driver.get_qc_hamiltonian(
            h1e=(1 - lam) * np.diag(self.eps) + lam * self.h1e,
            g2e=lam * self.g2e,
            ecore=(1 - lam) * self.c0 + lam * self.ecore,
        )

    def __call__(self, lam):
        if not 0 <= lam <= 1:
            raise ValueError("path coordinate must be in [0,1]")
        return self.final if lam == 1 else self._at(lam)

    @torch.no_grad()
    def coupled(self, roots):
        """Prepare a block crossing complete spin-coupled H0 shells."""
        from ._ipi_shell import coupled_support

        return coupled_support(self, tuple(map(index, roots)))

    def first_shell(self):
        """Find the entire first excited shell of a gapped independent-particle reference."""
        eps = np.sort(self.eps)
        gaps = [eps[k] - eps[k - 1] for k in self.ne if 0 < k < len(eps)]
        if not gaps or min(gaps) <= 1e-9:
            raise ValueError("anchor_unresolved: reference gap")
        energy = sum(eps[:k].sum() for k in self.ne) + min(gaps)
        lower, rows = _shell(self.eps, sum(self.ne), self.ms, energy)
        if lower != 1:
            raise ValueError("anchor_unresolved: nonunique reference")
        return rows

    def diagonal(self, x):
        return _occupation(x).double() @ torch.tensor(self.eps, device=x.device) + self.c0

    def _source(self, states, coefficients):
        """Scatter H ket columns using the conjugate of bra connections, then subtract H0."""
        op = OneHop.build(self.final, states, torch.ones(len(states), dtype=torch.float64))
        dtype = torch.promote_types(coefficients.dtype, op.values.dtype)
        coeff = coefficients.to(dtype)
        values = coeff.new_zeros((len(op.states), coeff.shape[1]))
        values[op.centers[op.order]] = coeff
        result = values * (values.real.new_zeros(len(values)) - self.diagonal(op.states))[:, None]
        result[op.centers] += op.diag[:, None] * values[op.centers]
        result.index_add_(0, op.ket, op.values.conj()[:, None] * values[op.centers[op.bra]])
        return op.states, result, op.centers[op.order], len(op.bra)

    @torch.no_grad()
    def prepare(self, target, *, second_order=False, source_limit=64):
        """Resolve the shell by first-order slopes. Second order only changes sampling."""
        if not target.anchors or any(len(x) != len(self.eps) for x in target.anchors):
            raise ValueError("anchor_unresolved: each shell row must cover all orbitals")
        core = torch.tensor([tuple(map(index, x)) for x in target.anchors], dtype=torch.long)
        self.space.index.rank(core)
        energy = self.diagonal(core)[0].item()
        lower, complete = _shell(self.eps, sum(self.ne), self.ms, energy - self.c0)
        if tuple(sorted(map(tuple, core.tolist()))) != complete:
            raise ValueError("anchor_unresolved: incomplete zeroth-order shell")
        which = [index(k) - lower for k in target.roots]
        if not which or which != sorted(set(which)) or which[0] < 0 or which[-1] >= len(core):
            raise ValueError("anchor_unresolved: incorrect same-spin ordinal")
        if not 1 <= source_limit <= 64:
            raise ValueError("second-order sources are limited to 64 determinants")
        states, v, loc, edges = self._source(core, torch.eye(len(core), dtype=torch.float64))
        slopes, u = torch.linalg.eigh(v[loc])
        for i, gap in enumerate(slopes.diff().tolist()):
            if (i in which) != (i + 1 in which) and gap <= 1e-8:
                raise ValueError("anchor_unresolved: slope boundary")
        q0 = u[:, which]
        r = v @ q0
        r[loc] = 0  # Exact slope eigenvectors have no in-shell residual.
        ranked = _ranked_groups(states, r)
        first = ranked[:4096]
        total = sum(s * s for _, s in ranked)
        excluded = set(map(tuple, states.tolist()))
        denom = self.diagonal(states) - energy
        denom[loc] = 1.0
        if (denom.abs() <= 1e-9).any():
            raise ValueError("anchor_unresolved: omitted zero denominator")
        z1 = -r / denom[:, None]
        z1[loc] = _shell_mixing(v, u, slopes, which, z1)
        second = []
        source_rows = second_kets = second_edges = 0
        if second_order:
            rows = _candidates(first, self.ms, source_limit, set(complete), whole=True)
            if rows:
                keys = {tuple(row): i for i, row in enumerate(states.tolist())}
                values = torch.cat((z1, z1.new_zeros((1, len(which)))))
                data = values[[keys.get(row, -1) for row in rows]]
                source_rows = len(rows)
                new, y, _, second_edges = self._source(torch.tensor(rows), data)
                second_kets = len(new)
                mask = torch.tensor([tuple(x) not in excluded for x in new.tolist()])
                second = _ranked_groups(new[mask], y[mask])[:4096]
        identity = sha256(
            self.fingerprint.encode()
            + repr((target, first, second)).encode()
            + q0.numpy().tobytes()
        )
        meta = dict(
            sha256=identity.hexdigest(),
            lower=lower,
            energy=energy,
            slopes=slopes.tolist(),
            first_groups=len(first),
            second_groups=len(second),
            first_kets=len(states),
            first_edges=edges,
            second_rows=source_rows,
            second_kets=second_kets,
            second_edges=second_edges,
            discarded_fraction=sum(s * s for _, s in ranked[4096:]) / total if total else 0.0,
        )
        return IPISupport(self, target, core, q0, slopes, first, second, excluded, states, z1, meta)
