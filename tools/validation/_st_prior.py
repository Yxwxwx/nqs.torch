"""Validation-only spin-complete sparse Ritz search. No sector enumerator or oracle."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from itertools import combinations
from math import comb, isfinite
from time import perf_counter

import numpy as np
import torch
from _st_policy import Guard
from _st_tracking import compete, match

from nqs_torch.estimator import SpinSquaredOperator


@dataclass(frozen=True)
class TargetRequest:
    root: int | None = None
    omega: float | None = None
    reference: dict[bytes, complex] | set[bytes] | None = None
    window: tuple[float, float] | None = None
    unit: str = "Eh"

    def __post_init__(self):
        if self.unit != "Eh" or all(
            v is None for v in (self.root, self.reference, self.window, self.omega)
        ):
            raise ValueError("specify an absolute target in Eh")
        if self.root is not None and (
            type(self.root) is not int
            or self.root < 0
            or self.reference is not None
            or self.window is not None
        ):
            raise ValueError("ordinal must be a nonnegative index and unambiguous")
        if self.omega is not None and (
            not isfinite(self.omega)
            or any(v is not None for v in (self.root, self.window, self.reference))
        ):
            raise ValueError("fixed shift is a separate request")
        if self.window is not None and (
            len(self.window) != 2
            or not all(map(isfinite, self.window))
            or self.window[0] >= self.window[1]
        ):
            raise ValueError("expected open window (low, high)")
        if self.reference is not None and (
            not isinstance(self.reference, (dict, set))
            or not self.reference
            or any(not isinstance(key, bytes) for key in self.reference)
            or isinstance(self.reference, dict)
            and (
                not all(map(np.isfinite, self.reference.values()))
                or not any(self.reference.values())
            )
        ):
            raise ValueError("invalid reference")


@dataclass(frozen=True)
class PriorBudget:
    columns: int = 64
    internal: int = 2048
    external: int = 8192
    edges: int = 4_000_000
    memory: int = 256 << 20
    seconds: float = 18.0
    rounds: int = 5
    block: int = 32

    def __post_init__(self):
        if not all(
            isfinite(v) and v > 0 and (name == "seconds" or type(v) is int)
            for name, v in asdict(self).items()
        ):
            raise ValueError("nonpositive prior budget")


@dataclass
class SpectrumProposal:
    status: str
    omega: float | None = None
    root: int | None = None
    evidence: str = "empirical"
    history: list = field(default_factory=list)
    costs: dict = field(default_factory=dict)
    configurations: tuple[bytes, ...] = ()
    vectors: np.ndarray | None = None

    @property
    def ready(self):
        return self.status == "ready"


class Exhausted(Exception):
    pass


def group(row):
    return bytes((0, 1, 1, 2)[v] for v in row)


def tensor(keys):
    return torch.tensor([list(x) for x in keys], dtype=torch.int64)


def keys(x):
    return [row.tobytes() for row in x.numpy().astype(np.uint8)]


def closure(occupation, ms, cap):
    slots = [i for i, v in enumerate(occupation) if v == 1]
    up = (len(slots) + ms) // 2
    if not 0 <= up <= len(slots) or 2 * up != len(slots) + ms:
        raise ValueError("incompatible spin sector")
    if comb(len(slots), up) > cap:
        raise Exhausted("spin_closure")
    out = []
    for alpha in combinations(slots, up):
        out.append(
            bytes(
                3 if v == 2 else 0 if not v else 1 if j in alpha else 2
                for j, v in enumerate(occupation)
            )
        )
    return out


def seeds(h, mo, *, active=None, doubles=False, cap=2048):
    """Generate legal RHF singles plus optional doubles or restricted active seeds."""
    _, ne, ms = h.space.fermion_layout
    if ne % 2 or ms != 0:
        raise ValueError("provide explicit seeds for open shells")
    n = len(mo)
    filled = ne // 2
    rows = set()

    def add(up, down):
        row = bytes(int(i in up) + 2 * int(i in down) for i in range(n))
        if len(rows) >= cap and row not in rows:
            raise Exhausted("seed_generation")
        rows.add(row)

    hf = set(range(filled))
    for order in range(1 + int(doubles) + 1):
        for i in range(order + 1):
            j = order - i
            for a in combinations(range(filled), i):
                for b in combinations(range(filled, n), i):
                    for c in combinations(range(filled), j):
                        for d in combinations(range(filled, n), j):
                            add((hf - set(a)) | set(b), (hf - set(c)) | set(d))
    if active is not None:
        if not filled <= active <= n:
            raise ValueError("invalid active seed")
        while filled < active < n and abs(mo[active] - mo[active - 1]) < 1e-7:
            active -= 1
        for up in combinations(range(active), filled):
            for down in combinations(range(active), filled):
                add(up, down)
    x = tensor(sorted(rows))
    return keys(x[h.space.contains(x)])


def scatter(out, src, dst, values, columns):
    """Each row I is a bra. Sum all signed paths into ket a before scoring."""
    np.add.at(out, dst, values.conj()[:, None] * columns[src])


class Support:
    """Append-only local row numbers for complete occupation groups and H images."""

    def __init__(self, h, budget, two_s):
        self.h = h
        self.limit = budget
        self.two_s = two_s
        _, _, self.ms = h.space.fermion_layout
        if self.ms is None or two_s < abs(self.ms) or (two_s - self.ms) % 2:
            raise ValueError("incompatible S and Ms")
        self.start = perf_counter()
        self.workspace = 0
        self.cost: dict = dict(
            edges=0,
            columns=0,
            peak_bound=0,
            seconds=0.0,
            connections_s=0.0,
            merge_s=0.0,
            eigh_s=0.0,
            rows_applied=0,
            discarded=0,
        )
        self.ids = {}
        self.rows = []
        self.members = {}
        self.diag = {}
        self.explicit = set()
        self.q = np.empty((0, 0))
        self.hq = self.q
        self.spin = SpinSquaredOperator(h.space)
        self.n = len(h.space.dims)

    def check(self, extra=0):
        self.cost["seconds"] = perf_counter() - self.start
        bound = (
            self.workspace
            + (len(self.rows) + extra) * (1024 + 8 * self.n + 128 * self.limit.columns)
            + 128 * self.limit.columns**2
        )
        self.cost["peak_bound"] = max(bound, self.cost["peak_bound"])
        if bound > self.limit.memory:
            raise Exhausted("memory")
        if self.cost["seconds"] > self.limit.seconds:
            raise Exhausted("seconds")

        return bound

    def include(self, key):
        if key not in self.ids:
            g = group(key)
            room = self.limit.external - len(self.rows)
            members = closure(g, self.ms, room)
            self.check(len(members))
            self.members[g] = members
            for row in members:
                self.ids[row] = len(self.rows)
                self.rows.append(row)
        return self.ids[key]

    def explicit_basis(self, groups, limit):
        pieces = []
        for g in groups:
            if g in self.explicit:
                continue
            members = closure(g, self.ms, self.limit.internal)
            self.include(members[0])
            self.workspace = (128 + 8 * self.n) * len(members) ** 2
            self.check()
            d, off, x, v = self.spin.connections(tensor(members))
            local = {row: i for i, row in enumerate(members)}
            block = np.diag(d.numpy()).copy()
            block[np.repeat(np.arange(len(d)), off.diff().numpy()), [local[y] for y in keys(x)]] = (
                v.numpy()
            )
            vals, u = np.linalg.eigh(block)
            csf = u[:, abs(vals - self.two_s * (self.two_s + 2) / 4) < 1e-9]
            self.workspace = 0
            if csf.shape[1] > limit:
                continue
            self.explicit.add(g)
            if csf.shape[1]:
                pieces.append(([self.ids[y] for y in members], csf))
                limit -= csf.shape[1]
            if not limit:
                break
        p = np.zeros((len(self.rows), sum(u.shape[1] for _, u in pieces)))
        j = 0
        for idx, u in pieces:
            p[idx, j : j + u.shape[1]] = u
            j += u.shape[1]
        return p

    def blocks(self, indices):
        # Spatial two-body bound before requesting even one batch of edges.
        _, ne, _ = self.h.space.fermion_layout
        holes = 2 * self.n - ne
        degree = 1 + ne * holes + comb(ne, 2) * comb(holes, 2)
        edge_bytes = 256 + 16 * self.n + 32 * self.limit.columns
        cursor = 0
        while cursor < len(indices):
            live = self.check()
            width = min(
                self.limit.block,
                (self.limit.memory - live) // (degree * edge_bytes),
                (self.limit.edges - self.cost["edges"]) // degree,
            )
            if width < 1:
                raise Exhausted("edge_workspace")
            ids = indices[cursor : cursor + width]
            cursor += len(ids)
            self.workspace = len(ids) * degree * edge_bytes
            self.check()
            tic = perf_counter()
            d, o, x, v = self.h.connections(tensor([self.rows[i] for i in ids]))
            self.cost["connections_s"] += perf_counter() - tic
            self.cost["edges"] += len(v) + len(d)
            self.cost["rows_applied"] += len(d)
            if d.is_complex() or v.is_complex():
                raise TypeError("sparse QC validation requires real spin-conserving integrals")
            self.diag.update(zip(ids, d.tolist(), strict=True))
            yield ids, d.numpy(), o.diff().numpy(), keys(x), v.numpy()
            self.workspace = 0

    def append(self, p):
        if not p.shape[1]:
            raise Exhausted("no_independent_columns")
        if self.cost["columns"] + p.shape[1] > self.limit.columns:
            raise Exhausted("columns")
        ids = np.flatnonzero(np.any(p != 0, axis=1))
        active = set(ids) | set(np.flatnonzero(np.any(self.q != 0, axis=1)))
        if len(active) > self.limit.internal:
            raise Exhausted("internal")
        self.cost["internal"] = len(active)
        hp = np.zeros_like(p)
        for chunk, d, counts, targets, values in self.blocks(ids):
            tic = perf_counter()
            dst = [self.include(y) for y in targets]
            if len(hp) < len(self.rows):
                hp = np.pad(hp, ((0, len(self.rows) - len(hp)), (0, 0)))
            hp[chunk] += d[:, None] * p[chunk]
            scatter(hp, np.repeat(chunk, counts), dst, values, p)
            self.cost["merge_s"] += perf_counter() - tic

        def pad(x):
            return np.pad(x, ((0, len(hp) - len(x)), (0, 0)))

        self.q = np.column_stack((pad(self.q), pad(p)))
        self.hq = np.column_stack((pad(self.hq), hp))
        self.cost.update(columns=self.q.shape[1], support=len(self.rows))
        self.check()

    def levels(self):
        tic = perf_counter()
        matrix = self.q.T @ self.hq
        if (
            not np.allclose(self.q.T @ self.q, np.eye(len(matrix)), rtol=0, atol=1e-9)
            or np.linalg.norm(matrix - matrix.T) > 1e-8
        ):
            raise ValueError("invalid projection")
        values, c = np.linalg.eigh((matrix + matrix.T) / 2)
        self.cost["eigh_s"] += perf_counter() - tic
        return values, self.q @ c, self.hq @ c

    def expand(self, method, k, levels, y, hy, room, *, roots=None):
        if method in {"ground", "diag_ground"}:
            ids = [0]
        elif method == "diag_joint":
            if not 0 < k < len(levels) - 1:
                raise Exhausted("insufficient_protection")
            ids = sorted({0, k - 1, k, k + 1})
        else:
            ids = [k - 1, k]
        if method.endswith("four"):
            ids = list(range(max(0, k - 2), min(k + 2, len(levels))))
        if roots is not None:
            if not roots or any(i < 0 or i >= len(levels) for i in roots):
                raise ValueError("requested an unavailable Ritz column")
            ids = sorted(set(roots))
        r = hy[:, ids] - y[:, ids] * levels[ids]
        if method.startswith(("diag", "sci")):
            for _ in self.blocks([i for i in range(len(y)) if i not in self.diag]):
                pass
        if method.startswith("sci"):
            scores = {}
            floor = max(1e-6, 0.05 * (levels[k] - levels[k - 1]))
            for g, members in self.members.items():
                if g in self.explicit:
                    continue
                ix = [self.ids[row] for row in members]
                den = abs(np.array([self.diag[i] for i in ix])[:, None] - levels[ids])
                weight = 1 if method == "sci_norm" else np.maximum(den, floor)
                scores[g] = float(np.sum(abs(r[ix]) ** 2 / weight))
            groups = sorted(scores, key=lambda g: (-scores[g], g))[:32]
            self.append(self.explicit_basis(groups, min(room, 8 if method == "sci_pair" else 4)))
            return
        if method.startswith("diag"):
            for members in self.members.values():
                ix = [self.ids[row] for row in members]
                dif = levels[ids] - np.mean([self.diag[i] for i in ix])
                r[ix] *= dif / (dif**2 + 1e-6)
        for _ in range(2):
            r -= self.q @ (self.q.T @ r)
        u, s, _ = np.linalg.svd(r, full_matrices=False)
        rank = min(room, int((s > max(1e-10, s[0] * 1e-12)).sum()))
        self.cost["discarded"] += len(s) - rank
        self.cost["discarded_norm"] = float(np.linalg.norm(s[rank:]))
        self.append(u[:, :rank])


def _choose(request, levels, candidates, support):
    if request.root is not None:
        return request.root
    allowed = np.ones(len(levels), bool)
    if request.window is not None:
        lo, hi = request.window
        if levels[0] >= lo or levels[-1] <= hi:
            raise Exhausted("missing_window_guards")
        allowed = (levels > lo) & (levels < hi)
    if request.reference is None:
        if allowed.sum() != 1:
            raise Exhausted("ambiguous_window")
        return int(allowed.argmax())
    ref = request.reference
    indices = [support.ids[key] for key in ref]
    if isinstance(ref, dict):
        basis = np.zeros((len(candidates), 1), complex)
        basis[indices, 0] = list(ref.values())
    else:
        support.workspace = 128 * len(candidates) * len(indices)
        support.check()
        support.workspace = 0
        basis = np.zeros((len(candidates), len(indices)))
        basis[indices, np.arange(len(indices))] = 1
    evidence = compete(basis, candidates, allowed)
    if evidence.selected is None:
        raise Exhausted("character_unresolved")
    return evidence.selected


def resolve(h, request, initial, budget, *, method="pair", two_s=0, early=True):
    """Resolve once. The index in a character search is local to the projection."""
    if request.omega is not None:
        return SpectrumProposal("ready", request.omega)
    if request.root == 0:
        return SpectrumProposal("use_ground_state")
    if method not in {"pair", "diag_pair", "four", "diag_four", "sci", "sci_norm", "sci_pair"}:
        raise ValueError("unknown expansion")
    search = Support(h, budget, two_s)
    result = SpectrumProposal("prior_unresolved", costs=search.cost)
    try:
        if len(initial) > budget.internal or len(request.reference or ()) > budget.internal:
            raise Exhausted("initial_support")
        starts = sorted(set(initial) | set(request.reference or ()))
        if not starts or len(starts) > budget.internal:
            raise Exhausted("initial_support")
        h.space.check(tensor(starts))
        groups = sorted(set(map(group, starts)))
        search.append(search.explicit_basis(groups, budget.columns))
        if not set(groups) <= search.explicit:
            raise Exhausted("seed_columns")
        fixed = previous = previous_levels = None
        for iteration in range(budget.rounds + 1):
            levels, y, hy = search.levels()
            k = _choose(request, levels, y, search)
            if not 0 < k < len(levels) - 1:
                raise Exhausted("insufficient_protection")
            if fixed is None:
                fixed = y[:, k : k + 1]
            g, upper = np.diff(levels[k - 1 : k + 2])
            sigma = np.linalg.norm(hy - y * levels, axis=0)
            drift = None
            overlap = None
            assignment = None
            if previous is not None and previous_levels is not None and k < len(previous_levels):
                drift = float(max(abs((levels[: k + 1] - previous_levels[: k + 1])[-2:])))
                assignment = match(np.pad(previous, ((0, len(y) - len(previous)), (0, 0))), y)
                overlap = float(min(assignment["scores"][i][i] for i in (k - 1, k)))
                assignment["matched_scores"] = [
                    assignment["scores"][i][j] for i, j in assignment["assignment"].items()
                ]
                assignment.pop("scores")
            anchor = compete(
                np.pad(fixed, ((0, len(y) - len(fixed)), (0, 0))),
                y,
                np.ones(len(levels), bool),
                ordinal=k,
            )
            mid = float(levels[k] - g / 2)
            distance = min(g / 2, max(upper / 2, 2 * sigma[k]))
            interval = (
                None
                if drift is None
                else Guard(
                    float(levels[k - 1]), float(levels[k] - drift), max(0.05 * g, 1e-8)
                ).interval()
            )
            passed = bool(
                min(g, upper) > 1e-8
                and drift is not None
                and drift <= 0.2 * g
                and overlap is not None
                and overlap >= 0.90
            )
            search.check()
            row = dict(
                iteration=iteration,
                k=k,
                columns=len(levels),
                levels=levels.tolist(),
                sigma=sigma.tolist(),
                drift=drift,
                overlap=overlap,
                assignment=assignment,
                anchor=asdict(anchor),
                mid=mid,
                quarter=float(levels[k - 1] + 0.25 * g),
                guarded=float(levels[k] - distance),
                distance_conflict=bool(distance < 2 * sigma[k]),
                interval=interval,
                passed=passed,
                seconds=search.cost["seconds"],
            )
            result.history.append(row)
            result.root = k
            result.vectors = y
            result.configurations = tuple(search.rows)
            if (early and passed) or iteration == budget.rounds or len(levels) == budget.columns:
                if passed or (not early and min(g, upper) > 1e-8):
                    result.evidence = "empirical" if passed else "fixed_depth_diagnostic"
                    result.status = "ready"
                    result.omega = mid
                break
            previous, previous_levels = y, levels
            room = budget.columns - len(levels)
            if not room:
                raise Exhausted("columns")
            expansion = "pair" if method == "sci_pair" and iteration else method
            search.expand(expansion, k, levels, y, hy, room)
    except Exhausted as exc:
        result.status = str(exc)
    search.cost["seconds"] = perf_counter() - search.start
    search.cost["support_sha"] = hashlib.sha256(b"".join(result.configurations)).hexdigest()
    return result
