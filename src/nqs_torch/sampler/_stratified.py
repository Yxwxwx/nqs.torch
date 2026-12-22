"""Finite population quadrature for shared physical rows, including amplitude nodes."""

from bisect import bisect_right
from dataclasses import dataclass
from hashlib import sha256
from math import comb
from operator import index
from random import Random

import numpy as np
import torch

from nqs_torch._precision.failure import before_collective, coordination_scope
from nqs_torch.distributed import SampleParallel

from ._multistate import MeasureBatch


def _subset(size, count, rng):
    """Floyd sampling uses O(count) memory even for a large implicit complement."""
    selected = set()
    for last in range(size - count, size):
        i = rng.randrange(last + 1)
        selected.add(last if i in selected else i)
    return sorted(selected)


@dataclass(frozen=True)
class StratifiedMeasure:
    """One global sample without replacement, partitioned after drawing.

    The deterministic core and each stratum use sector indices. Layers are
    disjoint in priority order. Remaining indices form an implicit uniform tail.
    We store log inclusion probabilities in MeasureBatch, hence a physical sum
    divides by each probability exactly once.
    """

    dimension: int
    core: tuple[int, ...]
    layers: tuple[tuple[tuple[int, ...], int], ...]
    n_samples: int
    mode = "stratified"

    def __post_init__(self):
        size = index(self.dimension)
        if not self.core or not len(self.core) <= index(self.n_samples) < size:
            raise ValueError("a stochastic panel requires a core and fewer rows than the sector")
        used = set(map(index, self.core))
        if len(used) != len(self.core):
            raise ValueError("duplicate core row")
        strata = []
        free = self.n_samples - len(used)
        for rows, quota in self.layers:
            if index(quota) < 0:
                raise ValueError("negative stratum quota")
            members = tuple(sorted(set(map(index, rows)) - used))
            if members and (members[0] < 0 or members[-1] >= size):
                raise ValueError("invalid sector index")
            if len(members) < 2 or not quota:
                continue
            count = min(quota, 2 * len(members) // 3)
            strata.append((members, count))
            used.update(members)
            free -= count
        if min(used) < 0 or max(used) >= size:
            raise ValueError("invalid sector index")
        tail = size - len(used)
        if free < int(tail > 0):
            raise ValueError("panel would omit a nonempty stratum")
        object.__setattr__(self, "core", tuple(sorted(self.core)))
        object.__setattr__(self, "layers", tuple(strata))

    @property
    def allocation(self):
        groups = [(len(self.core), len(self.core)), *((len(x), n) for x, n in self.layers)]
        tail = self.dimension - sum(d for d, _ in groups)
        return (*groups, (tail, min(tail, self.n_samples - sum(n for _, n in groups))))

    def checkpoint_metadata(self):
        return {
            "mode": self.mode,
            "allocation": self.allocation,
            "sha256": sha256(repr(self).encode()).hexdigest(),
        }

    def indices(self, seed):
        rng = Random(index(seed))
        ids = list(self.core)
        weights = [1.0] * len(ids)
        used = ids.copy()
        for group, n in self.layers:
            ids.extend(group[i] for i in _subset(len(group), n, rng))
            weights.extend([len(group) / n] * n)
            used.extend(group)
        size, n = self.allocation[-1]
        if n:
            gaps = [x - i for i, x in enumerate(sorted(used))]
            ids.extend(i + bisect_right(gaps, i) for i in _subset(size, n, rng))
            weights.extend([size / n] * n)
        return ids, weights

    def draw(self, space, seed, *, device: str | torch.device = "cpu", parallel=SampleParallel()):
        """Replay a global panel from one stream key, unpacking only the local slice."""
        if space.index.dimension != self.dimension:
            raise ValueError("wrong physical sector dimension")
        ids, weights = self.indices(seed)
        start, count = parallel.partition(len(ids))
        sl = slice(start, start + count)
        ranks = torch.tensor(ids[sl], device=device, dtype=torch.int64)
        x = space.index.unrank(ranks)
        w = torch.tensor(weights[sl], device=device, dtype=torch.float64)
        return MeasureBatch(
            x, -w.log(), guide_identity=self.mode, n_draws_local=count, n_draws_global=len(ids)
        )

    def sample_measure(
        self, space, target_components, *, n_samples, generator, state, parallel, chunk_size
    ):
        device = generator.device

        def key():
            if n_samples != parallel.partition(self.n_samples)[1]:
                raise ValueError("inconsistent global panel size")
            return int(
                torch.empty((), device=device, dtype=torch.int64).random_(generator=generator)
            )

        with coordination_scope(parallel, device):
            seed = parallel.broadcast_object(before_collective(key))
            batch = before_collective(self.draw, space, seed, device=device, parallel=parallel)
        return batch, None


def _apportion_rank_quotas(
    ranks: tuple[int, ...], shares: tuple[float, ...], total: int
) -> tuple[int, ...]:
    """Allocate ``total`` draws across nonempty ranks with >=1 draw per rank."""
    n = len(ranks)
    if total < n:
        raise ValueError(f"n_outer={total} must be at least the number of nonempty ranks ({n})")
    raw_shares = np.asarray(shares[:n], dtype=np.float64)
    if len(raw_shares) < n:
        pad = np.full(n - len(raw_shares), raw_shares[-1] if len(raw_shares) else 1.0)
        raw_shares = np.concatenate((raw_shares, pad))
    if np.any(raw_shares < 0) or float(raw_shares.sum()) <= 0.0:
        raise ValueError("rank_shares must be nonnegative with positive sum")
    probs = raw_shares / float(raw_shares.sum())
    remaining = total - n
    exact = probs * remaining
    floors = np.floor(exact).astype(np.int64)
    leftover = int(remaining - int(floors.sum()))
    if leftover > 0:
        order = np.argsort(-(exact - floors), kind="stable")
        floors[order[:leftover]] += 1
    return tuple(int(1 + v) for v in floors.tolist())


def _sample_rank_uniform_rows(
    rhf_np: np.ndarray,
    occ_a: np.ndarray,
    vac_a: np.ndarray,
    occ_b: np.ndarray,
    vac_b: np.ndarray,
    pairs: tuple[tuple[int, int, int], ...],
    count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw ``count`` i.i.d. uniform determinants of a fixed excitation rank in O(count * L)."""
    n_sites = len(rhf_np)
    out = np.broadcast_to(rhf_np, (count, n_sites)).copy()
    if count == 0:
        return out
    counts_ij = np.array([c for _, _, c in pairs], dtype=np.float64)
    probs_ij = counts_ij / float(counts_ij.sum())
    chosen_pair = rng.choice(len(pairs), size=count, p=probs_ij)
    for pidx, (i_exc, j_exc, _) in enumerate(pairs):
        rows_idx = np.flatnonzero(chosen_pair == pidx)
        if len(rows_idx) == 0:
            continue
        for r in rows_idx:
            if i_exc > 0:
                h_a = rng.choice(occ_a, size=i_exc, replace=False)
                p_a = rng.choice(vac_a, size=i_exc, replace=False)
                out[r, h_a] ^= 1
                out[r, p_a] ^= 1
            if j_exc > 0:
                h_b = rng.choice(occ_b, size=j_exc, replace=False)
                p_b = rng.choice(vac_b, size=j_exc, replace=False)
                out[r, h_b] ^= 2
                out[r, p_b] ^= 2
    return out


@dataclass(frozen=True)
class ExcitationRankMeasure:
    """Non-enumerative Hansen-Hurwitz excitation-rank stratified sampler with mixture importance.

    Samples with replacement inside each nonempty excitation rank ``d >= rank_start`` using exact
    combinatorial counts ``N_d`` without ever enumerating the full Hilbert space.

    Supports both:
      - Phase 1 2-component mixture: ``uniform_floor / N_d + (1 - uniform_floor) * p_anchor_d(x)``
      - Phase 2 4-component mixture:
        ``eps_d / N_d + beta_d * p_anchor_d(x) + gamma_d * p_source_d(x) + delta_d * p_lag_d(x)``
        where any empty component table on rank ``d`` has its share redistributed while preserving
        ``eps_d >= uniform_floor > 0``.

    For multi-reference cores (``zero_core_in_random_ranks=True`` or ``rank_start < 2``):
      - Ranks completely contained in ``core_rows`` are skipped from random sampling.
      - Any random draw that hits ``core_rows`` is NOT rejected or resampled; its random estimator
        weight is set to 0 (``log_measure = +inf``) so deterministic core rows (added once when
        ``include_core=True``) are never double-counted and external rows in low ranks (d=0, 1)
        retain exact full-support unbiasedness.
    """

    rhf_row: tuple[int, ...]
    n_outer: int
    core_rows: torch.Tensor | None = None
    include_core: bool = False
    rank_start: int = 2
    rank_shares: tuple[float, ...] = (0.36, 0.32, 0.13, 0.08, 0.05, 0.04, 0.02)
    uniform_floor: float = 0.2
    anchor_tables: tuple[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor], ...] = ()
    source_tables: tuple[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor], ...] = ()
    lagged_tables: tuple[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor], ...] = ()
    mixture_weights: tuple[float, float, float, float] | None = None
    zero_core_in_random_ranks: bool = False
    mode: str = "excitation_rank_hh"

    def __post_init__(self) -> None:
        rhf = tuple(int(v) for v in self.rhf_row)
        if not rhf or any(v not in (0, 1, 2, 3) for v in rhf):
            raise ValueError("rhf_row must contain spatial occupation codes in {0, 1, 2, 3}")
        n_outer_i = index(self.n_outer)
        if n_outer_i <= 0:
            raise ValueError("n_outer must be positive")
        r_start = index(self.rank_start)
        if r_start < 0:
            raise ValueError("rank_start must be >= 0")
        u_floor = float(self.uniform_floor)
        if not (0.0 < u_floor <= 1.0):
            raise ValueError("uniform_floor must lie in (0, 1]")
        if self.include_core and (self.core_rows is None or len(self.core_rows) == 0):
            raise ValueError("include_core=True requires nonempty core_rows")

        zero_core = bool(
            self.zero_core_in_random_ranks or (r_start < 2 and self.core_rows is not None)
        )
        core_np = (
            None
            if self.core_rows is None
            else np.ascontiguousarray(self.core_rows.detach().cpu().numpy(), dtype=np.int64)
        )
        # Count how many core rows live at each excitation rank relative to rhf_row.
        core_rank_counts: dict[int, int] = {}
        core_row_bytes: set[bytes] = set()
        if core_np is not None and len(core_np) > 0:
            rhf_arr = np.asarray(rhf, dtype=np.int64)
            da_c = ((core_np & 1) != (rhf_arr[None, :] & 1)).sum(axis=1) // 2
            db_c = (((core_np >> 1) & 1) != ((rhf_arr[None, :] >> 1) & 1)).sum(axis=1) // 2
            d_c = da_c + db_c
            vals_d, cnts_d = np.unique(d_c, return_counts=True)
            core_rank_counts = {int(v): int(c) for v, c in zip(vals_d, cnts_d, strict=True)}
            if zero_core:
                core_row_bytes = {row.tobytes() for row in core_np}

        n_sites = len(rhf)
        na = sum(1 for v in rhf if (v & 1) != 0)
        nb = sum(1 for v in rhf if (v & 2) != 0)
        max_a = min(na, n_sites - na)
        max_b = min(nb, n_sites - nb)
        max_rank = max_a + max_b

        rank_pairs: list[tuple[int, int, tuple[tuple[int, int, int], ...]]] = []
        for d in range(r_start, max_rank + 1):
            pairs = []
            nd = 0
            for i_exc in range(max(0, d - max_b), min(d, max_a) + 1):
                j_exc = d - i_exc
                cnt = (
                    comb(na, i_exc)
                    * comb(n_sites - na, i_exc)
                    * comb(nb, j_exc)
                    * comb(n_sites - nb, j_exc)
                )
                if cnt > 0:
                    pairs.append((i_exc, j_exc, cnt))
                    nd += cnt
            if nd > 0:
                # Skip ranks that are 100% covered by deterministic core_rows when zero_core is active.
                if zero_core and core_rank_counts.get(d, 0) >= nd:
                    continue
                rank_pairs.append((d, nd, tuple(pairs)))
        if not rank_pairs:
            raise ValueError("no nonempty exterior excitation ranks at or above rank_start")

        ranks_t = tuple(d for d, _, _ in rank_pairs)
        quotas = _apportion_rank_quotas(
            ranks_t, tuple(float(s) for s in self.rank_shares), n_outer_i
        )

        if self.mixture_weights is not None:
            mw = tuple(float(v) for v in self.mixture_weights)
            if (
                len(mw) != 4
                or any(v < 0.0 or not np.isfinite(v) for v in mw)
                or abs(sum(mw) - 1.0) > 1e-9
            ):
                raise ValueError("mixture_weights must be 4 nonnegative floats summing to 1.0")
            if mw[0] < u_floor - 1e-12:
                raise ValueError(f"mixture_weights[0]={mw[0]} must be >= uniform_floor={u_floor}")
        else:
            mw = (u_floor, 1.0 - u_floor, 0.0, 0.0)

        def _normalize_tables(
            raw_tables: tuple[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor], ...],
        ) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
            out_map: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
            for d_tab, keys_t, rows_t, probs_t in raw_tables:
                d_i = index(d_tab)
                if d_i not in ranks_t:
                    continue
                k_np = np.ascontiguousarray(keys_t.detach().cpu().numpy(), dtype=np.int64)
                r_np = np.ascontiguousarray(rows_t.detach().cpu().numpy(), dtype=np.int64)
                p_np = np.ascontiguousarray(probs_t.detach().cpu().numpy(), dtype=np.float64)
                if len(k_np) == 0:
                    continue
                if len(k_np) != len(r_np) or len(k_np) != len(p_np):
                    raise ValueError("mixture table length mismatch")
                if np.any(p_np < 0) or not np.isfinite(p_np).all() or float(p_np.sum()) <= 0.0:
                    raise ValueError(
                        "mixture table probabilities must be finite nonnegative with positive sum"
                    )
                order = np.argsort(k_np)
                k_np = k_np[order]
                r_np = r_np[order]
                p_np = p_np[order] / float(p_np.sum())
                cdf = np.cumsum(p_np)
                cdf[-1] = 1.0
                out_map[d_i] = (k_np, r_np, p_np, cdf)
            return out_map

        anc_map = _normalize_tables(self.anchor_tables)
        src_map = _normalize_tables(self.source_tables)
        lag_map = _normalize_tables(self.lagged_tables)

        object.__setattr__(self, "rhf_row", rhf)
        object.__setattr__(self, "n_outer", n_outer_i)
        object.__setattr__(self, "rank_start", r_start)
        object.__setattr__(self, "uniform_floor", u_floor)
        object.__setattr__(self, "zero_core_in_random_ranks", zero_core)
        object.__setattr__(self, "_rank_specs", tuple(rank_pairs))
        object.__setattr__(self, "_quotas", quotas)
        object.__setattr__(self, "_mixture_weights", mw)
        object.__setattr__(self, "_anchor_map", anc_map)
        object.__setattr__(self, "_source_map", src_map)
        object.__setattr__(self, "_lagged_map", lag_map)
        object.__setattr__(self, "_core_np", core_np)
        object.__setattr__(self, "_core_row_bytes", core_row_bytes)

    @property
    def n_samples(self) -> int:
        n_core = len(self._core_np) if (self.include_core and self._core_np is not None) else 0
        return n_core + self.n_outer

    @property
    def allocation(self) -> tuple[tuple[int, int, int], ...]:
        """Tuple of ``(rank_d, N_d, quota_b_d)`` for all nonempty outer ranks."""
        return tuple(
            (d, nd, q) for (d, nd, _), q in zip(self._rank_specs, self._quotas, strict=True)
        )

    def checkpoint_metadata(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "rhf_row": list(self.rhf_row),
            "n_outer": self.n_outer,
            "include_core": self.include_core,
            "rank_start": self.rank_start,
            "uniform_floor": self.uniform_floor,
            "mixture_weights": list(self._mixture_weights),
            "zero_core_in_random_ranks": self.zero_core_in_random_ranks,
            "allocation": [list(t) for t in self.allocation],
            "anchor_ranks": sorted(self._anchor_map.keys()),
            "source_ranks": sorted(self._source_map.keys()),
            "lagged_ranks": sorted(self._lagged_map.keys()),
        }

    def draw_with_metadata(
        self,
        space,
        seed: int,
        *,
        device: str | torch.device = "cpu",
        parallel: SampleParallel = SampleParallel(),
    ) -> tuple[MeasureBatch, dict[str, object]]:
        """Draw one global panel and return ``(MeasureBatch, metadata)``."""
        if parallel.size != 1:
            raise NotImplementedError(
                "ExcitationRankMeasure currently supports single-rank execution"
            )
        rhf_np = np.asarray(self.rhf_row, dtype=np.int64)
        occ_a = np.flatnonzero((rhf_np & 1) != 0)
        vac_a = np.flatnonzero((rhf_np & 1) == 0)
        occ_b = np.flatnonzero((rhf_np & 2) != 0)
        vac_b = np.flatnonzero((rhf_np & 2) == 0)

        rng = np.random.default_rng(int(seed) & ((1 << 64) - 1))
        rows_parts: list[np.ndarray] = []
        log_m_parts: list[np.ndarray] = []
        prop_parts: list[np.ndarray] = []
        rank_parts: list[np.ndarray] = []
        branch_parts: list[np.ndarray] = []

        if self.include_core and self._core_np is not None:
            nc = len(self._core_np)
            rows_parts.append(self._core_np)
            log_m_parts.append(np.zeros(nc, dtype=np.float64))
            prop_parts.append(np.zeros(nc, dtype=np.float64))
            rank_parts.append(np.full(nc, -1, dtype=np.int64))
            branch_parts.append(np.zeros(nc, dtype=np.int8))

        mw_eps, mw_anc, mw_src, mw_lag = self._mixture_weights
        n_random_core_hits = 0

        for (d, nd, pairs), bd in zip(self._rank_specs, self._quotas, strict=True):
            anc = self._anchor_map.get(d)
            src = self._source_map.get(d)
            lag = self._lagged_map.get(d)
            # Active component weights on rank d (redistribute empty tables proportionally while keeping eps >= uniform_floor).
            raw_w = [
                mw_eps,
                mw_anc if anc is not None else 0.0,
                mw_src if src is not None else 0.0,
                mw_lag if lag is not None else 0.0,
            ]
            active_non_u = raw_w[1] + raw_w[2] + raw_w[3]
            if active_non_u <= 0.0:
                w_u, w_a, w_s, w_l = 1.0, 0.0, 0.0, 0.0
            else:
                rem = 1.0 - mw_eps
                w_u = mw_eps
                w_a = rem * raw_w[1] / active_non_u
                w_s = rem * raw_w[2] / active_non_u
                w_l = rem * raw_w[3] / active_non_u

            if w_a == 0.0 and w_s == 0.0 and w_l == 0.0:
                r_d = _sample_rank_uniform_rows(rhf_np, occ_a, vac_a, occ_b, vac_b, pairs, bd, rng)
                q_d = np.full(bd, 1.0 / float(nd), dtype=np.float64)
                br = np.ones(bd, dtype=np.int8)
            else:
                u_draw = rng.random(bd)
                c1 = w_u
                c2 = c1 + w_a
                c3 = c2 + w_s
                br = np.empty(bd, dtype=np.int8)
                sel_u = u_draw < c1
                sel_a = (~sel_u) & (u_draw < c2)
                sel_s = (~sel_u) & (~sel_a) & (u_draw < c3)
                sel_l = (~sel_u) & (~sel_a) & (~sel_s)
                br[sel_u] = 1
                br[sel_a] = 2
                br[sel_s] = 3
                br[sel_l] = 4

                r_d = np.empty((bd, len(rhf_np)), dtype=np.int64)
                n_u = int(sel_u.sum())
                if n_u > 0:
                    r_d[sel_u] = _sample_rank_uniform_rows(
                        rhf_np, occ_a, vac_a, occ_b, vac_b, pairs, n_u, rng
                    )
                for sel_m, tab in ((sel_a, anc), (sel_s, src), (sel_l, lag)):
                    cnt = int(sel_m.sum())
                    if cnt > 0:
                        assert tab is not None
                        _, r_tab, _, cdf_tab = tab
                        idx_t = np.searchsorted(cdf_tab, rng.random(cnt), side="right")
                        idx_t = np.minimum(idx_t, len(r_tab) - 1)
                        r_d[sel_m] = r_tab[idx_t]

                # Exact total mixture probability q_d(x) across ALL active components for EVERY drawn row.
                drawn_keys = space.index.rank(torch.from_numpy(r_d)).numpy()
                q_d = np.full(bd, w_u / float(nd), dtype=np.float64)
                for w_comp, tab in ((w_a, anc), (w_s, src), (w_l, lag)):
                    if w_comp > 0.0 and tab is not None:
                        k_tab, _, p_tab, _ = tab
                        pos = np.searchsorted(k_tab, drawn_keys)
                        clamped = np.minimum(pos, len(k_tab) - 1)
                        hit = (pos < len(k_tab)) & (k_tab[clamped] == drawn_keys)
                        if np.any(hit):
                            q_d[hit] += w_comp * p_tab[clamped[hit]]

            log_m_d = np.log(float(bd) * q_d)
            if self.zero_core_in_random_ranks and self._core_row_bytes:
                is_core_d = np.fromiter(
                    (row.tobytes() in self._core_row_bytes for row in r_d),
                    dtype=bool,
                    count=bd,
                )
                if np.any(is_core_d):
                    n_random_core_hits += int(is_core_d.sum())
                    # Zero weight (exp(-inf) == 0.0) without rejecting/resampling the draw!
                    log_m_d[is_core_d] = np.inf

            rows_parts.append(r_d)
            log_m_parts.append(log_m_d)
            prop_parts.append(np.log(q_d))
            rank_parts.append(np.full(bd, d, dtype=np.int64))
            branch_parts.append(br)

        all_rows = np.concatenate(rows_parts, axis=0)
        all_log_m = np.concatenate(log_m_parts, axis=0)
        all_prop = np.concatenate(prop_parts, axis=0)
        all_ranks = np.concatenate(rank_parts, axis=0)
        all_branches = np.concatenate(branch_parts, axis=0)

        dev = torch.device(device)
        batch = MeasureBatch(
            torch.from_numpy(all_rows).to(device=dev, dtype=torch.int64),
            torch.from_numpy(all_log_m).to(device=dev, dtype=torch.float64),
            proposal_log_prob=torch.from_numpy(all_prop).to(device=dev, dtype=torch.float64),
            guide_identity=self.mode,
            n_draws_local=len(all_rows),
            n_draws_global=len(all_rows),
        )
        meta = {
            "ranks": all_ranks,
            "branches": all_branches,
            "n_core": len(self._core_np)
            if (self.include_core and self._core_np is not None)
            else 0,
            "n_outer": self.n_outer,
            "n_unique_rows": int(len(np.unique(all_rows, axis=0))),
            "n_random_core_hits": n_random_core_hits,
        }
        return batch, meta

    def draw(
        self,
        space,
        seed: int,
        *,
        device: str | torch.device = "cpu",
        parallel: SampleParallel = SampleParallel(),
    ) -> MeasureBatch:
        batch, _ = self.draw_with_metadata(space, seed, device=device, parallel=parallel)
        return batch

    def sample_measure(
        self, space, target_components, *, n_samples, generator, state, parallel, chunk_size
    ):
        device = generator.device

        def key():
            if n_samples != self.n_samples:
                raise ValueError(
                    f"ExcitationRankMeasure expected n_samples={self.n_samples}, got {n_samples}"
                )
            return int(
                torch.empty((), device=device, dtype=torch.int64).random_(generator=generator)
            )

        with coordination_scope(parallel, device):
            seed = parallel.broadcast_object(before_collective(key))
            batch = before_collective(self.draw, space, seed, device=device, parallel=parallel)
        return batch, None


class LaggedResidualTable:
    """Bounded, versioned per-rank importance table updated ONLY from committed past panels.

    Maintains a capped number of external configurations per excitation rank scored by
    exponentially decayed residual energy ``score(x)``. Updating strictly after a step commits
    guarantees that the sampling distribution ``q_d`` is independent of the current step's panel.
    """

    def __init__(
        self,
        rhf_row: tuple[int, ...],
        *,
        max_entries_per_rank: int = 8192,
        decay: float = 0.85,
        ranks: tuple[int, ...] = (2, 3, 4),
    ) -> None:
        self.rhf_row = tuple(int(v) for v in rhf_row)
        self.max_entries_per_rank = max(1, index(max_entries_per_rank))
        self.decay = float(decay)
        if not (0.0 < self.decay <= 1.0):
            raise ValueError("decay must lie in (0, 1]")
        self.ranks = tuple(int(r) for r in ranks)
        self.version = 0
        # rank -> {key: (row_np, score)}
        self._entries: dict[int, dict[int, tuple[np.ndarray, float]]] = {r: {} for r in self.ranks}

    def update(
        self,
        space,
        rows: torch.Tensor,
        scores: torch.Tensor,
        *,
        outside_mask: torch.Tensor | None = None,
    ) -> int:
        """Ingest committed external (rows, nonnegative scores) and increment version."""
        if len(rows) == 0:
            self.version += 1
            return self.version
        r_np = rows.detach().cpu().numpy().astype(np.int64, copy=False)
        s_np = scores.detach().cpu().numpy().astype(np.float64, copy=False).reshape(-1)
        if outside_mask is not None:
            keep = outside_mask.detach().cpu().numpy().astype(bool, copy=False).reshape(-1)
        else:
            keep = np.ones(len(r_np), dtype=bool)
        keep &= np.isfinite(s_np) & (s_np > 0.0)
        if not np.any(keep):
            self.version += 1
            return self.version

        r_np = r_np[keep]
        s_np = s_np[keep]
        keys_np = space.index.rank(torch.from_numpy(r_np)).numpy()
        rhf_arr = np.asarray(self.rhf_row, dtype=np.int64)
        da = ((r_np & 1) != (rhf_arr[None, :] & 1)).sum(axis=1) // 2
        db = (((r_np >> 1) & 1) != ((rhf_arr[None, :] >> 1) & 1)).sum(axis=1) // 2
        exc = da + db

        # Decay existing scores.
        for d in self.ranks:
            bucket = self._entries[d]
            if bucket:
                for k_old in list(bucket.keys()):
                    row_old, sc_old = bucket[k_old]
                    bucket[k_old] = (row_old, sc_old * self.decay)

        # Accumulate new scores (average/max per key in this panel; sum for repeated hits).
        for row_i, key_i, sc_i, d_i in zip(r_np, keys_np, s_np, exc, strict=True):
            d_int = int(d_i)
            if d_int not in self._entries:
                continue
            bucket = self._entries[d_int]
            k_int = int(key_i)
            prev = bucket.get(k_int)
            if prev is None:
                bucket[k_int] = (row_i.copy(), float(sc_i))
            else:
                bucket[k_int] = (prev[0], prev[1] + float(sc_i))

        # Prune each rank deterministically to max_entries_per_rank by (-score, key).
        for d in self.ranks:
            bucket = self._entries[d]
            if len(bucket) > self.max_entries_per_rank:
                top_keys = sorted(bucket.keys(), key=lambda k: (-bucket[k][1], k))[
                    : self.max_entries_per_rank
                ]
                self._entries[d] = {k: bucket[k] for k in top_keys}

        self.version += 1
        return self.version

    def build_tables(self) -> tuple[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor], ...]:
        """Export normalized ``(rank_d, keys_d, rows_d, probs_d)`` tuples for ExcitationRankMeasure."""
        out = []
        for d in self.ranks:
            bucket = self._entries[d]
            if not bucket:
                continue
            keys_sorted = sorted(bucket.keys())
            rows_np = np.stack([bucket[k][0] for k in keys_sorted], axis=0)
            sc_np = np.array([bucket[k][1] for k in keys_sorted], dtype=np.float64)
            tot = float(sc_np.sum())
            if tot <= 0.0 or not np.isfinite(tot):
                continue
            out.append(
                (
                    d,
                    torch.tensor(keys_sorted, dtype=torch.int64),
                    torch.from_numpy(rows_np),
                    torch.from_numpy(sc_np / tot),
                )
            )
        return tuple(out)

    def state_dict(self) -> dict[str, object]:
        return {
            "rhf_row": list(self.rhf_row),
            "max_entries_per_rank": self.max_entries_per_rank,
            "decay": self.decay,
            "ranks": list(self.ranks),
            "version": self.version,
            "entries": {
                int(d): [
                    (int(k), row.tolist(), float(sc)) for k, (row, sc) in sorted(bucket.items())
                ]
                for d, bucket in self._entries.items()
            },
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        self.version = int(state["version"])  # type: ignore[arg-type]
        raw_entries = state["entries"]
        assert isinstance(raw_entries, dict)
        self._entries = {r: {} for r in self.ranks}
        for d_raw, items in raw_entries.items():
            d_int = int(d_raw)
            if d_int not in self._entries:
                continue
            self._entries[d_int] = {
                int(k): (np.asarray(row, dtype=np.int64), float(sc)) for k, row, sc in items
            }
