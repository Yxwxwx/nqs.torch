"""Unified post-processing Model-Space Refinement (MSR) for single- and multi-state NQS.

Supports:
  - Single-state ground-state refinement ``[T, f]`` (MCState, FullSumState, or nn.Module)
  - Multi-state refinement ``[T, F]`` and optional explicit-anchor ``[T, Z0, F]``
    (MultiState, StateCollection, SharedBackboneStates, or multi-column nn.Module)
  - Strict A (fit) / V (paired selection) / B (independent report) isolation with
    automatic fallback to the frozen bare-head baseline when no statistically resolvable
    improvement is demonstrated.
  - Zero side-effects on caller training state, parameters, optimizer, chains, or RNG.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import combinations
from math import comb
from pathlib import Path
from time import perf_counter
from typing import Any, Literal, Sequence

import numpy as np
import torch
from scipy.stats import t as student_t
from torch import nn

from nqs_torch._wavefunction import model_device
from nqs_torch.local_energy import apply_operator, apply_operator_pair
from nqs_torch.models._refinement import (
    RefinedWavefunction,
    _lookup_sorted_keys,
    _module_digest,
    _tensor_digest,
    evaluate_raw_columns,
    freeze_wavefunction_module,
)
from nqs_torch.models.multistate import _same_space

from ._spin import SpinSquaredOperator

RefinementStatus = Literal["accepted", "no_gain", "unresolved", "invalid"]


def _refinement_input(state, space, *, single=False):
    """Resolve a module or state wrapper without guessing from the class name."""
    bare = isinstance(state, nn.Module)
    model = state if bare else getattr(state, "model", None)
    if single and (hasattr(model, "n_states") or (not bare and hasattr(state, "states"))):
        raise ValueError("OneStepLanczos supports frozen single ground states only")
    if not isinstance(model, nn.Module):
        model = getattr(state, "states", None)
    if not isinstance(model, nn.Module):
        raise TypeError(f"unsupported state type for refinement: {type(state).__name__}")
    model_space = getattr(model, "space", None)
    if model_space is not None and not _same_space(space, model_space):
        raise ValueError("input state Hilbert Space does not match Hamiltonian Space")
    full = (
        not bare
        and callable(getattr(state, "rayleigh_data", None))
        and callable(getattr(state, "normalized_state", None))
    )
    return model, model_device(model), full


def _derive_seed(base: int, tag: str, i: int = 0, j: int = 0) -> int:
    d = sha256(f"nqs_msr|{base}|{tag}|{i}|{j}".encode("utf-8")).digest()
    return int.from_bytes(d[:8], "little") % (2**63 - 1)


def _make_gen(device: torch.device, seed: int) -> torch.Generator:
    g = torch.Generator(device=device)
    g.manual_seed(int(seed))
    return g


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _canonicalize_columns(mat: torch.Tensor) -> torch.Tensor:
    out = mat.clone()
    for c in range(out.shape[1]):
        v = out[:, c]
        idx = int(torch.argmax(v.abs()).item())
        val = v[idx]
        if float(val.abs().item()) == 0.0:
            continue
        if out.is_complex():
            out[:, c] = v * (val / val.abs()).conj()
        elif float(val.item()) < 0.0:
            out[:, c] = -v
    return out


@dataclass(frozen=True)
class SparseBasis:
    """Immutable sparse basis columns on a compact determinant support (e.g., CSF core T or anchor Z0)."""

    space: Any
    rows: torch.Tensor  # [Nc, L] int64, sorted by keys
    keys: torch.Tensor  # [Nc] int64, strictly ascending
    values: torch.Tensor  # [Nc, p] float64 or complex128
    two_s: int | None = None
    patterns: tuple[tuple[int, ...], ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_cols(self) -> int:
        return int(self.values.shape[1])

    @property
    def n_rows(self) -> int:
        return int(self.keys.shape[0])

    @property
    def dtype(self) -> torch.dtype:
        return self.values.dtype

    @property
    def device(self) -> torch.device:
        return self.values.device

    def to(self, device: str | torch.device) -> SparseBasis:
        dev = torch.device(device)
        if dev == self.device:
            return self
        return SparseBasis(
            space=self.space,
            rows=self.rows.to(dev),
            keys=self.keys.to(dev),
            values=self.values.to(dev),
            two_s=self.two_s,
            patterns=self.patterns,
            metadata=copy.deepcopy(self.metadata),
        )

    def digest(self) -> str:
        return sha256(
            f"{_tensor_digest(self.keys)}|{_tensor_digest(self.values)}".encode("utf-8")
        ).hexdigest()

    def lookup(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(B(x) [B, p], in_support [B])``."""
        dev = x.device
        n = len(x)
        if self.n_cols == 0 or self.n_rows == 0 or n == 0:
            return (
                torch.zeros((n, self.n_cols), dtype=self.dtype, device=dev),
                torch.zeros(n, dtype=torch.bool, device=dev),
            )
        q_keys = self.space.index.rank(x)
        found, pos = _lookup_sorted_keys(self.keys.to(dev), q_keys)
        out = torch.zeros((n, self.n_cols), dtype=self.dtype, device=dev)
        if bool(found.any()):
            out[found] = self.values.to(dev)[pos[found]]
        return out, found

    @classmethod
    def from_arrays(
        cls,
        space: Any,
        rows: torch.Tensor | np.ndarray,
        values: torch.Tensor | np.ndarray,
        *,
        orthonormalize: bool = False,
        two_s: int | None = None,
        metadata: dict[str, Any] | None = None,
        device: str | torch.device | None = None,
    ) -> SparseBasis:
        """Public constructor for arbitrary sparse reference or anchor columns."""
        rows_t = torch.as_tensor(rows, dtype=torch.int64)
        vals_t = torch.as_tensor(values)
        if vals_t.ndim == 1:
            vals_t = vals_t.unsqueeze(1)
        if rows_t.ndim != 2 or vals_t.ndim != 2 or len(rows_t) != len(vals_t):
            raise ValueError("rows [Nc, L] and values [Nc, p] must have matching leading dimension")
        dtype = torch.complex128 if vals_t.is_complex() else torch.float64
        dev = torch.device(device) if device is not None else rows_t.device
        rows_t = rows_t.to(device=dev, dtype=torch.int64)
        vals_t = vals_t.to(device=dev, dtype=dtype)
        keys = space.index.rank(rows_t)
        order = torch.argsort(keys)
        rows_s = rows_t[order]
        keys_s = keys[order]
        vals_s = vals_t[order]
        if len(keys_s) > 1 and bool((keys_s[1:] == keys_s[:-1]).any()):
            raise ValueError("SparseBasis rows must be unique")
        if orthonormalize and vals_s.shape[1] > 0:
            u, sv, _ = torch.linalg.svd(vals_s, full_matrices=False)
            if sv.numel() > 0 and float(sv[0].item()) > 0.0:
                keep = sv > (1e-12 * float(sv[0].item()))
                vals_s = _canonicalize_columns(u[:, keep].to(dtype))
            else:
                vals_s = torch.empty((len(rows_s), 0), dtype=dtype, device=dev)
        return cls(
            space=space,
            rows=rows_s,
            keys=keys_s,
            values=vals_s,
            two_s=two_s,
            metadata=copy.deepcopy(metadata or {}),
        )

    @classmethod
    def from_patterns(
        cls,
        space: Any,
        patterns: Sequence[Sequence[int]],
        *,
        two_s: int = 0,
        dtype: torch.dtype = torch.float64,
        device: str | torch.device = "cpu",
        spin_tol: float = 1e-10,
    ) -> SparseBasis:
        """Build spin-complete CSF columns ``T`` on the given spatial occupation patterns."""
        dev = torch.device(device)
        n_sites = len(space.dims)
        pat_tuples = tuple(tuple(int(v) for v in p) for p in patterns)
        if not pat_tuples:
            return cls(
                space=space,
                rows=torch.empty((0, n_sites), dtype=torch.int64, device=dev),
                keys=torch.empty(0, dtype=torch.int64, device=dev),
                values=torch.empty((0, 0), dtype=dtype, device=dev),
                two_s=two_s,
                patterns=(),
            )
        if len(set(pat_tuples)) != len(pat_tuples):
            raise ValueError("duplicate spatial occupation patterns in SparseBasis.from_patterns")

        spin_op = SpinSquaredOperator(space)
        target_s2 = 0.25 * float(two_s * (two_s + 2))
        row_blocks: list[torch.Tensor] = []
        key_blocks: list[torch.Tensor] = []
        csf_blocks: list[torch.Tensor] = []

        for pat in pat_tuples:
            if len(pat) != n_sites or any(v not in (0, 1, 2) for v in pat):
                raise ValueError(f"invalid spatial pattern {pat} for {n_sites} orbitals")
            unpaired = [i for i, v in enumerate(pat) if v == 1]
            nu = len(unpaired)
            if (nu + two_s) % 2 != 0:
                raise ValueError(f"pattern {pat} cannot couple to two_s={two_s}")
            na = (nu + two_s) // 2
            if not (0 <= na <= nu):
                raise ValueError(f"pattern {pat} has {nu} unpaired electrons < two_s={two_s}")
            base = [3 if v == 2 else 0 for v in pat]
            dets = []
            for a_sites in combinations(unpaired, na):
                r = base.copy()
                aset = set(a_sites)
                for site in unpaired:
                    r[site] = 1 if site in aset else 2
                dets.append(r)
            rows_b = torch.tensor(dets, dtype=torch.int64, device=dev)
            keys_b = space.index.rank(rows_b)
            ord_b = torch.argsort(keys_b)
            rows_b = rows_b[ord_b]
            keys_b = keys_b[ord_b]

            exp_rank = comb(nu, na) - comb(nu, na + 1)
            if exp_rank == 0:
                continue

            conn = spin_op.connections(rows_b)
            s2 = torch.diag(conn.diagonal.to(torch.float64))
            if len(conn.values) > 0:
                dk = space.index.rank(conn.states)
                found, pos = _lookup_sorted_keys(keys_b, dk)
                if not bool(found.all()):
                    raise RuntimeError("S^2 connection escaped its spatial pattern")
                bra = torch.arange(len(rows_b), device=dev, dtype=torch.int64).repeat_interleave(
                    conn.row_offsets.diff(), output_size=len(conn.values)
                )
                s2.index_put_((bra, pos), conn.values.to(torch.float64), accumulate=True)
            s2 = 0.5 * (s2 + s2.T)
            ev, ec = torch.linalg.eigh(s2)
            sel = (ev - target_s2).abs() < spin_tol
            if int(sel.sum().item()) != exp_rank:
                raise RuntimeError(f"CSF rank mismatch for pattern {pat}")
            csf_b = _canonicalize_columns(ec[:, sel].to(dtype))
            row_blocks.append(rows_b)
            key_blocks.append(keys_b)
            csf_blocks.append(csf_b)

        all_rows = torch.cat(row_blocks, dim=0)
        all_keys = torch.cat(key_blocks, dim=0)
        p_tot = sum(int(c.shape[1]) for c in csf_blocks)
        vals = torch.zeros((len(all_rows), p_tot), dtype=dtype, device=dev)
        ro = co = 0
        for rb, cb in zip(row_blocks, csf_blocks, strict=True):
            nr, nc = cb.shape
            vals[ro : ro + nr, co : co + nc] = cb
            ro += nr
            co += nc
        order = torch.argsort(all_keys)
        return cls(
            space=space,
            rows=all_rows[order],
            keys=all_keys[order],
            values=vals[order],
            two_s=two_s,
            patterns=pat_tuples,
        )


class _DefensiveFermionPrior:
    """Normalized, sampleable, exact-PMF prior ``pi(x)`` on fixed-(n_alpha, n_beta) or generic spaces."""

    def __init__(
        self,
        space: Any,
        *,
        core_rows: torch.Tensor | None,
        core_keys: torch.Tensor | None,
        ref_row: torch.Tensor | None,
        device: torch.device,
    ) -> None:
        self.space = space
        self.device = device
        self.core_rows = (
            core_rows.to(device=device, dtype=torch.int64)
            if (core_rows is not None and len(core_rows) > 0)
            else None
        )
        self.core_keys = (
            core_keys.to(device=device, dtype=torch.int64)
            if (core_keys is not None and len(core_keys) > 0)
            else None
        )
        bits, ne, two_sz = getattr(space, "fermion_layout", (0, None, None))
        self.is_fermion = bool(bits == 2 and ne is not None and two_sz is not None)
        self.n_sites = len(space.dims)
        if self.is_fermion:
            assert ne is not None and two_sz is not None
            self.n_alpha = int((ne + two_sz) // 2)
            self.n_beta = int((ne - two_sz) // 2)
            self.sector_dim = comb(self.n_sites, self.n_alpha) * comb(self.n_sites, self.n_beta)
            if ref_row is None:
                if self.core_rows is not None:
                    ref_row = self.core_rows[0]
                else:
                    r = [0] * self.n_sites
                    for i in range(self.n_alpha):
                        r[i] |= 1
                    for i in range(self.n_beta):
                        r[i] |= 2
                    ref_row = torch.tensor(r, dtype=torch.int64, device=device)
            self.ref_row = ref_row.to(device=device, dtype=torch.int64).reshape(self.n_sites)
            self.ref_a = (self.ref_row & 1).to(torch.bool)
            self.ref_b = ((self.ref_row >> 1) & 1).to(torch.bool)
            self.k_max_a = min(self.n_alpha, self.n_sites - self.n_alpha)
            self.k_max_b = min(self.n_beta, self.n_sites - self.n_beta)
            pa = torch.tensor(
                [0.5**k for k in range(self.k_max_a + 1)], dtype=torch.float64, device=device
            )
            pa = pa / pa.sum()
            pb = torch.tensor(
                [0.5**k for k in range(self.k_max_b + 1)], dtype=torch.float64, device=device
            )
            pb = pb / pb.sum()
            self.p_ka, self.p_kb = pa, pb
            self.pmf_ka = torch.tensor(
                [
                    float(pa[k].item())
                    / float(comb(self.n_alpha, k) * comb(self.n_sites - self.n_alpha, k))
                    for k in range(self.k_max_a + 1)
                ],
                dtype=torch.float64,
                device=device,
            )
            self.pmf_kb = torch.tensor(
                [
                    float(pb[k].item())
                    / float(comb(self.n_beta, k) * comb(self.n_sites - self.n_beta, k))
                    for k in range(self.k_max_b + 1)
                ],
                dtype=torch.float64,
                device=device,
            )
            self._occ_a = torch.nonzero(self.ref_a, as_tuple=False).reshape(-1)
            self._vir_a = torch.nonzero(~self.ref_a, as_tuple=False).reshape(-1)
            self._occ_b = torch.nonzero(self.ref_b, as_tuple=False).reshape(-1)
            self._vir_b = torch.nonzero(~self.ref_b, as_tuple=False).reshape(-1)
            w_c = 0.20 if self.core_rows is not None else 0.0
            w_g = 0.79
            w_u = 0.01
            tot = w_c + w_g + w_u
            self.w_core, self.w_geom, self.w_unif = w_c / tot, w_g / tot, w_u / tot
        else:
            self.sector_dim = int(space.index.dimension)
            w_c = 0.25 if self.core_rows is not None else 0.0
            w_u = 1.0 - w_c
            self.w_core, self.w_geom, self.w_unif = w_c, 0.0, w_u

    @torch.no_grad()
    def prob(self, x: torch.Tensor) -> torch.Tensor:
        dev = x.device
        n = len(x)
        if n == 0:
            return torch.empty(0, dtype=torch.float64, device=dev)
        out = torch.full(
            (n,), self.w_unif / float(self.sector_dim), dtype=torch.float64, device=dev
        )
        if self.w_core > 0.0 and self.core_keys is not None:
            found, _ = _lookup_sorted_keys(self.core_keys.to(dev), self.space.index.rank(x))
            out = out + torch.where(
                found,
                torch.full(
                    (n,), self.w_core / float(len(self.core_keys)), dtype=torch.float64, device=dev
                ),
                torch.zeros(n, dtype=torch.float64, device=dev),
            )
        if self.is_fermion and self.w_geom > 0.0:
            a = (x & 1).to(torch.bool)
            b = ((x >> 1) & 1).to(torch.bool)
            ka = (a & ~self.ref_a.to(dev)[None, :]).sum(dim=1).to(torch.int64)
            kb = (b & ~self.ref_b.to(dev)[None, :]).sum(dim=1).to(torch.int64)
            out = out + self.w_geom * self.pmf_ka.to(dev)[ka] * self.pmf_kb.to(dev)[kb]
        return out

    @torch.no_grad()
    def _sample_spin_exc(
        self, n: int, occ: torch.Tensor, vir: torch.Tensor, pk: torch.Tensor, gen: torch.Generator
    ) -> torch.Tensor:
        dev = self.device
        out = torch.zeros((n, self.n_sites), dtype=torch.int64, device=dev)
        if n == 0:
            return out
        out[:, occ] = 1
        ks = torch.multinomial(pk, n, replacement=True, generator=gen)
        for kv in range(1, len(pk)):
            m = ks == kv
            cnt = int(m.sum().item())
            if cnt == 0:
                continue
            ridx = torch.nonzero(m, as_tuple=False).reshape(-1)
            dpos = torch.topk(
                torch.rand((cnt, len(occ)), device=dev, generator=gen), kv, dim=1, largest=False
            ).indices
            apos = torch.topk(
                torch.rand((cnt, len(vir)), device=dev, generator=gen), kv, dim=1, largest=False
            ).indices
            out[ridx[:, None], occ[dpos]] = 0
            out[ridx[:, None], vir[apos]] = 1
        return out

    @torch.no_grad()
    def sample(self, n: int, gen: torch.Generator) -> torch.Tensor:
        dev = self.device
        if n == 0:
            return torch.empty((0, self.n_sites), dtype=torch.int64, device=dev)
        if not self.is_fermion:
            w = torch.tensor([self.w_core, self.w_unif], dtype=torch.float64, device=dev)
            comp = torch.multinomial(w, n, replacement=True, generator=gen)
            out = torch.empty((n, self.n_sites), dtype=torch.int64, device=dev)
            m0 = comp == 0
            if bool(m0.any()) and self.core_rows is not None:
                idx = torch.randint(
                    0, len(self.core_rows), (int(m0.sum().item()),), device=dev, generator=gen
                )
                out[m0] = self.core_rows[idx]
            m1 = comp == 1
            if bool(m1.any()):
                keys = torch.randint(
                    0, self.sector_dim, (int(m1.sum().item()),), device=dev, generator=gen
                )
                out[m1] = self.space.index.unrank(keys).to(dev)
            return out

        w = torch.tensor([self.w_core, self.w_geom, self.w_unif], dtype=torch.float64, device=dev)
        comp = torch.multinomial(w, n, replacement=True, generator=gen)
        out = torch.empty((n, self.n_sites), dtype=torch.int64, device=dev)
        m0 = comp == 0
        if bool(m0.any()) and self.core_rows is not None:
            idx = torch.randint(
                0, len(self.core_rows), (int(m0.sum().item()),), device=dev, generator=gen
            )
            out[m0] = self.core_rows[idx]
        m1 = comp == 1
        if bool(m1.any()):
            c1 = int(m1.sum().item())
            am = self._sample_spin_exc(c1, self._occ_a, self._vir_a, self.p_ka, gen)
            bm = self._sample_spin_exc(c1, self._occ_b, self._vir_b, self.p_kb, gen)
            out[m1] = am + 2 * bm
        m2 = comp == 2
        if bool(m2.any()):
            c2 = int(m2.sum().item())
            oa = torch.topk(
                torch.rand((c2, self.n_sites), device=dev, generator=gen),
                self.n_alpha,
                dim=1,
                largest=False,
            ).indices
            ob = torch.topk(
                torch.rand((c2, self.n_sites), device=dev, generator=gen),
                self.n_beta,
                dim=1,
                largest=False,
            ).indices
            u = torch.zeros((c2, self.n_sites), dtype=torch.int64, device=dev)
            u.scatter_(1, oa, 1)
            u.scatter_add_(1, ob, torch.full_like(ob, 2))
            out[m2] = u
        return out


@torch.no_grad()
def _propose_single_hop(
    states: torch.Tensor, prior: _DefensiveFermionPrior, gen: torch.Generator
) -> torch.Tensor:
    if not prior.is_fermion:
        return prior.sample(len(states), gen)
    dev = states.device
    nc, ns = states.shape
    out = states.clone()
    na_m = prior.n_alpha * (ns - prior.n_alpha)
    nb_m = prior.n_beta * (ns - prior.n_beta)
    if na_m + nb_m == 0:
        return out
    can_double = na_m > 0 and nb_m > 0
    do_double = (
        torch.rand(nc, device=dev, generator=gen) < 0.5
        if can_double
        else torch.zeros(nc, dtype=torch.bool, device=dev)
    )
    choose_a = torch.rand(nc, device=dev, generator=gen) < (float(na_m) / float(na_m + nb_m))
    # Symmetric proposal: 50% single-spin hop (1a or 1b), 50% opposite-spin double-hop (1a + 1b).
    for bit, sel in ((1, do_double | choose_a), (2, do_double | (~choose_a))):
        cnt = int(sel.sum().item())
        if cnt == 0:
            continue
        rows = out[sel]
        occ = ((rows & bit) != 0).to(torch.float64)
        vir = 1.0 - occ
        src = torch.multinomial(occ, 1, replacement=False, generator=gen).reshape(-1)
        dst = torch.multinomial(vir, 1, replacement=False, generator=gen).reshape(-1)
        idx = torch.arange(cnt, device=dev)
        rows[idx, src] ^= bit
        rows[idx, dst] ^= bit
        out[sel] = rows
    return out


@torch.no_grad()
def _sample_defensive_mh(
    prior: _DefensiveFermionPrior,
    density_fn,
    *,
    n_samples: int,
    n_chains: int,
    n_discard: int,
    thin: int,
    alpha: float,
    gen: torch.Generator,
    jump_prob: float = 0.25,
    return_trace: bool = False,
) -> tuple[Any, ...]:
    """Sample ``n_samples`` via hybrid MH from ``s(x) = alpha * density_fn(x) + (1-alpha) * pi(x)``.

    Returns ``(uniq_x, counts, s_val, pi_val, rho_hat)`` (plus chain-ordered ``trace`` dict
    when ``return_trace=True``).
    """
    dev = prior.device
    nc = min(max(1, n_chains), max(1, n_samples))
    chains = prior.sample(nc, gen)

    def _s_pi(xq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pi = prior.prob(xq)
        if alpha <= 0.0:
            return pi.clone(), pi
        d = density_fn(xq).to(torch.float64).clamp_min(0.0)
        return alpha * d + (1.0 - alpha) * pi, pi

    cur_s, cur_pi = _s_pi(chains)
    acc_total = 0
    prop_total = 0

    def _step(record_acc: bool = False) -> None:
        nonlocal chains, cur_s, cur_pi, acc_total, prop_total
        do_jmp = torch.rand(nc, device=dev, generator=gen) < jump_prob
        if not prior.is_fermion:
            # Generic "local" proposals also draw from the nonuniform prior,
            # so every row requires the independence Hastings correction.
            do_jmp.fill_(True)
        prop = chains.clone()
        nj = int(do_jmp.sum().item())
        if nj > 0:
            prop[do_jmp] = prior.sample(nj, gen)
        if nj < nc:
            prop[~do_jmp] = _propose_single_hop(chains[~do_jmp], prior, gen)
        ps, ppi = _s_pi(prop)
        ratio = ps / cur_s.clamp_min(1e-300)
        if nj > 0:
            ratio = torch.where(do_jmp, ratio * (cur_pi / ppi.clamp_min(1e-300)), ratio)
        acc = torch.rand(nc, device=dev, generator=gen) < ratio.clamp(max=1.0)
        if record_acc:
            acc_total += int(acc.sum().item())
            prop_total += nc
        chains = torch.where(acc[:, None], prop, chains)
        cur_s = torch.where(acc, ps, cur_s)
        cur_pi = torch.where(acc, ppi, cur_pi)

    for _ in range(n_discard):
        _step(record_acc=False)
    n_waves = (n_samples + nc - 1) // nc
    collected = []
    for _ in range(n_waves):
        for _ in range(max(1, thin)):
            _step(record_acc=True)
        collected.append(chains.clone())
    raw = torch.cat(collected, dim=0)[:n_samples]
    uniq, inv, counts = torch.unique(raw, dim=0, return_inverse=True, return_counts=True)
    s_val, pi_val = _s_pi(uniq)
    rho_hat = float(
        (
            (counts.to(torch.float64) * (pi_val / s_val.clamp_min(1e-300))).sum() / float(len(raw))
        ).item()
    )
    if not return_trace:
        return uniq, counts, s_val, pi_val, rho_hat
    trace = {
        "inv": inv,
        "n_chains": nc,
        "n_waves": len(raw) // nc,
        "accept_rate": float(acc_total / max(prop_total, 1)),
    }
    return uniq, counts, s_val, pi_val, rho_hat, trace


@torch.no_grad()
def _evaluate_sparse_action(
    H: Any,
    basis: SparseBasis,
    v_support: torch.Tensor,  # [Nc, m]
    x: torch.Tensor,
    *,
    chunk_size: int = 512,
) -> torch.Tensor:
    """Exact ``(H v)(x) = sum_{y in supp} H_{xy} v[y, :]`` without any global HT table."""
    dev = x.device
    m = v_support.shape[1]
    dtype = torch.promote_types(basis.dtype, v_support.dtype)
    n = len(x)
    out = torch.zeros((n, m), dtype=dtype, device=dev)
    if n == 0 or basis.n_rows == 0 or m == 0 or not bool((v_support != 0).any().item()):
        return out
    s_keys = basis.keys.to(dev)
    v_s = v_support.to(device=dev, dtype=dtype)
    for start in range(0, n, chunk_size):
        xb = x[start : start + chunk_size]
        nb = len(xb)
        conn = H.connections(xb)
        h_cplx = conn.diagonal.is_complex() or (len(conn.values) > 0 and conn.values.is_complex())
        if h_cplx and not dtype.is_complex:
            dtype = torch.complex128
            out = out.to(dtype)
            v_s = v_s.to(dtype)
        x_keys = H.space.index.rank(xb)
        f_d, p_d = _lookup_sorted_keys(s_keys, x_keys)
        chunk = torch.zeros((nb, m), dtype=dtype, device=dev)
        if bool(f_d.any()):
            chunk[f_d] = conn.diagonal[f_d].to(dtype)[:, None] * v_s[p_d[f_d]]
        if len(conn.values) > 0:
            dk = H.space.index.rank(conn.states)
            f_o, p_o = _lookup_sorted_keys(s_keys, dk)
            if bool(f_o.any()):
                bra = torch.arange(nb, device=dev, dtype=torch.int64).repeat_interleave(
                    conn.row_offsets.diff(), output_size=len(conn.values)
                )
                contrib = conn.values[f_o].to(dtype)[:, None] * v_s[p_o[f_o]]
                chunk.index_add_(0, bra[f_o], contrib)
        out[start : start + nb] = chunk
    return out


@torch.no_grad()
def _evaluate_refined_action(
    wf: RefinedWavefunction,
    H: Any,
    x: torch.Tensor,
    *,
    method: str,
    threshold: float,
    n_draws: int,
    generator: torch.Generator | None = None,
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate ``(X(x), (HX)(x))`` of shape ``[B, n_roots]`` for a frozen :class:`RefinedWavefunction`."""
    dev = x.device
    X = wf.amplitude_matrix(x)
    HX = torch.zeros_like(X)
    if len(x) == 0:
        return X, HX

    if wf.has_ref:
        assert (
            wf.ref_rows is not None
            and wf.ref_keys is not None
            and wf.ref_values is not None
            and wf.coef_ref is not None
        )
        ref_b = SparseBasis(
            wf.space, wf.ref_rows.to(dev), wf.ref_keys.to(dev), wf.ref_values.to(dev)
        )
        hr = _evaluate_sparse_action(
            H,
            ref_b,
            wf.ref_values.to(dev) @ wf.coef_ref.to(dev),
            x,
            chunk_size=min(512, chunk_size),
        )
        tdtype = torch.promote_types(HX.dtype, hr.dtype)
        HX = HX.to(tdtype) + hr.to(tdtype)

    if wf.has_anchor:
        assert (
            wf.anchor_rows is not None
            and wf.anchor_keys is not None
            and wf.anchor_values is not None
            and wf.coef_anchor is not None
        )
        anc_b = SparseBasis(
            wf.space, wf.anchor_rows.to(dev), wf.anchor_keys.to(dev), wf.anchor_values.to(dev)
        )
        ha = _evaluate_sparse_action(
            H,
            anc_b,
            wf.anchor_values.to(dev) @ wf.coef_anchor.to(dev),
            x,
            chunk_size=min(512, chunk_size),
        )
        tdtype = torch.promote_types(HX.dtype, ha.dtype)
        HX = HX.to(tdtype) + ha.to(tdtype)

    if wf.has_network:
        assert wf.network is not None and wf.coef_network is not None
        ls = wf.network_log_scales.to(dev) if wf.network_log_scales is not None else 0.0
        hf = apply_operator(
            H,
            wf.network,
            x,
            log_scale=ls,
            method=method,  # type: ignore[arg-type]
            threshold=threshold,
            n_draws=n_draws,
            generator=generator,
            chunk_size=chunk_size,
        )
        if hf.ndim == 1:
            hf = hf.unsqueeze(1)
        tdtype = torch.promote_types(HX.dtype, hf.dtype)
        HX = HX.to(tdtype) + hf.to(tdtype) @ wf.coef_network.to(device=dev, dtype=tdtype)

    if wf.has_extra:
        assert wf.extra_modules is not None and wf.coef_extra is not None
        cols = []
        offset = 0
        for mod in wf.extra_modules:
            km = int(getattr(mod, "n_states", 1))
            ls_m = (
                wf.extra_log_scales[offset : offset + km].to(dev)
                if wf.extra_log_scales is not None
                else 0.0
            )
            hm = apply_operator(
                H,
                mod,
                x,
                log_scale=ls_m,
                method=method,  # type: ignore[arg-type]
                threshold=threshold,
                n_draws=n_draws,
                generator=generator,
                chunk_size=chunk_size,
            )
            if hm.ndim == 1:
                hm = hm.unsqueeze(1)
            cols.append(hm)
            offset += km
        tdtype = HX.dtype
        for c in cols:
            tdtype = torch.promote_types(tdtype, c.dtype)
        HX = HX.to(tdtype) + torch.cat([c.to(tdtype) for c in cols], dim=1) @ wf.coef_extra.to(
            device=dev, dtype=tdtype
        )

    return X, HX


@torch.no_grad()
def _evaluate_refined_action_pair(
    wf: RefinedWavefunction,
    H: Any,
    x: torch.Tensor,
    *,
    method: str,
    threshold: float,
    n_draws: int,
    gen_a: torch.Generator | None,
    gen_b: torch.Generator | None,
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate ``(X, HX_a, HX_b)`` with shared deterministic terms and two independent weak replicas."""
    dev = x.device
    X = wf.amplitude_matrix(x)
    dtype = X.dtype
    HX_det = torch.zeros_like(X)
    if len(x) == 0:
        return X, HX_det, HX_det.clone()

    if wf.has_ref:
        assert (
            wf.ref_rows is not None
            and wf.ref_keys is not None
            and wf.ref_values is not None
            and wf.coef_ref is not None
        )
        ref_b = SparseBasis(
            wf.space, wf.ref_rows.to(dev), wf.ref_keys.to(dev), wf.ref_values.to(dev)
        )
        HX_det = HX_det + _evaluate_sparse_action(
            H,
            ref_b,
            wf.ref_values.to(dev) @ wf.coef_ref.to(dev),
            x,
            chunk_size=min(512, chunk_size),
        ).to(dtype)

    if wf.has_anchor:
        assert (
            wf.anchor_rows is not None
            and wf.anchor_keys is not None
            and wf.anchor_values is not None
            and wf.coef_anchor is not None
        )
        anc_b = SparseBasis(
            wf.space, wf.anchor_rows.to(dev), wf.anchor_keys.to(dev), wf.anchor_values.to(dev)
        )
        HX_det = HX_det + _evaluate_sparse_action(
            H,
            anc_b,
            wf.anchor_values.to(dev) @ wf.coef_anchor.to(dev),
            x,
            chunk_size=min(512, chunk_size),
        ).to(dtype)

    if not wf.has_network and not wf.has_extra:
        return X, HX_det.clone(), HX_det.clone()

    HX_a = HX_det.clone()
    HX_b = HX_det.clone()
    if wf.has_network:
        assert wf.network is not None and wf.coef_network is not None
        ls = wf.network_log_scales.to(dev) if wf.network_log_scales is not None else 0.0
        if method == "exact" or threshold <= 0.0:
            hf = apply_operator(
                H, wf.network, x, log_scale=ls, method="exact", chunk_size=chunk_size
            )
            if hf.ndim == 1:
                hf = hf.unsqueeze(1)
            tdtype = torch.promote_types(HX_a.dtype, hf.dtype)
            if HX_a.dtype != tdtype:
                HX_a, HX_b = HX_a.to(tdtype), HX_b.to(tdtype)
            term = hf.to(tdtype) @ wf.coef_network.to(device=dev, dtype=tdtype)
            HX_a = HX_a + term
            HX_b = HX_b + term
        else:
            ha, hb = apply_operator_pair(
                H,
                wf.network,
                x,
                log_scale=ls,
                method=method,  # type: ignore[arg-type]
                threshold=threshold,
                n_draws=n_draws,
                generator=gen_a,
                chunk_size=chunk_size,
            )
            if ha.ndim == 1:
                ha = ha.unsqueeze(1)
            if hb.ndim == 1:
                hb = hb.unsqueeze(1)
            tdtype = torch.promote_types(HX_a.dtype, torch.promote_types(ha.dtype, hb.dtype))
            if HX_a.dtype != tdtype:
                HX_a, HX_b = HX_a.to(tdtype), HX_b.to(tdtype)
            cw = wf.coef_network.to(device=dev, dtype=tdtype)
            HX_a = HX_a + ha.to(tdtype) @ cw
            HX_b = HX_b + hb.to(tdtype) @ cw

    if wf.has_extra:
        assert wf.extra_modules is not None and wf.coef_extra is not None
        cols_a: list[torch.Tensor] = []
        cols_b: list[torch.Tensor] = []
        offset = 0
        for mod in wf.extra_modules:
            km = int(getattr(mod, "n_states", 1))
            ls_m = (
                wf.extra_log_scales[offset : offset + km].to(dev)
                if wf.extra_log_scales is not None
                else 0.0
            )
            if method == "exact" or threshold <= 0.0:
                he = apply_operator(
                    H, mod, x, log_scale=ls_m, method="exact", chunk_size=chunk_size
                )
                if he.ndim == 1:
                    he = he.unsqueeze(1)
                cols_a.append(he)
                cols_b.append(he)
            else:
                hea, heb = apply_operator_pair(
                    H,
                    mod,
                    x,
                    log_scale=ls_m,
                    method=method,  # type: ignore[arg-type]
                    threshold=threshold,
                    n_draws=n_draws,
                    generator=gen_a,
                    chunk_size=chunk_size,
                )
                cols_a.append(hea.unsqueeze(1) if hea.ndim == 1 else hea)
                cols_b.append(heb.unsqueeze(1) if heb.ndim == 1 else heb)
            offset += km
        tdtype = HX_a.dtype
        for t in (*cols_a, *cols_b):
            tdtype = torch.promote_types(tdtype, t.dtype)
        if HX_a.dtype != tdtype:
            HX_a, HX_b = HX_a.to(tdtype), HX_b.to(tdtype)
        ce = wf.coef_extra.to(device=dev, dtype=tdtype)
        HX_a = HX_a + torch.cat([t.to(tdtype) for t in cols_a], dim=1) @ ce
        HX_b = HX_b + torch.cat([t.to(tdtype) for t in cols_b], dim=1) @ ce

    return X, HX_a, HX_b


def _solve_balanced_subspace_ritz(
    S: np.ndarray,
    K_c: np.ndarray,
    c_shift: float,
    n_roots: int,
    *,
    bare_indices: Sequence[int] = (),
    rank_tol: float = 1e-10,
) -> dict[str, Any]:
    """Column-balanced, Hermitianized generalized Ritz preserving the bare-head subspace first.

    Returns dict with ``status``, ``energies_Eh``, ``coeffs`` ([dim, n_roots]), ``effective_rank``,
    ``cond_raw``, ``cond_balanced``, ``anti_herm_S``, ``anti_herm_K``, ``bare_recon_err``.
    """
    dim = S.shape[0]
    if dim < n_roots or not (np.isfinite(S).all() and np.isfinite(K_c).all()):
        return {"status": "invalid", "reason": "nonfinite_or_insufficient_dim"}

    anti_S = float(np.max(np.abs(S - S.conj().T)))
    anti_K = float(np.max(np.abs(K_c - K_c.conj().T)))
    S_h = 0.5 * (S + S.conj().T)
    K_h = 0.5 * (K_c + K_c.conj().T)

    diag_s = np.real(np.diag(S_h))
    if np.any(diag_s < -1e-12 * max(float(np.max(np.abs(diag_s))), 1.0)):
        return {
            "status": "invalid",
            "reason": "negative_overlap_diagonal",
            "anti_herm_S": anti_S,
            "anti_herm_K": anti_K,
        }

    # Drop exact-zero columns cleanly while checking bare columns remain active
    active = np.flatnonzero(diag_s > 0.0)
    if len(active) < n_roots:
        return {
            "status": "unresolved",
            "reason": "insufficient_nonzero_columns",
            "anti_herm_S": anti_S,
            "anti_herm_K": anti_K,
        }

    # Prioritize bare_indices first so redundant added columns are pruned before bare columns
    bare_set = [i for i in bare_indices if i in active]
    added_set = [i for i in active if i not in bare_set]
    order = np.array(bare_set + added_set, dtype=np.int64)

    S_sub = S_h[np.ix_(order, order)]
    K_sub = K_h[np.ix_(order, order)]
    d_sub = np.real(np.diag(S_sub))
    inv_sqrt = 1.0 / np.sqrt(d_sub)
    S_bal = (inv_sqrt[:, None] * S_sub) * inv_sqrt[None, :]
    S_bal = 0.5 * (S_bal + S_bal.conj().T)

    ev_raw = np.linalg.eigvalsh(S_sub)
    cond_raw = float(ev_raw[-1] / ev_raw[0]) if ev_raw[0] > 0 else float("inf")
    ev_bal, U_bal = np.linalg.eigh(S_bal)
    cond_bal = float(ev_bal[-1] / ev_bal[0]) if ev_bal[0] > 0 else float("inf")

    if ev_bal[0] < -1e-6 * max(float(ev_bal[-1]), 1.0):
        return {
            "status": "unresolved",
            "reason": f"negative_overlap_eigenvalue:{ev_bal[0]:.3e}",
            "cond_raw": cond_raw,
            "cond_balanced": cond_bal,
            "anti_herm_S": anti_S,
            "anti_herm_K": anti_K,
        }

    # Build whitening transform prioritizing bare columns first via Gram-Schmidt/Cholesky in S_bal
    # First check bare block rank
    n_bare = len(bare_set)
    if n_bare > 0:
        ev_b, U_b = np.linalg.eigh(S_bal[:n_bare, :n_bare])
        keep_b = ev_b > rank_tol * max(float(ev_b[-1]), 1e-300)
        if int(np.sum(keep_b)) < min(n_bare, n_roots):
            return {
                "status": "unresolved",
                "reason": "bare_subspace_rank_deficient",
                "cond_raw": cond_raw,
                "cond_balanced": cond_bal,
                "anti_herm_S": anti_S,
                "anti_herm_K": anti_K,
            }
        W_b = U_b[:, keep_b] / np.sqrt(ev_b[keep_b])[None, :]  # [n_bare, r_b]
        r_b = W_b.shape[1]
        if len(added_set) > 0:
            # Project added columns orthogonal to retained bare subspace in S_bal
            S_ba = S_bal[:n_bare, n_bare:]
            S_aa = S_bal[n_bare:, n_bare:]
            P_ba = W_b.conj().T @ S_ba  # [r_b, n_add]
            S_perp = S_aa - P_ba.conj().T @ P_ba
            S_perp = 0.5 * (S_perp + S_perp.conj().T)
            ev_p, U_p = np.linalg.eigh(S_perp)
            keep_p = ev_p > rank_tol * max(float(ev_bal[-1]), 1e-300)
            r_p = int(np.sum(keep_p))
            if r_p > 0:
                W_p = U_p[:, keep_p] / np.sqrt(ev_p[keep_p])[None, :]
                W_bal = np.zeros((len(order), r_b + r_p), dtype=S_bal.dtype)
                W_bal[:n_bare, :r_b] = W_b
                W_bal[:n_bare, r_b:] = -(W_b @ (P_ba @ W_p))
                W_bal[n_bare:, r_b:] = W_p
            else:
                W_bal = np.zeros((len(order), r_b), dtype=S_bal.dtype)
                W_bal[:n_bare, :r_b] = W_b
        else:
            W_bal = W_b
    else:
        keep = ev_bal > rank_tol * max(float(ev_bal[-1]), 1e-300)
        if int(np.sum(keep)) < n_roots:
            return {
                "status": "unresolved",
                "reason": "rank_deficient",
                "cond_raw": cond_raw,
                "cond_balanced": cond_bal,
                "anti_herm_S": anti_S,
                "anti_herm_K": anti_K,
            }
        W_bal = U_bal[:, keep] / np.sqrt(ev_bal[keep])[None, :]

    eff_rank = int(W_bal.shape[1])
    if eff_rank < n_roots:
        return {
            "status": "unresolved",
            "reason": f"effective_rank_{eff_rank}_lt_{n_roots}",
            "effective_rank": eff_rank,
            "cond_raw": cond_raw,
            "cond_balanced": cond_bal,
            "anti_herm_S": anti_S,
            "anti_herm_K": anti_K,
        }

    # Map back to unbalanced active coordinates: W = diag(1/sqrt(d_sub)) @ W_bal
    W = inv_sqrt[:, None] * W_bal
    K_w = W.conj().T @ K_sub @ W
    K_w = 0.5 * (K_w + K_w.conj().T)
    evals, evecs = np.linalg.eigh(K_w)
    C_sub = W @ evecs[:, :n_roots]

    # Canonicalize phase of each root column
    for r in range(n_roots):
        v = C_sub[:, r]
        idx = int(np.argmax(np.abs(v)))
        if abs(v[idx]) > 0.0:
            if np.iscomplexobj(C_sub):
                C_sub[:, r] = v * np.conj(v[idx] / abs(v[idx]))
            elif v[idx] < 0:
                C_sub[:, r] = -v

    C_full = np.zeros((dim, n_roots), dtype=C_sub.dtype)
    C_full[order, :] = C_sub

    # Verify bare-subspace reconstruction error in the retained metric W_bal
    bare_recon_err = 0.0
    if n_bare > 0:
        # Projection of bare unit vectors onto retained W_bal in S_bal
        B_eye = np.eye(len(order), n_bare, dtype=S_bal.dtype)
        proj = W_bal @ (W_bal.conj().T @ (S_bal @ B_eye))
        diff = B_eye - proj
        bare_recon_err = float(
            np.sqrt(max(0.0, float(np.real(np.trace(diff.conj().T @ S_bal @ diff)))))
            / max(np.sqrt(float(n_bare)), 1.0)
        )

    return {
        "status": "ok",
        "energies_Eh": (c_shift + evals[:n_roots]).astype(np.float64),
        "coeffs": C_full,
        "effective_rank": eff_rank,
        "cond_raw": cond_raw,
        "cond_balanced": cond_bal,
        "anti_herm_S": anti_S,
        "anti_herm_K": anti_K,
        "bare_recon_err": bare_recon_err,
        "truncation_dropped": int(len(order) - eff_rank),
    }


def _chain_split_rhat_and_ess(
    chains_2d: np.ndarray,
) -> tuple[float | None, float | None, str]:
    """Compute real chain-level split-Rhat and autocorrelation ESS on ``[M, N]`` chain traces.

    Explicitly reports ``insufficient_samples_per_chain`` when ``N < 4`` or ``M < 2`` instead
    of fabricating convergence from group means or deduplicated importance weights.
    """
    arr = np.asarray(chains_2d, dtype=np.float64)
    if arr.ndim != 2:
        return None, None, "invalid_trace_shape"
    m_ch, n_st = arr.shape
    if m_ch < 2 or n_st < 4:
        return None, None, "insufficient_samples_per_chain"
    if not np.isfinite(arr).all():
        return None, None, "nonfinite_trace"

    half = n_st // 2
    split = np.concatenate([arr[:, :half], arr[:, half : 2 * half]], axis=0)  # [2M, half]
    ms, ns = split.shape
    chain_means = split.mean(axis=1)
    chain_vars = split.var(axis=1, ddof=1)
    w_var = float(chain_vars.mean())
    b_var = float(ns * chain_means.var(ddof=1))
    var_hat = ((ns - 1.0) / float(ns)) * w_var + b_var / float(ns)

    if w_var <= 1e-300:
        if b_var <= 1e-300:
            return 1.0, float(m_ch * n_st), "constant_trace"
        return float("inf"), 1.0, "zero_within_chain_variance"

    rhat = float(np.sqrt(max(var_hat, w_var) / w_var))

    # Geyer initial positive sequence ESS across split chains
    centered = split - chain_means[:, None]
    max_lag = min(ns - 1, 64)
    rho_vals: list[float] = []
    for lag in range(1, max_lag + 1):
        cov_l = float(np.mean(np.sum(centered[:, :-lag] * centered[:, lag:], axis=1) / float(ns)))
        # Multi-chain autocorrelation estimator (Vehtari et al. 2021)
        rho_l = 1.0 - (w_var - cov_l) / max(var_hat, 1e-300)
        rho_vals.append(rho_l)
    tau = 1.0
    for k in range(0, len(rho_vals) - 1, 2):
        pair_sum = rho_vals[k] + rho_vals[k + 1]
        if pair_sum <= 0.0:
            break
        tau += 2.0 * pair_sum
    tau = max(tau, 1.0)
    ess = float((ms * ns) / tau)
    return rhat, ess, "ok"


@dataclass
class ModelSpaceRefinementResult:
    """Complete result of one :class:`ModelSpaceRefinement.solve` invocation."""

    state: RefinedWavefunction
    original_state: RefinedWavefunction
    candidate_states: dict[str, RefinedWavefunction]
    selected: str
    status: RefinementStatus
    reason: str
    a_fits: dict[str, dict[str, Any]]
    v_selection: dict[str, Any]
    b_audit: dict[str, Any]
    costs: dict[str, float]
    metadata: dict[str, Any] = field(default_factory=dict)

    def save(self, path: str | Path) -> Path:
        return self.state.save(path)


class ModelSpaceRefinement:
    """Unified optional post-processing model-space refinement for single- and multi-state NQS."""

    def __init__(
        self,
        H: Any,
        *,
        reference: SparseBasis | nn.Module | Sequence[nn.Module] | None = None,
        method: str = "semistochastic",
        threshold: float = 1e-3,
        n_draws: int = 1000,
        chunk_size: int = 1024,
        n_centers_a: int = 1024,
        n_centers_v: int = 1024,
        n_centers_b: int = 2048,
        v_groups: int = 16,
        b_groups: int = 16,
        n_chains: int = 64,
        n_discard: int = 128,
        thin: int = 2,
        alpha: float = 0.80,
        rank_tol: float = 1e-10,
        gs_drift_tol_mEh: float = 0.0,
        family_alpha: float = 0.05,
        exact_tol_Eh: float = 1e-12,
        compute_residual: bool = False,
        compute_spin: bool = False,
        max_group_mass: float = 0.50,
        max_rhat: float = 1.25,
        min_ess: float = 16.0,
    ) -> None:
        self.H = H
        self.space = H.space
        self.reference = reference
        self.method = str(method)
        self.threshold = float(threshold)
        self.n_draws = int(n_draws)
        self.chunk_size = int(chunk_size)
        self.n_centers_a = int(n_centers_a)
        self.n_centers_v = int(n_centers_v)
        self.n_centers_b = int(n_centers_b)
        self.v_groups = int(v_groups)
        self.b_groups = int(b_groups)
        self.n_chains = int(n_chains)
        self.n_discard = int(n_discard)
        self.thin = int(thin)
        self.alpha = float(alpha)
        self.rank_tol = float(rank_tol)
        self.gs_drift_tol_mEh = float(gs_drift_tol_mEh)
        self.family_alpha = float(family_alpha)
        self.exact_tol_Eh = float(exact_tol_Eh)
        self.compute_residual = bool(compute_residual)
        self.compute_spin = bool(compute_spin)
        self.max_group_mass = float(max_group_mass)
        self.max_rhat = float(max_rhat)
        self.min_ess = float(min_ess)

        # Lazily cached exact H_DD block for SparseBasis reference (never builds global HT)
        self._ref_hdd_cache: tuple[str, torch.Tensor, float] | None = None

    @torch.no_grad()
    def _build_ref_hdd(self, ref: SparseBasis, device: torch.device) -> tuple[torch.Tensor, float]:
        """Build exact ``H_DD`` on the small support of ``ref`` and compute ``e_B = min eig(T^H H T)``."""
        dig = f"{ref.digest()}|{device}"
        if self._ref_hdd_cache is not None and self._ref_hdd_cache[0] == dig:
            return self._ref_hdd_cache[1], self._ref_hdd_cache[2]
        rb = ref.to(device)
        nc = rb.n_rows
        dtype = rb.dtype
        H_DD = torch.zeros((nc, nc), dtype=dtype, device=device)
        if nc > 0:
            conn = self.H.connections(rb.rows)
            h_cplx = conn.diagonal.is_complex() or (
                len(conn.values) > 0 and conn.values.is_complex()
            )
            if h_cplx and not dtype.is_complex:
                dtype = torch.complex128
                H_DD = H_DD.to(dtype)
            H_DD.diagonal().copy_(conn.diagonal.to(dtype))
            if len(conn.values) > 0:
                dk = self.space.index.rank(conn.states)
                found, pos = _lookup_sorted_keys(rb.keys, dk)
                if bool(found.any()):
                    bra = torch.arange(nc, device=device, dtype=torch.int64).repeat_interleave(
                        conn.row_offsets.diff(), output_size=len(conn.values)
                    )
                    H_DD.index_put_(
                        (bra[found], pos[found]), conn.values[found].to(dtype), accumulate=True
                    )
            H_DD = 0.5 * (H_DD + H_DD.mH)
            rb_vals = rb.values.to(dtype)
            A = rb_vals.mH @ H_DD @ rb_vals
            A = 0.5 * (A + A.mH)
            S_t = rb_vals.mH @ rb_vals
            S_t = 0.5 * (S_t + S_t.mH)
            ev_s, U_s = torch.linalg.eigh(S_t)
            keep = ev_s > 1e-12 * ev_s[-1].clamp_min(1e-300)
            W = U_s[:, keep] / ev_s[keep].sqrt()[None, :]
            Aw = W.mH @ A @ W
            e_B = float(torch.linalg.eigvalsh(0.5 * (Aw + Aw.mH))[0].item())
        else:
            e_B = 0.0
        self._ref_hdd_cache = (dig, H_DD, e_B)
        return H_DD, e_B

    def _build_candidate_wf(
        self,
        *,
        n_roots: int,
        coeffs: np.ndarray,
        slices: dict[str, slice],
        ref_sparse: SparseBasis | None,
        anc_sparse: SparseBasis | None,
        frozen_net: nn.Module,
        net_log_scales: torch.Tensor,
        extra_mods: Sequence[nn.Module] = (),
        extra_log_scales: torch.Tensor | None = None,
        extra_slice_keys: Sequence[str] = ("extra",),
        device: torch.device,
        label: str,
        metadata: dict[str, Any],
    ) -> RefinedWavefunction:
        c_dtype = torch.complex128 if np.iscomplexobj(coeffs) else torch.float64
        c_t = torch.tensor(coeffs, dtype=c_dtype, device=device)

        def _sl(key: str) -> torch.Tensor | None:
            s = slices.get(key)
            if s is None or s.start == s.stop:
                return None
            return c_t[s, :]

        coef_ext: torch.Tensor | None = None
        if extra_mods:
            parts = [p for k in extra_slice_keys if (p := _sl(k)) is not None]
            coef_ext = torch.cat(parts, dim=0) if parts else None

        return RefinedWavefunction(
            self.space,
            n_roots=n_roots,
            ref_rows=ref_sparse.rows.to(device) if ref_sparse is not None else None,
            ref_keys=ref_sparse.keys.to(device) if ref_sparse is not None else None,
            ref_values=ref_sparse.values.to(device) if ref_sparse is not None else None,
            coef_ref=_sl("ref") if ref_sparse is not None else None,
            anchor_rows=anc_sparse.rows.to(device) if anc_sparse is not None else None,
            anchor_keys=anc_sparse.keys.to(device) if anc_sparse is not None else None,
            anchor_values=anc_sparse.values.to(device) if anc_sparse is not None else None,
            coef_anchor=_sl("anchor") if anc_sparse is not None else None,
            network=frozen_net,
            coef_network=_sl("net"),
            network_log_scales=net_log_scales.to(device),
            extra_modules=extra_mods,
            coef_extra=coef_ext,
            extra_log_scales=extra_log_scales.to(device) if extra_log_scales is not None else None,
            chunk_size=self.chunk_size,
            label=label,
            metadata=metadata,
            already_frozen=True,
        )

    @torch.no_grad()
    def _assemble_exact_moments(
        self,
        *,
        ref_sparse: SparseBasis | None,
        anc_sparse: SparseBasis | None,
        frozen_net: nn.Module,
        net_log_scales: torch.Tensor,
        extra_mods: Sequence[nn.Module] = (),
        extra_log_scales: torch.Tensor | None = None,
        extra_anc_mods: Sequence[nn.Module] = (),
        extra_anc_log_scales: torch.Tensor | None = None,
        c_shift: float,
        device: torch.device,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, slice]]:
        """Small-space exact full-sector ``S = B^H B`` and ``K_c = B^H (H - cI) B``."""
        dim = int(self.space.index.dimension)
        rows = self.space.index.unrank(torch.arange(dim, dtype=torch.int64, device=device))

        b_parts: list[torch.Tensor] = []
        hb_parts: list[torch.Tensor] = []
        slices: dict[str, slice] = {}
        col = 0

        if ref_sparse is not None and ref_sparse.n_cols > 0:
            rb = ref_sparse.to(device)
            b_r, _ = rb.lookup(rows)
            hb_r = _evaluate_sparse_action(
                self.H, rb, rb.values, rows, chunk_size=min(512, self.chunk_size)
            )
            b_parts.append(b_r)
            hb_parts.append(hb_r)
            slices["ref"] = slice(col, col + rb.n_cols)
            col += rb.n_cols

        if anc_sparse is not None and anc_sparse.n_cols > 0:
            ab = anc_sparse.to(device)
            b_a, _ = ab.lookup(rows)
            hb_a = _evaluate_sparse_action(
                self.H, ab, ab.values, rows, chunk_size=min(512, self.chunk_size)
            )
            b_parts.append(b_a)
            hb_parts.append(hb_a)
            slices["anchor"] = slice(col, col + ab.n_cols)
            col += ab.n_cols

        for sl_key, m_list, ls_vec in (
            ("extra", extra_mods, extra_log_scales),
            ("extra_anchor", extra_anc_mods, extra_anc_log_scales),
        ):
            if m_list:
                ecols, hecols = [], []
                off = 0
                for m in m_list:
                    km = int(getattr(m, "n_states", 1))
                    ls_m = ls_vec[off : off + km].to(device) if ls_vec is not None else 0.0
                    ecols.append(evaluate_raw_columns(m, rows, ls_m, chunk_size=self.chunk_size))
                    hm = apply_operator(
                        self.H, m, rows, log_scale=ls_m, method="exact", chunk_size=self.chunk_size
                    )
                    hecols.append(hm.unsqueeze(1) if hm.ndim == 1 else hm)
                    off += km
                b_e = torch.cat(ecols, dim=1)
                hb_e = torch.cat(hecols, dim=1)
                b_parts.append(b_e)
                hb_parts.append(hb_e)
                slices[sl_key] = slice(col, col + b_e.shape[1])
                col += b_e.shape[1]

        f_all = evaluate_raw_columns(frozen_net, rows, net_log_scales, chunk_size=self.chunk_size)
        hf_all = apply_operator(
            self.H,
            frozen_net,
            rows,
            log_scale=net_log_scales,
            method="exact",
            chunk_size=self.chunk_size,
        )
        if hf_all.ndim == 1:
            hf_all = hf_all.unsqueeze(1)
        b_parts.append(f_all)
        hb_parts.append(hf_all)
        slices["net"] = slice(col, col + f_all.shape[1])

        work_dtype = b_parts[0].dtype
        for t in (*b_parts[1:], *hb_parts):
            work_dtype = torch.promote_types(work_dtype, t.dtype)
        B = torch.cat([t.to(work_dtype) for t in b_parts], dim=1)
        HB = torch.cat([t.to(work_dtype) for t in hb_parts], dim=1)
        S = (B.mH @ B).detach().cpu().numpy()
        K_c = (B.mH @ (HB - c_shift * B)).detach().cpu().numpy()
        return S, K_c, slices

    @torch.no_grad()
    def _assemble_mc_moments_a(
        self,
        *,
        ref_sparse: SparseBasis | None,
        anc_sparse: SparseBasis | None,
        frozen_net: nn.Module,
        net_log_scales: torch.Tensor,
        extra_mods: Sequence[nn.Module] = (),
        extra_log_scales: torch.Tensor | None = None,
        extra_anc_mods: Sequence[nn.Module] = (),
        extra_anc_log_scales: torch.Tensor | None = None,
        prior: _DefensiveFermionPrior,
        c_shift: float,
        seed: int,
        device: torch.device,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, slice], dict[str, Any]]:
        """Assemble joint MC moments ``(S, K_c)`` on panel A using exact DD + source-side DO + outer OO."""
        # Calibrate proposal scale tau = E_pi[|f|^2 / pi] ~ Z_f on an independent pilot
        # so that alpha * (|f|^2 / tau) and (1 - alpha) * pi remain balanced.
        gen_p = _make_gen(device, _derive_seed(seed, "a_pilot"))
        x_pil = prior.sample(min(512, max(128, self.n_centers_a // 2)), gen_p)
        pi_pil = prior.prob(x_pil).clamp_min(1e-300)
        f_pil = evaluate_raw_columns(frozen_net, x_pil, net_log_scales, chunk_size=self.chunk_size)
        sq_pil = (f_pil.abs().square().mean(dim=1)).to(torch.float64)
        tau = float((sq_pil / pi_pil).mean().item())
        tau = tau if (tau > 0.0 and np.isfinite(tau)) else 1.0

        # Check if normalized single-state autoregressive model -> direct exact mixture (rho = 1)
        is_ar = (
            not hasattr(frozen_net, "n_states")
            and callable(getattr(frozen_net, "conditional_log_probs", None))
            and bool((net_log_scales == 0).all().item())
        )
        gen_s = _make_gen(device, _derive_seed(seed, "a_sample"))
        if is_ar:
            from nqs_torch.sampler import AutoregressiveSampler

            n_mod = int(
                (torch.rand(self.n_centers_a, device=device, generator=gen_s) < self.alpha)
                .sum()
                .item()
            )
            parts = []
            if n_mod > 0:
                ar_b, _ = AutoregressiveSampler(self.space).sample(
                    frozen_net, n_samples=n_mod, generator=gen_s
                )
                ax = (
                    ar_b.configurations.repeat_interleave(ar_b.counts, dim=0)
                    if ar_b.counts is not None
                    else ar_b.configurations
                )
                parts.append(ax.to(device=device, dtype=torch.int64))
            if self.n_centers_a - n_mod > 0:
                parts.append(prior.sample(self.n_centers_a - n_mod, gen_s))
            raw = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
            uniq_x, counts = torch.unique(raw, dim=0, return_counts=True)
            pi_val = prior.prob(uniq_x)
            f_u = evaluate_raw_columns(
                frozen_net, uniq_x, net_log_scales, chunk_size=self.chunk_size
            )
            s_val = (
                self.alpha * f_u.abs().square()[:, 0].to(torch.float64)
                + (1.0 - self.alpha) * pi_val
            )
            rho_hat = 1.0
        else:

            def _net_density(xq: torch.Tensor) -> torch.Tensor:
                fv = evaluate_raw_columns(
                    frozen_net, xq, net_log_scales, chunk_size=self.chunk_size
                )
                return fv.abs().square().mean(dim=1).to(torch.float64) / tau

            uniq_x, counts, s_val, pi_val, rho_hat = _sample_defensive_mh(
                prior,
                _net_density,
                n_samples=self.n_centers_a,
                n_chains=self.n_chains,
                n_discard=self.n_discard,
                thin=self.thin,
                alpha=self.alpha,
                gen=gen_s,
            )

        n_tot = float(counts.sum().item())
        w_all = counts.to(torch.float64) / (n_tot * s_val.clamp_min(1e-300))

        # Partition columns: [ref?, anchor?, extra?, extra_anchor?, net]
        n_ref = ref_sparse.n_cols if ref_sparse is not None else 0
        n_anc = anc_sparse.n_cols if anc_sparse is not None else 0
        n_ext = sum(int(getattr(m, "n_states", 1)) for m in extra_mods)
        n_ext_anc = sum(int(getattr(m, "n_states", 1)) for m in extra_anc_mods)
        n_net = int(getattr(frozen_net, "n_states", 1))
        slices: dict[str, slice] = {}
        col = 0
        if n_ref > 0:
            slices["ref"] = slice(col, col + n_ref)
            col += n_ref
        if n_anc > 0:
            slices["anchor"] = slice(col, col + n_anc)
            col += n_anc
        if n_ext > 0:
            slices["extra"] = slice(col, col + n_ext)
            col += n_ext
        if n_ext_anc > 0:
            slices["extra_anchor"] = slice(col, col + n_ext_anc)
            col += n_ext_anc
        slices["net"] = slice(col, col + n_net)
        dim_tot = col + n_net

        # Identify core support D of reference T (exact DD + source-side DO)
        has_core = ref_sparse is not None and ref_sparse.n_rows > 0
        rb = ref_sparse.to(device) if has_core else None
        if rb is not None:
            x_keys = self.space.index.rank(uniq_x)
            in_core, _ = _lookup_sorted_keys(rb.keys, x_keys)
            o_mask = ~in_core
        else:
            o_mask = torch.ones(len(uniq_x), dtype=torch.bool, device=device)

        x_o = uniq_x[o_mask]
        w_o = w_all[o_mask]

        # Evaluate network on core D (if any) and outer O
        f_D = (
            evaluate_raw_columns(frozen_net, rb.rows, net_log_scales, chunk_size=self.chunk_size)
            if rb is not None
            else torch.empty((0, n_net), dtype=torch.float64, device=device)
        )
        f_O = (
            evaluate_raw_columns(frozen_net, x_o, net_log_scales, chunk_size=self.chunk_size)
            if len(x_o) > 0
            else torch.empty((0, n_net), dtype=f_D.dtype, device=device)
        )
        work_dtype = torch.promote_types(f_D.dtype, f_O.dtype)
        if rb is not None:
            work_dtype = torch.promote_types(work_dtype, rb.dtype)
        if anc_sparse is not None:
            work_dtype = torch.promote_types(work_dtype, anc_sparse.dtype)

        S = torch.zeros((dim_tot, dim_tot), dtype=work_dtype, device=device)
        K_c = torch.zeros((dim_tot, dim_tot), dtype=work_dtype, device=device)

        # 1. Exact DD block on core support of T (scaled by rho_hat)
        Y_D: torch.Tensor | None = None
        if rb is not None:
            H_DD, _ = self._build_ref_hdd(rb, device)
            if H_DD.is_complex() and not work_dtype.is_complex:
                work_dtype = torch.complex128
                S = S.to(work_dtype)
                K_c = K_c.to(work_dtype)
            C_DD = H_DD.to(work_dtype) - c_shift * torch.eye(
                rb.n_rows, dtype=work_dtype, device=device
            )
            y_d_cols: list[torch.Tensor] = [rb.values.to(work_dtype)]
            if anc_sparse is not None and n_anc > 0:
                ab = anc_sparse.to(device)
                a_d, _ = ab.lookup(rb.rows)
                y_d_cols.append(a_d.to(work_dtype))
            for m_list, ls_vec in (
                (extra_mods, extra_log_scales),
                (extra_anc_mods, extra_anc_log_scales),
            ):
                if m_list:
                    off = 0
                    for m in m_list:
                        km = int(getattr(m, "n_states", 1))
                        ls_m = ls_vec[off : off + km].to(device) if ls_vec is not None else 0.0
                        em_d = evaluate_raw_columns(m, rb.rows, ls_m, chunk_size=self.chunk_size)
                        if em_d.is_complex() and not work_dtype.is_complex:
                            work_dtype = torch.complex128
                            S = S.to(work_dtype)
                            K_c = K_c.to(work_dtype)
                            C_DD = C_DD.to(work_dtype)
                            y_d_cols = [c.to(work_dtype) for c in y_d_cols]
                        y_d_cols.append(em_d.to(work_dtype))
                        off += km
            y_d_cols.append(f_D.to(work_dtype))
            Y_D = torch.cat(y_d_cols, dim=1)
            S = S + rho_hat * (Y_D.mH @ Y_D)
            K_c = K_c + rho_hat * (Y_D.mH @ C_DD @ Y_D)

            # Source-side DO cross-block: always computed when core D exists (never dropped if len(x_o)==0!)
            gen_do = _make_gen(device, _derive_seed(seed, "a_do"))
            d_mat = self._estimate_source_do_matrix(
                rb=rb,
                anc_sparse=anc_sparse,
                frozen_net=frozen_net,
                net_log_scales=net_log_scales,
                extra_mods=list(extra_mods),
                extra_log_scales=extra_log_scales,
                extra_anc_mods=list(extra_anc_mods),
                extra_anc_log_scales=extra_anc_log_scales,
                slices=slices,
                dim_tot=dim_tot,
                work_dtype=work_dtype,
                generator=gen_do,
                device=device,
            )
            if d_mat.is_complex() and not work_dtype.is_complex:
                work_dtype = torch.complex128
                S = S.to(work_dtype)
                K_c = K_c.to(work_dtype)
                Y_D = Y_D.to(work_dtype)
            K_do = rho_hat * (Y_D.mH @ d_mat.to(work_dtype))
            K_c = K_c + K_do + K_do.mH

        # 2. Outer O rows: evaluate all columns B_O and (H - cI) B_O (subtracting H_{OD} B_D where needed)
        if len(x_o) > 0:
            gen_oo = _make_gen(device, _derive_seed(seed, "a_oo"))
            b_o_parts: list[torch.Tensor] = []
            hc_o_parts: list[torch.Tensor] = []
            if n_ref > 0:
                b_o_parts.append(torch.zeros((len(x_o), n_ref), dtype=work_dtype, device=device))
                assert rb is not None
                # Exact H_{OD} T_D on x_o
                hc_o_parts.append(
                    _evaluate_sparse_action(
                        self.H, rb, rb.values, x_o, chunk_size=min(512, self.chunk_size)
                    )
                )
            if anc_sparse is not None and n_anc > 0:
                ab = anc_sparse.to(device)
                a_o, _ = ab.lookup(x_o)
                ha_o = _evaluate_sparse_action(
                    self.H, ab, ab.values, x_o, chunk_size=min(512, self.chunk_size)
                )
                b_o_parts.append(a_o)
                hc_o_parts.append(ha_o - c_shift * a_o.to(ha_o.dtype))
            for m_list, ls_vec in (
                (extra_mods, extra_log_scales),
                (extra_anc_mods, extra_anc_log_scales),
            ):
                if m_list:
                    off = 0
                    for m in m_list:
                        km = int(getattr(m, "n_states", 1))
                        ls_m = ls_vec[off : off + km].to(device) if ls_vec is not None else 0.0
                        eo = evaluate_raw_columns(m, x_o, ls_m, chunk_size=self.chunk_size)
                        heo = apply_operator(
                            self.H,
                            m,
                            x_o,
                            log_scale=ls_m,
                            method=self.method,  # type: ignore[arg-type]
                            threshold=self.threshold,
                            n_draws=self.n_draws,
                            generator=gen_oo,
                            chunk_size=self.chunk_size,
                        )
                        if heo.ndim == 1:
                            heo = heo.unsqueeze(1)
                        b_o_parts.append(eo)
                        hc_o_parts.append(heo - c_shift * eo.to(heo.dtype))
                        off += km

            hf_o = apply_operator(
                self.H,
                frozen_net,
                x_o,
                log_scale=net_log_scales,
                method=self.method,  # type: ignore[arg-type]
                threshold=self.threshold,
                n_draws=self.n_draws,
                generator=gen_oo,
                chunk_size=self.chunk_size,
            )
            if hf_o.ndim == 1:
                hf_o = hf_o.unsqueeze(1)
            b_o_parts.append(f_O)
            hc_o_parts.append(hf_o - c_shift * f_O.to(hf_o.dtype))

            for t in (*b_o_parts, *hc_o_parts):
                work_dtype = torch.promote_types(work_dtype, t.dtype)
            S = S.to(work_dtype)
            K_c = K_c.to(work_dtype)
            B_O = torch.cat([t.to(work_dtype) for t in b_o_parts], dim=1)
            HC_O = torch.cat([t.to(work_dtype) for t in hc_o_parts], dim=1)
            S = S + (B_O.mH * w_o.to(work_dtype)[None, :]) @ B_O
            if rb is not None:
                assert Y_D is not None
                # Subtract exact H_{OD} Y_D on x_o so C_OO_BO is strictly OO; DO was added via source-side K_do
                h_od_yd = _evaluate_sparse_action(
                    self.H, rb, Y_D.to(work_dtype), x_o, chunk_size=min(512, self.chunk_size)
                ).to(work_dtype)
                C_OO_BO = HC_O - h_od_yd
                K_oo = (B_O.mH * w_o.to(work_dtype)[None, :]) @ C_OO_BO
                K_c = K_c + K_oo
            else:
                K_c = K_c + (B_O.mH * w_o.to(work_dtype)[None, :]) @ HC_O

        outer_exists = rb is not None and int(self.space.index.dimension) > rb.n_rows
        diag_info = {
            "n_unique": int(len(uniq_x)),
            "n_outer": int(len(x_o)),
            "outer_unestimated": bool(outer_exists and len(x_o) == 0),
            "rho_hat": float(rho_hat),
            "tau": float(tau),
            "normalized_ar": bool(is_ar),
        }
        return S.detach().cpu().numpy(), K_c.detach().cpu().numpy(), slices, diag_info

    @torch.no_grad()
    def _estimate_source_do_matrix(
        self,
        *,
        rb: SparseBasis,
        anc_sparse: SparseBasis | None,
        frozen_net: nn.Module,
        net_log_scales: torch.Tensor,
        extra_mods: list[nn.Module],
        extra_log_scales: torch.Tensor | None,
        extra_anc_mods: list[nn.Module] = [],
        extra_anc_log_scales: torch.Tensor | None = None,
        slices: dict[str, slice],
        dim_tot: int,
        work_dtype: torch.dtype,
        generator: torch.Generator,
        device: torch.device,
    ) -> torch.Tensor:
        """Unbiased source-side estimate of ``(H_{DO} B_O)`` of shape ``[Nc, dim_tot]``.

        Traverses the compact core ``rb.rows`` once, keeps all strong off-core edges
        deterministically, samples weak off-core edges proportional to ``|H_{ij}|`` with
        multiplicity compression, deduplicates all off-core destinations across the core,
        and evaluates each non-reference column once on the unique off-core support.
        """
        if anc_sparse is not None and anc_sparse.n_cols > 0:
            if "anchor" not in slices:
                raise KeyError("explicit anc_sparse supplied without 'anchor' slice registration")
            sl_a = slices["anchor"]
            if (sl_a.stop - sl_a.start) != anc_sparse.n_cols:
                raise ValueError(
                    f"anchor slice width {sl_a.stop - sl_a.start} != anc_sparse.n_cols {anc_sparse.n_cols}"
                )

        nc = rb.n_rows
        d_mat = torch.zeros((nc, dim_tot), dtype=work_dtype, device=device)
        if nc == 0:
            return d_mat

        exact_edges = self.method == "exact" or self.threshold <= 0.0
        n_draws_do = max(1, min(int(self.n_draws), 256))
        row_chunk = min(128, max(1, self.chunk_size))

        bra_parts: list[torch.Tensor] = []
        dst_parts: list[torch.Tensor] = []
        w_parts: list[torch.Tensor] = []

        for start in range(0, nc, row_chunk):
            end = min(nc, start + row_chunk)
            rows_b = rb.rows[start:end]
            conn = self.H.connections(rows_b)
            if len(conn.values) == 0:
                continue
            if conn.values.is_complex() and not work_dtype.is_complex:
                work_dtype = torch.complex128
                d_mat = d_mat.to(work_dtype)
                w_parts = [wp.to(work_dtype) for wp in w_parts]
            dk = self.space.index.rank(conn.states)
            in_core, _ = _lookup_sorted_keys(rb.keys, dk)
            off_mask = ~in_core
            if not bool(off_mask.any()):
                continue

            row_counts = conn.row_offsets.diff()
            bra_local = torch.arange(
                start, end, device=device, dtype=torch.int64
            ).repeat_interleave(row_counts, output_size=len(conn.values))
            off_bra = bra_local[off_mask]
            off_dst = conn.states[off_mask]
            off_val = conn.values[off_mask].to(work_dtype)

            if exact_edges:
                bra_parts.append(off_bra)
                dst_parts.append(off_dst)
                w_parts.append(off_val)
                continue

            abs_val = off_val.abs().to(torch.float64)
            strong_mask = abs_val >= float(self.threshold)
            if bool(strong_mask.any()):
                bra_parts.append(off_bra[strong_mask])
                dst_parts.append(off_dst[strong_mask])
                w_parts.append(off_val[strong_mask])

            weak_mask = (~strong_mask) & (abs_val > 0.0)
            if not bool(weak_mask.any()):
                continue

            w_bra = off_bra[weak_mask]
            w_dst = off_dst[weak_mask]
            w_val = off_val[weak_mask]
            w_abs = abs_val[weak_mask]
            uniq_r, r_counts = torch.unique_consecutive(w_bra, return_counts=True)
            pos = 0
            for r_id, cnt_t in zip(uniq_r.tolist(), r_counts.tolist()):
                cnt = int(cnt_t)
                sl = slice(pos, pos + cnt)
                pos += cnt
                if cnt <= n_draws_do:
                    bra_parts.append(w_bra[sl])
                    dst_parts.append(w_dst[sl])
                    w_parts.append(w_val[sl])
                else:
                    ab_r = w_abs[sl]
                    w_sum = float(ab_r.sum().item())
                    if w_sum <= 0.0:
                        continue
                    probs = ab_r / w_sum
                    draws = torch.multinomial(
                        probs, num_samples=n_draws_do, replacement=True, generator=generator
                    )
                    u_idx, u_cnt = torch.unique(draws, return_counts=True)
                    sel_v = w_val[sl][u_idx]
                    sel_a = ab_r[u_idx]
                    # Unbiased Horvitz-Thompson weight: (c / n_draws) * W_sum * (H / |H|)
                    scale = (
                        u_cnt.to(torch.float64) * (w_sum / float(n_draws_do))
                    ) / sel_a.clamp_min(1e-300)
                    eff_w = sel_v * scale.to(work_dtype)
                    bra_parts.append(
                        torch.full((len(u_idx),), int(r_id), dtype=torch.int64, device=device)
                    )
                    dst_parts.append(w_dst[sl][u_idx])
                    w_parts.append(eff_w)

        if not bra_parts:
            return d_mat

        all_bra = torch.cat(bra_parts, dim=0)
        all_dst = torch.cat(dst_parts, dim=0)
        all_w = torch.cat(w_parts, dim=0)

        uniq_dst, inv = torch.unique(all_dst, dim=0, return_inverse=True)
        b_uniq = torch.zeros((len(uniq_dst), dim_tot), dtype=work_dtype, device=device)

        if anc_sparse is not None and anc_sparse.n_cols > 0:
            ab = anc_sparse.to(device)
            a_u, _ = ab.lookup(uniq_dst)
            b_uniq[:, slices["anchor"]] = a_u.to(work_dtype)

        for sl_key, m_list, ls_vec in (
            ("extra", extra_mods, extra_log_scales),
            ("extra_anchor", extra_anc_mods, extra_anc_log_scales),
        ):
            if m_list and sl_key in slices:
                off = 0
                e_parts: list[torch.Tensor] = []
                for m in m_list:
                    km = int(getattr(m, "n_states", 1))
                    ls_m = ls_vec[off : off + km].to(device) if ls_vec is not None else 0.0
                    e_parts.append(
                        evaluate_raw_columns(m, uniq_dst, ls_m, chunk_size=self.chunk_size).to(
                            work_dtype
                        )
                    )
                    off += km
                b_uniq[:, slices[sl_key]] = torch.cat(e_parts, dim=1)

        f_u = evaluate_raw_columns(
            frozen_net, uniq_dst, net_log_scales, chunk_size=self.chunk_size
        ).to(work_dtype)
        b_uniq[:, slices["net"]] = f_u

        # Accumulate into d_mat in chunks to keep peak memory bounded
        edge_chunk = 32768
        n_edges = len(all_bra)
        for e0 in range(0, n_edges, edge_chunk):
            e1 = min(n_edges, e0 + edge_chunk)
            contrib = all_w[e0:e1, None] * b_uniq[inv[e0:e1]]
            d_mat.index_add_(0, all_bra[e0:e1], contrib)

        return d_mat

    @torch.no_grad()
    def _evaluate_candidates_on_panel(
        self,
        candidates: dict[str, RefinedWavefunction],
        prior: _DefensiveFermionPrior,
        *,
        c_shift: float,
        n_centers: int,
        n_groups: int,
        seed: int,
        panel_role: str,
        device: torch.device,
        compute_residual: bool = False,
        compute_spin: bool = False,
    ) -> dict[str, Any]:
        """Evaluate frozen candidates simultaneously on a common defensive panel with group jackknife."""
        t0 = perf_counter()
        per_group = max(16, n_centers // max(n_groups, 1))
        names = list(candidates.keys())
        m = next(iter(candidates.values())).n_roots
        spin_op = SpinSquaredOperator(self.space) if compute_spin else None

        # Calibrate per-candidate scale tau_k = E_pi[|X_k|^2 / pi] ~ Z_k on an independent pilot
        x_pil = prior.sample(
            min(512, max(128, per_group)),
            _make_gen(device, _derive_seed(seed, f"{panel_role}_pilot")),
        )
        pi_pil = prior.prob(x_pil).clamp_min(1e-300)
        taus: dict[str, float] = {}
        for k, wf in candidates.items():
            amp = wf.amplitude_matrix(x_pil)
            sq = amp.abs().square().mean(dim=1).to(torch.float64)
            tk = float((sq / pi_pil).mean().item())
            taus[k] = tk if (tk > 0.0 and np.isfinite(tk)) else 1.0

        def _common_density(xq: torch.Tensor) -> torch.Tensor:
            acc = torch.zeros(len(xq), dtype=torch.float64, device=device)
            for k, wf in candidates.items():
                sq = wf.amplitude_matrix(xq).abs().square().mean(dim=1).to(torch.float64)
                acc = acc + sq / taus[k]
            return acc / float(len(candidates))

        # Per-group frozen-column moments [G, m]
        num_e = {k: np.zeros((n_groups, m), dtype=np.float64) for k in names}
        den_e = {k: np.zeros((n_groups, m), dtype=np.float64) for k in names}
        hh_c = {k: np.zeros((n_groups, m), dtype=np.float64) for k in names}
        xha_c = {k: np.zeros((n_groups, m), dtype=np.float64) for k in names}
        xhb_c = {k: np.zeros((n_groups, m), dtype=np.float64) for k in names}
        s2_num = {k: np.zeros((n_groups, m), dtype=np.float64) for k in names}
        # Chain-ordered per-step numerator & denominator traces [G, nc_g, n_waves] for real Rhat/ESS
        nc_g = (
            min(max(2, self.n_chains), max(2, per_group // 4))
            if per_group >= 8
            else max(1, per_group)
        )
        n_waves_g = per_group // nc_g
        trace_num: dict[str, list[np.ndarray]] = {k: [] for k in names}
        trace_den: dict[str, list[np.ndarray]] = {k: [] for k in names}
        acc_rates: list[float] = []

        for g_idx in range(n_groups):
            uniq_x, counts, s_val, _, _, tr = _sample_defensive_mh(
                prior,
                _common_density,
                n_samples=per_group,
                n_chains=nc_g,
                n_discard=max(64, self.n_discard),
                thin=self.thin,
                alpha=self.alpha,
                gen=_make_gen(device, _derive_seed(seed, f"{panel_role}_sample", g_idx)),
                return_trace=True,
            )
            acc_rates.append(float(tr["accept_rate"]))
            inv_idx = tr["inv"]
            nw_act = int(tr["n_waves"])
            nc_act = int(tr["n_chains"])
            n_full_tr = nw_act * nc_act
            w_uniq = 1.0 / s_val.clamp_min(1e-300)
            w = counts.to(torch.float64) * w_uniq
            act_seed_a = _derive_seed(seed, f"{panel_role}_act_a", g_idx)
            act_seed_b = _derive_seed(seed, f"{panel_role}_act_b", g_idx)

            for k, wf in candidates.items():
                if compute_residual:
                    X, HXa, HXb = _evaluate_refined_action_pair(
                        wf,
                        self.H,
                        uniq_x,
                        method=self.method,
                        threshold=self.threshold,
                        n_draws=self.n_draws,
                        gen_a=_make_gen(device, act_seed_a),
                        gen_b=_make_gen(device, act_seed_b),
                        chunk_size=self.chunk_size,
                    )
                    HX = 0.5 * (HXa + HXb)
                else:
                    X, HX = _evaluate_refined_action(
                        wf,
                        self.H,
                        uniq_x,
                        method=self.method,
                        threshold=self.threshold,
                        n_draws=self.n_draws,
                        generator=_make_gen(device, act_seed_a),
                        chunk_size=self.chunk_size,
                    )
                    HXa = HXb = HX

                d_per_u = w_uniq[:, None] * (X.conj() * X).real.to(torch.float64)  # [U, m]
                hx_sh = HX - c_shift * X
                n_per_u = w_uniq[:, None] * (X.conj() * hx_sh).real.to(torch.float64)  # [U, m]
                d_w = counts.to(torch.float64)[:, None] * d_per_u
                n_w = counts.to(torch.float64)[:, None] * n_per_u
                den_e[k][g_idx] = d_w.sum(dim=0).detach().cpu().numpy()
                num_e[k][g_idx] = n_w.sum(dim=0).detach().cpu().numpy()

                if n_full_tr > 0 and nw_act >= 1:
                    # Reconstruct [nc_act, nw_act] chain-ordered per-step series via inverse index
                    inv_tr = inv_idx[:n_full_tr]
                    tr_d = (
                        d_per_u.mean(dim=1)[inv_tr].reshape(nw_act, nc_act).T.detach().cpu().numpy()
                    )
                    tr_n = (
                        n_per_u.mean(dim=1)[inv_tr].reshape(nw_act, nc_act).T.detach().cpu().numpy()
                    )
                    trace_den[k].append(tr_d)
                    trace_num[k].append(tr_n)

                if compute_residual:
                    # Raw shifted cross-moments for unbiased leave-one-group-out cross-fitted R^2
                    ra_sh = HXa - c_shift * X
                    rb_sh = HXb - c_shift * X
                    hh_c[k][g_idx] = (
                        (w[:, None] * (ra_sh.conj() * rb_sh).real.to(torch.float64))
                        .sum(dim=0)
                        .detach()
                        .cpu()
                        .numpy()
                    )
                    xha_c[k][g_idx] = (
                        (w[:, None] * (X.conj() * ra_sh).real.to(torch.float64))
                        .sum(dim=0)
                        .detach()
                        .cpu()
                        .numpy()
                    )
                    xhb_c[k][g_idx] = (
                        (w[:, None] * (X.conj() * rb_sh).real.to(torch.float64))
                        .sum(dim=0)
                        .detach()
                        .cpu()
                        .numpy()
                    )

                if spin_op is not None:
                    _, S2X = _evaluate_refined_action(
                        wf,
                        spin_op,
                        uniq_x,
                        method="exact",
                        threshold=0.0,
                        n_draws=0,
                        chunk_size=self.chunk_size,
                    )
                    s2_num[k][g_idx] = (
                        (w[:, None] * (X.conj() * S2X).real.to(torch.float64))
                        .sum(dim=0)
                        .detach()
                        .cpu()
                        .numpy()
                    )

        # Summarize per-candidate energies, real chain diagnostics, quality gates, & jackknife tables
        fac = (n_groups - 1.0) / float(n_groups)
        cand_out: dict[str, dict[str, Any]] = {}
        jk_E: dict[str, np.ndarray] = {}
        full_E: dict[str, np.ndarray] = {}

        for k in names:
            tot_d = den_e[k].sum(axis=0)
            tot_n = num_e[k].sum(axis=0)
            loo_d = tot_d[None, :] - den_e[k]  # [G, m]
            if not (
                np.all(tot_d > 0)
                and np.all(loo_d > 0)
                and np.isfinite(tot_d).all()
                and np.isfinite(tot_n).all()
            ):
                cand_out[k] = {
                    "status": "unresolved",
                    "quality_issues": ["nonpositive_or_nonfinite_denominator"],
                    "energies_Eh": [float("nan")] * m,
                }
                full_E[k] = np.full(m, np.nan)
                jk_E[k] = np.full((n_groups, m), np.nan)
                continue
            e_full = c_shift + tot_n / tot_d
            jk = c_shift + (tot_n[None, :] - num_e[k]) / loo_d
            full_E[k] = e_full
            jk_E[k] = jk
            se_e = 1000.0 * np.sqrt(
                fac * np.sum((jk - jk.mean(axis=0, keepdims=True)) ** 2, axis=0)
            )
            max_mass = float(np.max(den_e[k].sum(axis=1) / max(float(tot_d.sum()), 1e-300)))

            # Real chain-level split-Rhat and chain ESS on the energy-ratio influence series
            # u_{c,t} = n_{c,t} - (E_mean - c_shift) * d_{c,t}
            rhat_val: float | None = None
            ess_val: float | None = None
            diag_status = "insufficient_samples_per_chain"
            if trace_num[k] and len(trace_num[k]) == n_groups:
                tr_n_all = np.concatenate(trace_num[k], axis=0)  # [G*nc, nw]
                tr_d_all = np.concatenate(trace_den[k], axis=0)
                delta_mean = float(tot_n.sum() / max(float(tot_d.sum()), 1e-300))
                infl = tr_n_all - delta_mean * tr_d_all
                rhat_val, ess_val, diag_status = _chain_split_rhat_and_ess(infl)

            quality_issues: list[str] = []
            if not (np.isfinite(e_full).all() and np.isfinite(se_e).all()):
                quality_issues.append("nonfinite_energy_or_se")
            if max_mass > self.max_group_mass:
                quality_issues.append(f"weight_concentration({max_mass:.3f}>{self.max_group_mass})")
            if rhat_val is not None and (not np.isfinite(rhat_val) or rhat_val > self.max_rhat):
                quality_issues.append(f"poor_mixing_rhat({rhat_val:.3f}>{self.max_rhat})")
            if ess_val is not None and ess_val < self.min_ess:
                quality_issues.append(f"low_chain_ess({ess_val:.1f}<{self.min_ess})")

            entry: dict[str, Any] = {
                "status": "unresolved" if quality_issues else "ok",
                "quality_issues": quality_issues,
                "energies_Eh": [float(v) for v in e_full],
                "se_mEh": [float(v) for v in se_e],
                "mean_energy_Eh": float(e_full.mean()),
                "max_group_mass": max_mass,
                "ess": ess_val,
                "rhat": rhat_val,
                "chain_diag_status": diag_status,
                "n_waves_per_chain": int(n_waves_g),
                "mean_accept_rate": float(np.mean(acc_rates)) if acc_rates else float("nan"),
            }
            if m > 1:
                j_val = float(e_full[1:].mean())
                jk_j = jk[:, 1:].mean(axis=1)
                entry["excited_centroid_Eh"] = j_val
                entry["excited_centroid_se_mEh"] = float(
                    1000.0 * np.sqrt(fac * np.sum((jk_j - jk_j.mean()) ** 2))
                )
            if compute_residual:
                # Strictly out-of-group cross-fitted energy delta_{-g} = (tot_n - n_g)/(tot_d - d_g)
                delta_loo = (tot_n[None, :] - num_e[k]) / loo_d  # [G, m]
                c_num_cf = hh_c[k] - delta_loo * (xha_c[k] + xhb_c[k]) + (delta_loo**2) * den_e[k]
                tot_c = c_num_cf.sum(axis=0)
                r2 = tot_c / tot_d
                jk_r2 = (tot_c[None, :] - c_num_cf) / loo_d
                se_r2 = np.sqrt(
                    fac * np.sum((jk_r2 - jk_r2.mean(axis=0, keepdims=True)) ** 2, axis=0)
                )
                entry["r2_signed_Eh2"] = [float(v) for v in r2]
                entry["r2_se_Eh2"] = [float(v) for v in se_r2]
                entry["r2_definition"] = "cross_fitted_variance_cross_replica"
            if compute_spin:
                tot_s2 = s2_num[k].sum(axis=0)
                s2 = tot_s2 / tot_d
                jk_s2 = (tot_s2[None, :] - s2_num[k]) / loo_d
                se_s2 = np.sqrt(
                    fac * np.sum((jk_s2 - jk_s2.mean(axis=0, keepdims=True)) ** 2, axis=0)
                )
                t95 = float(student_t.ppf(0.95, max(n_groups - 1, 1)))
                entry["s2_mean"] = [float(v) for v in s2]
                entry["s2_se"] = [float(v) for v in se_s2]
                entry["s2_upper"] = [float(max(0.0, v)) for v in (s2 + t95 * se_s2)]
            cand_out[k] = entry

        # Paired differences between all ordered candidate pairs (a - b: positive => b is lower energy!)
        paired: dict[str, dict[str, Any]] = {}
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                if cand_out[a]["status"] != "ok" or cand_out[b]["status"] != "ok":
                    paired[f"{a}_minus_{b}"] = {"status": "unresolved"}
                    continue
                diff_roots = 1000.0 * (full_E[a] - full_E[b])
                jk_diff = 1000.0 * (jk_E[a] - jk_E[b])
                se_roots = np.sqrt(
                    fac * np.sum((jk_diff - jk_diff.mean(axis=0, keepdims=True)) ** 2, axis=0)
                )
                # Primary objective: E0 for single-state, excited centroid J for multi-state
                if m == 1:
                    g_main = float(diff_roots[0])
                    se_main = float(se_roots[0])
                else:
                    g_main = float(diff_roots[1:].mean())
                    jk_j = jk_diff[:, 1:].mean(axis=1)
                    se_main = float(np.sqrt(fac * np.sum((jk_j - jk_j.mean()) ** 2)))
                # GS drift (positive means b is HIGHER energy than a -> degradation)
                gs_drift = float(-diff_roots[0])
                gs_drift_se = float(se_roots[0])
                paired[f"{a}_minus_{b}"] = {
                    "status": "ok",
                    "gain_mEh": g_main,
                    "se_gain_mEh": se_main,
                    "root_gains_mEh": [float(v) for v in diff_roots],
                    "root_se_mEh": [float(v) for v in se_roots],
                    "gs_drift_mEh": gs_drift,
                    "gs_drift_se_mEh": gs_drift_se,
                    "groups": n_groups,
                }

        _sync(device)
        return {
            "panel_id": f"{panel_role}_{seed}",
            "n_groups": n_groups,
            "per_group": per_group,
            "candidates": cand_out,
            "paired": paired,
            "seconds": perf_counter() - t0,
        }

    @torch.no_grad()
    def solve(
        self,
        state: Any,
        *,
        anchors: SparseBasis | nn.Module | Sequence[nn.Module] | None = None,
        n_roots: int | None = None,
        seed: int = 0,
        exact: bool | None = None,
    ) -> ModelSpaceRefinementResult:
        """Refine a frozen variational state using the configured model space and optional anchors."""
        t_total0 = perf_counter()
        raw_mod, device, is_fullsum = _refinement_input(state, self.space)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        n_net_cols = int(getattr(raw_mod, "n_states", 1))
        m = n_net_cols if n_roots is None else int(n_roots)
        if m < 1 or m > n_net_cols:
            raise ValueError(f"n_roots={m} must be in [1, {n_net_cols}] for supplied state")

        # 1. Immediately freeze a single deep-copied snapshot (zero side-effects on caller!)
        frozen_net = freeze_wavefunction_module(raw_mod)
        net_log_scales = torch.zeros(n_net_cols, dtype=torch.float64, device=device)

        # Normalize reference and anchors into SparseBasis or separate extra nn.Module lists
        ref_sparse: SparseBasis | None = None
        anc_sparse: SparseBasis | None = None
        extra_ref_mods: list[nn.Module] = []
        extra_anc_mods: list[nn.Module] = []
        if isinstance(self.reference, SparseBasis):
            if not _same_space(self.space, self.reference.space):
                raise ValueError("reference SparseBasis Space does not match Hamiltonian Space")
            ref_sparse = self.reference.to(device)
        elif isinstance(self.reference, nn.Module):
            extra_ref_mods.append(freeze_wavefunction_module(self.reference))
        elif self.reference is not None:
            for item in self.reference:
                if not isinstance(item, nn.Module):
                    raise TypeError("reference sequence must contain nn.Module instances")
                extra_ref_mods.append(freeze_wavefunction_module(item))

        if isinstance(anchors, SparseBasis):
            if not _same_space(self.space, anchors.space):
                raise ValueError("anchors SparseBasis Space does not match Hamiltonian Space")
            anc_sparse = anchors.to(device)
        elif isinstance(anchors, nn.Module):
            extra_anc_mods.append(freeze_wavefunction_module(anchors))
        elif anchors is not None:
            for item in anchors:
                if not isinstance(item, nn.Module):
                    raise TypeError("anchors sequence must contain nn.Module instances")
                extra_anc_mods.append(freeze_wavefunction_module(item))

        extra_ref_log_scales = (
            torch.zeros(
                sum(int(getattr(em, "n_states", 1)) for em in extra_ref_mods),
                dtype=torch.float64,
                device=device,
            )
            if extra_ref_mods
            else None
        )
        extra_anc_log_scales = (
            torch.zeros(
                sum(int(getattr(em, "n_states", 1)) for em in extra_anc_mods),
                dtype=torch.float64,
                device=device,
            )
            if extra_anc_mods
            else None
        )

        # Center shift c_shift from T's exact H_DD (or 0.0 if no sparse T)
        t_build0 = perf_counter()
        if ref_sparse is not None and ref_sparse.n_rows > 0:
            _, c_shift = self._build_ref_hdd(ref_sparse, device)
        else:
            c_shift = 0.0
        t_build_s = perf_counter() - t_build0

        use_exact = is_fullsum if exact is None else bool(exact)
        if use_exact and int(self.space.index.dimension) > 100000:
            raise RuntimeError(
                f"exact mode forbidden on large Hilbert space dim={int(self.space.index.dimension)}"
            )

        # 2. Panel A: assemble joint moments ONCE and extract nested subblocks
        t_a0 = perf_counter()
        prior_ref_row: torch.Tensor | None = None
        if not use_exact and ref_sparse is not None and ref_sparse.n_rows > 0:
            # Center the defensive excitation ladder on the highest-amplitude core determinant
            f_core = evaluate_raw_columns(
                frozen_net, ref_sparse.rows, net_log_scales, chunk_size=self.chunk_size
            )
            core_sq = f_core.abs().square().mean(dim=1)
            best_i = int(torch.argmax(core_sq).item()) if bool((core_sq > 0).any()) else 0
            prior_ref_row = ref_sparse.rows[best_i]
        prior = (
            None
            if use_exact
            else _DefensiveFermionPrior(
                self.space,
                core_rows=ref_sparse.rows if ref_sparse is not None else None,
                core_keys=ref_sparse.keys if ref_sparse is not None else None,
                ref_row=prior_ref_row,
                device=device,
            )
        )
        if use_exact:
            S_all, K_all, slices = self._assemble_exact_moments(
                ref_sparse=ref_sparse,
                anc_sparse=anc_sparse,
                frozen_net=frozen_net,
                net_log_scales=net_log_scales,
                extra_mods=extra_ref_mods,
                extra_log_scales=extra_ref_log_scales,
                extra_anc_mods=extra_anc_mods,
                extra_anc_log_scales=extra_anc_log_scales,
                c_shift=c_shift,
                device=device,
            )
            a_diag: dict[str, Any] = {"mode": "exact", "dim": int(self.space.index.dimension)}
        else:
            assert prior is not None
            S_all, K_all, slices, a_diag = self._assemble_mc_moments_a(
                ref_sparse=ref_sparse,
                anc_sparse=anc_sparse,
                frozen_net=frozen_net,
                net_log_scales=net_log_scales,
                extra_mods=extra_ref_mods,
                extra_log_scales=extra_ref_log_scales,
                extra_anc_mods=extra_anc_mods,
                extra_anc_log_scales=extra_anc_log_scales,
                prior=prior,
                c_shift=c_shift,
                seed=seed,
                device=device,
            )
        t_a_s = perf_counter() - t_a0

        # Define nested candidate index subsets (strictly separating reference vs anchor modules!)
        net_idx = list(range(slices["net"].start, slices["net"].stop))
        ref_idx = list(range(slices["ref"].start, slices["ref"].stop)) if "ref" in slices else []
        ext_ref_idx = (
            list(range(slices["extra"].start, slices["extra"].stop)) if "extra" in slices else []
        )
        anc_idx = (
            list(range(slices["anchor"].start, slices["anchor"].stop)) if "anchor" in slices else []
        )
        ext_anc_idx = (
            list(range(slices["extra_anchor"].start, slices["extra_anchor"].stop))
            if "extra_anchor" in slices
            else []
        )

        subspaces: list[tuple[str, list[int]]] = [("bare", net_idx)]
        if ref_idx or ext_ref_idx:
            subspaces.append(("reference", ref_idx + ext_ref_idx + net_idx))
        if anc_idx or ext_anc_idx:
            subspaces.append(
                ("reference_anchor", ref_idx + anc_idx + ext_ref_idx + ext_anc_idx + net_idx)
            )

        a_fits: dict[str, dict[str, Any]] = {}
        candidates: dict[str, RefinedWavefunction] = {}
        dim_all = S_all.shape[0]
        outer_unestimated = bool(a_diag.get("outer_unestimated", False))

        for name, idxs in subspaces:
            if outer_unestimated:
                a_fits[name] = {"status": "unresolved", "reason": "outer_space_unestimated"}
                continue
            idx_arr = np.array(idxs, dtype=np.int64)
            bare_pos = [idxs.index(bi) for bi in net_idx]
            fit = _solve_balanced_subspace_ritz(
                S_all[np.ix_(idx_arr, idx_arr)],
                K_all[np.ix_(idx_arr, idx_arr)],
                c_shift,
                m,
                bare_indices=bare_pos,
                rank_tol=self.rank_tol,
            )
            a_fits[name] = {
                k: (v.tolist() if isinstance(v, np.ndarray) else v)
                for k, v in fit.items()
                if k != "coeffs"
            }
            if fit["status"] == "ok":
                c_embed = np.zeros((dim_all, m), dtype=fit["coeffs"].dtype)
                c_embed[idx_arr, :] = fit["coeffs"]
                if name == "bare":
                    cand_extras: list[nn.Module] = []
                    cand_ext_ls: torch.Tensor | None = None
                    cand_ext_keys: tuple[str, ...] = ()
                elif name == "reference":
                    cand_extras = list(extra_ref_mods)
                    cand_ext_ls = extra_ref_log_scales
                    cand_ext_keys = ("extra",) if extra_ref_mods else ()
                else:
                    cand_extras = list(extra_ref_mods) + list(extra_anc_mods)
                    ls_parts = [
                        t for t in (extra_ref_log_scales, extra_anc_log_scales) if t is not None
                    ]
                    cand_ext_ls = torch.cat(ls_parts, dim=0) if ls_parts else None
                    cand_ext_keys = tuple(
                        k
                        for k, ml in (("extra", extra_ref_mods), ("extra_anchor", extra_anc_mods))
                        if ml
                    )
                candidates[name] = self._build_candidate_wf(
                    n_roots=m,
                    coeffs=c_embed,
                    slices=slices,
                    ref_sparse=ref_sparse if name != "bare" else None,
                    anc_sparse=anc_sparse if name == "reference_anchor" else None,
                    frozen_net=frozen_net,
                    net_log_scales=net_log_scales,
                    extra_mods=cand_extras,
                    extra_log_scales=cand_ext_ls,
                    extra_slice_keys=cand_ext_keys,
                    device=device,
                    label=name,
                    metadata={
                        "seed": seed,
                        "c_shift": c_shift,
                        "a_energies_Eh": fit["energies_Eh"].tolist(),
                    },
                )

        # Construct fallback original_state (exact bare-head Ritz if ok, else raw identity heads)
        if "bare" in candidates:
            orig_wf = candidates["bare"]
        else:
            id_c = np.zeros((dim_all, m), dtype=np.float64)
            for r in range(m):
                id_c[net_idx[r], r] = 1.0
            orig_wf = self._build_candidate_wf(
                n_roots=m,
                coeffs=id_c,
                slices=slices,
                ref_sparse=None,
                anc_sparse=None,
                frozen_net=frozen_net,
                net_log_scales=net_log_scales,
                extra_mods=(),
                extra_log_scales=None,
                device=device,
                label="bare_identity",
                metadata={"seed": seed},
            )
            candidates["bare"] = orig_wf

        # 3. Panel V (selection) & Panel B (independent final report)
        selected = "bare"
        status: RefinementStatus = "no_gain"
        reason = (
            "no_refinement_basis_provided"
            if len(subspaces) == 1
            else "no_statistically_resolvable_gain"
        )
        v_sel: dict[str, Any] = {}
        b_aud: dict[str, Any] = {}

        if use_exact:
            # Exact deterministic selection by numerical tolerance (no fake MC SE)
            v_sel = {"mode": "exact", "candidates": {k: a_fits[k] for k in a_fits}}
            b_aud = {"mode": "exact", "candidates": {k: a_fits[k] for k in a_fits}}
            e_bare = (
                np.asarray(a_fits["bare"]["energies_Eh"])
                if a_fits["bare"]["status"] == "ok"
                else None
            )
            if e_bare is None:
                status, reason = "invalid", "bare_subspace_invalid"
            elif "reference" in candidates:
                e_ref = np.asarray(a_fits["reference"]["energies_Eh"])
                j_bare = float(e_bare[0]) if m == 1 else float(e_bare[1:].mean())
                j_ref = float(e_ref[0]) if m == 1 else float(e_ref[1:].mean())
                gs_drift_ref = 1000.0 * float(e_ref[0] - e_bare[0])
                if (
                    j_bare - j_ref
                ) > self.exact_tol_Eh and gs_drift_ref <= self.gs_drift_tol_mEh + 1e-9:
                    selected = "reference"
                    status = "accepted"
                    reason = "exact_variational_improvement"
                if "reference_anchor" in candidates:
                    e_anc = np.asarray(a_fits["reference_anchor"]["energies_Eh"])
                    j_anc = float(e_anc[0]) if m == 1 else float(e_anc[1:].mean())
                    j_cur = j_ref if selected == "reference" else j_bare
                    gs_drift_anc = 1000.0 * float(e_anc[0] - e_bare[0])
                    if (
                        j_cur - j_anc
                    ) > self.exact_tol_Eh and gs_drift_anc <= self.gs_drift_tol_mEh + 1e-9:
                        selected = "reference_anchor"
                        status = "accepted"
                        reason = "exact_variational_improvement_with_anchor"
        else:
            assert prior is not None
            if len(candidates) == 1:
                status = "unresolved" if len(subspaces) > 1 else "no_gain"
                reason = (
                    "all_refinement_candidates_unresolved_on_A"
                    if len(subspaces) > 1
                    else "bare_only"
                )
            else:
                v_sel = self._evaluate_candidates_on_panel(
                    candidates,
                    prior,
                    c_shift=c_shift,
                    n_centers=self.n_centers_v,
                    n_groups=self.v_groups,
                    seed=_derive_seed(seed, "V_panel"),
                    panel_role="V",
                    device=device,
                    compute_residual=False,
                    compute_spin=self.compute_spin,
                )
                # Family-wise one-sided Bonferroni critical value across all planned tests on V
                n_tests = 1 + (2 if "reference_anchor" in candidates else 0)
                t_crit = float(
                    student_t.ppf(
                        1.0 - self.family_alpha / float(n_tests), max(self.v_groups - 1, 1)
                    )
                )
                v_sel["bonferroni_tests"] = n_tests
                v_sel["t_crit"] = t_crit

                def _passes_pair(a: str, b: str) -> tuple[bool, str]:
                    p = v_sel["paired"].get(f"{a}_minus_{b}", {})
                    if p.get("status") != "ok":
                        return False, "unresolved"
                    lcb = p["gain_mEh"] - t_crit * p["se_gain_mEh"]
                    gs_ub = p["gs_drift_mEh"] + t_crit * p["gs_drift_se_mEh"]
                    if not (np.isfinite(lcb) and np.isfinite(gs_ub)):
                        return False, "nonfinite"
                    if lcb <= 0.0:
                        return False, f"no_gain(lcb={lcb:+.3f})"
                    if m > 1 and gs_ub > self.gs_drift_tol_mEh:
                        return False, f"gs_drift_exceeded(ub={gs_ub:+.3f}>{self.gs_drift_tol_mEh})"
                    return True, f"accepted(lcb={lcb:+.3f})"

                if "reference" in candidates:
                    ok_r, msg_r = _passes_pair("bare", "reference")
                    if ok_r:
                        selected = "reference"
                        status = "accepted"
                        reason = f"reference_{msg_r}"
                    else:
                        status = "unresolved" if msg_r == "unresolved" else "no_gain"
                        reason = f"reference_{msg_r}"

                if "reference_anchor" in candidates:
                    ok_ab, msg_ab = _passes_pair("bare", "reference_anchor")
                    if "reference" in candidates:
                        ok_ar, msg_ar = _passes_pair("reference", "reference_anchor")
                        if ok_ab and ok_ar:
                            selected = "reference_anchor"
                            status = "accepted"
                            reason = f"reference_anchor_beats_both({msg_ab};{msg_ar})"
                        elif (
                            selected == "bare"
                            and ok_ab
                            and v_sel["candidates"].get("reference", {}).get("status") != "ok"
                        ):
                            # Per Section 6.4: if NT itself is unresolved, anchor increment is unresolved
                            status = "unresolved"
                            reason = "reference_unresolved_anchor_increment_unresolved"
                    elif ok_ab:
                        selected = "reference_anchor"
                        status = "accepted"
                        reason = f"reference_anchor_{msg_ab}"

            # 4. Panel B: fresh independent final report (never re-selects or re-fits!)
            b_aud = self._evaluate_candidates_on_panel(
                candidates,
                prior,
                c_shift=c_shift,
                n_centers=self.n_centers_b,
                n_groups=self.b_groups,
                seed=_derive_seed(seed, "B_panel"),
                panel_role="B",
                device=device,
                compute_residual=self.compute_residual,
                compute_spin=self.compute_spin,
            )
            if b_aud["candidates"].get(selected, {}).get("status") != "ok":
                selected = "bare"
                status = "unresolved"
                reason = "b_audit_failed_fallback_to_bare"

        peak_alloc = (
            int(torch.cuda.max_memory_allocated(device)) / (1024.0**2)
            if device.type == "cuda"
            else 0.0
        )
        peak_resv = (
            int(torch.cuda.max_memory_reserved(device)) / (1024.0**2)
            if device.type == "cuda"
            else 0.0
        )

        return ModelSpaceRefinementResult(
            state=candidates[selected],
            original_state=orig_wf,
            candidate_states=candidates,
            selected=selected,
            status=status,
            reason=reason,
            a_fits={"diagnostics": a_diag, "subspaces": a_fits},
            v_selection=v_sel,
            b_audit=b_aud,
            costs={
                "t_build_s": t_build_s,
                "a_fit_s": t_a_s,
                "v_select_s": float(v_sel.get("seconds", 0.0)),
                "b_audit_s": float(b_aud.get("seconds", 0.0)),
                "total_s": perf_counter() - t_total0,
                "peak_gpu_alloc_MiB": peak_alloc,
                "peak_gpu_reserved_MiB": peak_resv,
            },
            metadata={
                "seed": int(seed),
                "n_roots": m,
                "n_network_heads": n_net_cols,
                "exact": use_exact,
                "c_shift_Eh": c_shift,
                "input_model_digest": _module_digest(frozen_net),
                "selected_deploy_digest": candidates[selected].deploy_digest(),
                "original_deploy_digest": orig_wf.deploy_digest(),
            },
        )
