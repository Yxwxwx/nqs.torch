"""Independent random streams and defensive proposals for frozen-state estimates."""

from __future__ import annotations

from hashlib import sha256
from math import comb
from typing import Any, Protocol

import torch
from torch import nn

from nqs_torch._wavefunction import model_device
from nqs_torch.hamiltonian._providers import _ConnectionSource
from nqs_torch.hilbert import Space
from nqs_torch.models._refinement import _lookup_sorted_keys
from nqs_torch.models.multistate import _same_space


class _RefinementOperator(_ConnectionSource, Protocol):
    @property
    def space(self) -> Space: ...


class _ModelState(Protocol):
    @property
    def model(self) -> nn.Module: ...


class _ColumnState(Protocol):
    @property
    def states(self) -> nn.Module: ...


type _RefinementInput = nn.Module | _ModelState | _ColumnState


def _refinement_input(
    state: _RefinementInput, space: Space, *, single: bool = False
) -> tuple[nn.Module, torch.device, bool]:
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
        self.n_sites = len(space.dims)
        self.sector_dim = int(space.index.dimension)
        try:
            bits, ne, two_sz = space.fermion_layout
        except (AttributeError, ValueError):
            bits, ne, two_sz = 0, None, None
        self.is_fermion = False
        if bits == 2 and ne is not None and two_sz is not None:
            self.n_alpha = int((ne + two_sz) // 2)
            self.n_beta = int((ne - two_sz) // 2)
            # Independent spin excitations are normalized only on the complete N, Sz sector.
            self.is_fermion = self.sector_dim == comb(self.n_sites, self.n_alpha) * comb(
                self.n_sites, self.n_beta
            )
        if self.is_fermion:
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
