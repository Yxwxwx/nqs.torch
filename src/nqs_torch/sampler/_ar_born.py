"""Pure determinant Born tuples from independently normalized autoregressive columns."""

from math import exp, isfinite, lgamma, log, sqrt
from operator import index
from typing import Literal

import torch

from nqs_torch._precision.failure import NumericalValueError, before_collective, coordination_scope
from nqs_torch._wavefunction import _ar_component, _can_sample_ar, amplitude_from_logs
from nqs_torch.distributed import SampleParallel
from nqs_torch.hilbert import Space
from nqs_torch.hilbert._configuration import pack_ids, unique_word_indices
from nqs_torch.linalg import repeated_rows
from nqs_torch.wavefunction import log_born_normalizer, state_columns

from ._autoregressive import AutoregressiveSampler, _Method
from ._batches import TupleBatch, TupleSamplerState
from ._state import _generator_device


def _volume(x, unit):
    """Log acceptance for proposals from the uniform mixture of normalized heads."""
    volume = 2 * torch.linalg.slogdet(unit).logabsdet
    volume.masked_fill_(repeated_rows(x) | repeated_rows(unit, signed=True), -torch.inf)
    if not ((volume <= 1e-10) & ~volume.isnan()).all():
        raise NumericalValueError("nonfinite or superunit determinant acceptance probability")
    return volume.clamp_max(0)


def _normalized_rows(family, x, chunk_size):
    parts = [family(tile) for tile in x.split(chunk_size)]
    logs = torch.cat(parts)
    logs = logs.to(torch.complex128 if logs.is_complex() else torch.float64)
    log_norm2 = (2 * logs.real).logsumexp(-1)
    unit = amplitude_from_logs(logs, 0.5 * log_norm2[:, None])
    if not (log_norm2.isfinite().all() & unit.isfinite().all()):
        raise NumericalValueError("zero or nonfinite AR proposal row")
    return unit, log_norm2


class AutoregressiveBorn:
    """Draw pure Born tuples by rejection or persistent random-row independence MH.

    Supply a family with normalized, independently sampleable state columns.
    Each rank keeps one chain per local tuple in Metropolis mode. A fresh chain
    starts with exact rejection and every call recomputes the current density.
    `max_proposals` bounds the total candidate tuples per local rejection call.
    `proposal_margin` requests additional candidates in units of the estimated
    standard deviation of the accepted count. The first successes are retained.
    """

    mode: Literal["born"] = "born"

    def __init__(
        self,
        *,
        method: Literal["rejection", "metropolis"] = "rejection",
        row_updates: int = 1,
        draw_method: _Method = "iid",
        max_proposals: int | None = None,
        proposal_margin: float = 0.0,
    ):
        if method not in ("rejection", "metropolis") or draw_method not in ("iid", "tree"):
            raise ValueError("expected rejection/metropolis and iid/tree row sampling")
        self.method: str = method
        self.draw_method: _Method = draw_method
        self.row_updates: int = index(row_updates)
        self.max_proposals: int | None = None if max_proposals is None else index(max_proposals)
        self.proposal_margin: float = float(proposal_margin)
        if not isfinite(self.proposal_margin) or self.proposal_margin < 0:
            raise ValueError("proposal_margin must be finite and nonnegative")
        if self.row_updates < 1 or (self.max_proposals is not None and self.max_proposals < 1):
            raise ValueError("row_updates and max_proposals must be positive")
        self.diagnostics: dict[str, str | int | float] = {}

    def checkpoint_config(self) -> dict[str, str | int | float | None]:
        """Return the proposal settings that must match when resuming a chain."""
        return dict(
            method=self.method,
            row_updates=self.row_updates,
            draw_method=self.draw_method,
            max_proposals=self.max_proposals,
            **({"proposal_margin": self.proposal_margin} if self.proposal_margin else {}),
        )

    @torch.no_grad()
    def sample_tuples(
        self,
        space: Space,
        family: torch.nn.Module,
        *,
        n_tuples: int,
        generator: torch.Generator,
        state: TupleSamplerState | None = None,
        parallel: SampleParallel = SampleParallel(),
        chunk_size: int = 4096,
    ) -> tuple[TupleBatch, TupleSamplerState | None]:
        """Return intact tuples and their unnormalized log determinant densities."""
        with coordination_scope(parallel, generator.device):
            return before_collective(
                self._sample, space, family, index(n_tuples), generator, state, index(chunk_size)
            )

    def _sample(self, space, family, n, rng, state, chunk):
        components = state_columns(family)
        if (
            not components
            or len(components) != family.n_states
            or not all(map(_can_sample_ar, components))
        ):
            raise TypeError("pure AR Born sampling requires normalized AR state columns")
        if n < 0 or chunk <= 0:
            raise ValueError("n_tuples must be nonnegative and chunk_size positive")
        if state is not None and self.method == "rejection":
            raise ValueError("rejection sampling has no persistent state")
        device = _generator_device(rng)
        for column in components:
            norm = log_born_normalizer(column, space=space, device=device)
            if norm is not None and (norm.ndim != 0 or float(norm) != 0):
                raise ValueError("AR Born sampling requires individually normalized heads")
        components = tuple(_ar_component(c) for c in components)
        k, sites = len(components), len(space.dims)
        self.diagnostics = dict(
            method=self.method,
            proposed=0,
            passed=0,
            retained=n,
            proposal_rounds=0,
            forward_rows=0,
            physical_rows=0,
            row_proposals=0,
            row_accepted=0,
            row_changed=0,
        )
        if not n:
            x = torch.empty((0, k, sites), dtype=torch.int64, device=device)
            return TupleBatch(
                x, torch.empty(0, device=device, dtype=torch.float64), n_draws_local=0
            ), None
        sampler = AutoregressiveSampler(space, method=self.draw_method, chunk_size=chunk)

        physical = forwarded = 0

        def evaluate(x):
            nonlocal physical, forwarded
            physical += len(x)
            if self.draw_method == "tree":
                bits = max(1, (max(space.dims) - 1).bit_length())
                first, inverse = unique_word_indices(pack_ids(x, bits).T)
                forwarded += len(first)
                self.diagnostics.update(physical_rows=physical, forward_rows=forwarded)
                unit, norm = _normalized_rows(family, x[first], chunk)
                return unit[inverse], norm[inverse]
            forwarded += len(x)
            self.diagnostics.update(physical_rows=physical, forward_rows=forwarded)
            return _normalized_rows(family, x, chunk)

        def propose(size):
            labels = torch.randint(k, (size,), device=device, generator=rng)
            x = labels.new_empty((size, sites))
            for j, column in enumerate(components):
                pos = (labels == j).nonzero().flatten()
                if not len(pos):
                    continue
                batch, _ = sampler.sample(column, n_samples=len(pos), generator=rng)
                rows = batch.configurations
                if batch.counts is not None:
                    # Conditional on the histogram, the iid ordering is uniform.
                    rows = rows.repeat_interleave(batch.counts, dim=0, output_size=len(pos))
                    rows = rows[torch.randperm(len(pos), device=device, generator=rng)]
                x[pos] = rows
            return x, *evaluate(x)

        if state is None:
            x, unit, norm, volume = self._reject(n, k, propose, rng, chunk)
        else:
            x = state.configurations.clone()
            if x.shape != (n, k, sites) or x.device != device:
                raise ValueError("persistent AR Born state must match local tuples and device")
            unit, norm = evaluate(x.flatten(0, 1))
            unit, norm = unit.view(n, k, k), norm.view(n, k)
            volume = _volume(x, unit)
            if not volume.isfinite().all():
                raise NumericalValueError("persistent AR Born chain lost support")

        chain = None
        if self.method == "metropolis":
            proposals, values, norms = propose(n * self.row_updates)
            batch = torch.arange(n, device=device)
            slots = torch.randint(k, (self.row_updates, n), device=device, generator=rng)
            uniform = torch.rand(
                slots.shape, dtype=torch.float64, device=device, generator=rng
            ).log()
            accepted = torch.zeros((), device=device, dtype=torch.int64)
            changed = torch.zeros_like(accepted)
            for t, slot in enumerate(slots):
                sl = slice(t * n, (t + 1) * n)
                xp, up = x.clone(), unit.clone()
                xp[batch, slot] = proposals[sl]
                up[batch, slot] = values[sl]
                trial = _volume(xp, up)
                # Normalizing each row cancels exactly the q(old)/q(new) correction.
                accept = uniform[t] < trial - volume
                accepted += accept.sum()
                changed += (accept & (x[batch, slot] != proposals[sl]).any(1)).sum()
                norm[batch, slot] = torch.where(accept, norms[sl], norm[batch, slot])
                volume = torch.where(accept, trial, volume)
                x = torch.where(accept[:, None, None], xp, x)
                unit = torch.where(accept[:, None, None], up, unit)
            count = int(accepted)
            self.diagnostics.update(
                row_proposals=n * self.row_updates, row_accepted=count, row_changed=int(changed)
            )
            chain = TupleSamplerState(
                x.clone(),
                sweeps=self.row_updates + (state.sweeps if state else 0),
                attempts=n * self.row_updates + (state.attempts if state else 0),
                accepted=count + (state.accepted if state else 0),
            )
        return TupleBatch(
            x,
            volume + norm.sum(1),
            n_draws_local=n,
            chain_ids=None if chain is None else torch.arange(n, device=device),
            time_ids=None if chain is None else x.new_full((n,), chain.sweeps),
        ), chain

    def _reject(self, n, k, propose, rng, chunk):
        limit = self.max_proposals or 256 * n
        rate = exp(lgamma(k + 1) - k * log(k))
        passed = total = rounds = 0
        kept = []
        while passed < n and total < limit:
            # A small surplus avoids whole decoder launches for a few missing tuples.
            need = n - passed
            goal = need + self.proposal_margin * sqrt(need * (1 - rate))
            cap = min(limit - total, max(1, chunk // k))
            size = int(min(cap - 1, goal / max(rate, 1 / limit))) + 1
            rounds += 1
            x, unit, norm = propose(size * k)
            x, unit, norm = x.view(size, k, -1), unit.view(size, k, k), norm.view(size, k)
            volume = _volume(x, unit)
            mask = (
                torch.rand(size, dtype=torch.float64, device=x.device, generator=rng).log() < volume
            )
            take = mask.nonzero().flatten()
            if len(take):
                kept.append(tuple(a[take[: n - passed]] for a in (x, unit, norm, volume)))
            total += size
            passed += len(take)
            rate = max(passed, 1) / total
        self.diagnostics.update(
            proposed=total, passed=passed, retained=min(n, passed), proposal_rounds=rounds
        )
        if passed < n:
            raise NumericalValueError(
                f"AR Born rejection exhausted after {total} proposals ({passed}/{n} tuples)"
            )
        return tuple(torch.cat(group) for group in zip(*kept, strict=True))
