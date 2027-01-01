"""Metropolis on oriented Kramers representatives with a reversible change of measure."""

from copy import copy
from dataclasses import replace
from math import log
from operator import index
from typing import Any, Literal, Protocol

import torch

from nqs_torch._precision.failure import NumericalValueError, before_collective
from nqs_torch.distributed import SampleParallel
from nqs_torch.hilbert import Space
from nqs_torch.kramers import _check_space, _paired_rows, time_reverse

from ._batches import QuaternionicMeasure, TupleBatch, TupleSamplerState
from ._multistate import _scope
from ._pair_groups import GroupProposals
from .rules import FermionHopRule


def _expand(x):
    return torch.stack((x, time_reverse(x)[0]), 2).flatten(1, 2)


def _representatives(x):
    if x.ndim != 3 or x.shape[1] % 2 or not torch.equal(time_reverse(x[:, ::2])[0], x[:, 1::2]):
        raise ValueError("expected adjacent (x, τx) configuration pairs")
    return x[:, ::2]


def _density(measure, x, logs):
    """Evaluate det modulus in a row gauge. Each representative contributes log r once."""
    lr = (2 * logs.real).logsumexp(-1)
    tilt = -measure.beta * torch.logaddexp(lr, lr.new_tensor(log(measure.row_floor)))
    if x.shape[1] == 1:
        return (lr + tilt).squeeze(1), tilt
    tx, s = time_reverse(x)
    unit = (logs - 0.5 * torch.where(lr.isneginf(), 0.0, lr)[:, :, None]).exp()
    volume = torch.linalg.slogdet(_paired_rows(unit, s)).logabsdet
    same = (x[:, :, None] == x[:, None]).all(-1) | (x[:, :, None] == tx[:, None]).all(-1)
    value = volume + (lr + tilt).sum(1)
    return value.masked_fill(same.triu(1).any((1, 2)), -torch.inf), tilt


def _extra_stream(
    generator: torch.Generator, state: TupleSamplerState | None, tag: int
) -> torch.Generator:
    stream = torch.Generator(device=generator.device)
    if state is not None and state.extra_rng is not None:
        return stream.set_state(state.extra_rng)
    return stream.manual_seed(generator.initial_seed() ^ tag)


class _PairChains(Protocol):
    _group_seeds: tuple[int, ...] = ()
    n_chains: int
    guide_identity: str
    diagnostics: dict[str, Any]

    @property
    def _extra_seed_tag(self) -> int:
        if getattr(self, "fit_multiplier", 1) > 1:
            return 0x40000000
        pilot = getattr(self, "pilot", None)
        return 0x20000000 if pilot and pilot.samples else 0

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
        _warmup: int | None = None,
    ) -> tuple[TupleBatch, TupleSamplerState | None]: ...

    def _check_walkers(self, walkers: TupleSamplerState) -> None:
        """Validate both streams before checkpoint restore mutates live state."""
        if not isinstance(walkers, TupleSamplerState):
            raise ValueError("expected paired tuple walkers")
        extra = getattr(self, "fit_multiplier", 1) - 1
        needs_stream = bool(self._extra_seed_tag)
        if walkers.needs_burn_in:
            extra = 0
            needs_stream = False
        if (walkers.auxiliary is not None) != bool(extra) or (
            walkers.extra_rng is not None
        ) != needs_stream:
            raise ValueError("checkpoint missing or unexpected paired chains or RNG")
        for state, count in ((walkers, 1), (walkers.auxiliary, extra)):
            if state is None:
                continue
            if (
                len(state.configurations) != count * self.n_chains
                or state.guide_identity != self.guide_identity
            ):
                raise ValueError("checkpoint has incompatible paired chain count or guide")
            _representatives(state.configurations)
        if walkers.auxiliary is not None and (
            walkers.auxiliary.needs_burn_in or walkers.auxiliary.sweeps != walkers.sweeps
        ):
            raise ValueError("checkpoint primary and auxiliary chain histories differ")

    def initial_state(
        self, configurations: torch.Tensor, *, device: torch.device | str
    ) -> TupleSamplerState:
        """Install complete paired tuples as cold starts."""
        if len(configurations) not in (1, self.n_chains):
            raise ValueError("expected one tuple or one per chain")
        _representatives(configurations)
        return TupleSamplerState(
            configurations.to(device).expand(self.n_chains, -1, -1).clone(),
            needs_burn_in=True,
            guide_identity=self.guide_identity,
        )

    def warmup_tuples(
        self,
        space: Space,
        family: torch.nn.Module,
        *,
        n_sweeps: int,
        generator: torch.Generator,
        state: TupleSamplerState | None = None,
        parallel: SampleParallel = SampleParallel(),
        chunk_size: int = 4096,
    ) -> tuple[TupleSamplerState | None, dict[str, Any]]:
        """Advance existing walkers without keeping any observations."""
        _, new = self.sample_tuples(
            space,
            family,
            n_tuples=0,
            generator=generator,
            state=state,
            parallel=parallel,
            chunk_size=chunk_size,
            _warmup=index(n_sweeps),
        )
        return new, self.diagnostics.copy()


class QuaternionicMetropolis(_PairChains):
    """Sample |det X| times one (row norm squared + row_floor)^(-beta) per pair.

    Chains are local to each worker. A sweep makes K random-slot proposals per
    chain, mixing symmetric single excitations, uniform rows and whole tuples.
    Re-evaluate the initial density at each call, including after a restart.
    fit_multiplier counts all fitting tuples per primary tuple, including
    the primary itself. Only primary walkers contribute to the action or SR.
    cache_rows reuses unchanged log rows within this call only.
    """

    mode = "quaternionic"

    def __init__(
        self,
        *,
        beta: float = 0.0,
        row_floor: float = 1e-8,
        n_chains: int = 64,
        n_discard: int = 16,
        n_rethermalize: int = 1,
        row_jump: float = 0.2,
        tuple_jump: float = 0.02,
        shape_solver: Literal["legacy", "self_dual"] = "legacy",
        fit_multiplier: int = 1,
        cache_rows: bool = False,
    ):
        if shape_solver not in ("legacy", "self_dual"):
            raise ValueError("shape_solver must be legacy or self_dual")
        if isinstance(fit_multiplier, bool) or index(fit_multiplier) not in (1, 2, 4, 8, 16):
            raise ValueError("fit_multiplier must be 1, 2, 4, 8 or 16")
        if not isinstance(cache_rows, bool):
            raise TypeError("cache_rows must be boolean")
        self.shape_solver: Literal["legacy", "self_dual"] = shape_solver
        self.fit_multiplier = index(fit_multiplier)
        self.cache_rows = cache_rows
        self.measure = QuaternionicMeasure(float(beta), float(row_floor))
        self.guide_identity = self.measure.identity
        self.n_chains = index(n_chains)
        self.n_discard = index(n_discard)
        self.n_rethermalize = index(n_rethermalize)
        self.row_jump = float(row_jump)
        self.tuple_jump = float(tuple_jump)
        if self.n_chains < 1 or min(self.n_discard, self.n_rethermalize) < 0:
            raise ValueError("require positive n_chains and nonnegative warmup sweeps")
        if not 0 <= self.row_jump <= 1 or not 0 < self.tuple_jump <= 1:
            raise ValueError("require 0 <= row_jump <= 1 and 0 < tuple_jump <= 1")
        self.diagnostics: dict[str, Any] = {}

    @staticmethod
    @torch.no_grad()
    def check_support(family: torch.nn.Module, rows: torch.Tensor) -> None:
        """Reject known whole-pair nodes. Probes cannot certify unseen configurations."""
        if getattr(family, "kramers_paired", False) is not True:
            raise ValueError("expected Kramers representatives")
        logs = family(rows)
        if not torch.logsumexp(2 * logs.real, dim=-1).isfinite().all():
            raise NumericalValueError(
                "absent pair support or nonfinite norm; row_floor cannot restore a missing pair"
            )

    def checkpoint_config(self) -> dict[str, object]:
        config: dict[str, object] = dict(
            measure=self.measure.identity,
            n_discard=self.n_discard,
            row_jump=self.row_jump,
            tuple_jump=self.tuple_jump,
        )
        if self.shape_solver != "legacy":
            config["shape_solver"] = self.shape_solver
        if self.fit_multiplier != 1:
            config["fit_multiplier"] = self.fit_multiplier
        if self.cache_rows:
            config["cache_rows"] = True
        return config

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
        _warmup: int | None = None,
    ) -> tuple[TupleBatch, TupleSamplerState | None]:
        """Draw a rank-local batch with full adjacent rows and frozen physical log density."""
        with _scope(parallel, generator.device):
            return before_collective(
                self._pools,
                space,
                family,
                index(n_tuples),
                generator,
                state,
                parallel.rank,
                index(chunk_size),
                _warmup,
            )

    def _pools(self, space, family, count, generator, state, rank, chunk, warmup):
        extra = self.fit_multiplier - 1
        if extra and family.n_states == 2:
            raise ValueError("one Kramers pair has analytic shape; use fit_multiplier=1")
        if self.shape_solver == "self_dual" and family.n_states > 6:
            raise ValueError("self-dual Tyler supports at most three Kramers pairs")
        if (
            state is not None
            and not state.needs_burn_in
            and (
                (state.auxiliary is not None) != bool(extra)
                or (state.extra_rng is not None) != bool(extra)
            )
        ):
            raise ValueError("mismatched auxiliary chains or RNG for fit_multiplier")
        batch, new = self._draw(space, family, count, generator, state, rank, chunk, warmup)
        if not extra:
            return batch, new
        if not (count or warmup):
            return replace(batch, fit_batch=batch), new
        # An independent bank of chains, with the same sweep schedule as the primary.
        aux = copy(self)
        aux.n_chains *= extra
        tag = self._extra_seed_tag
        aux._group_seeds = tuple(s ^ tag for s in self._group_seeds)
        rng = _extra_stream(generator, state, tag)
        fit, walkers = aux._draw(
            space,
            family,
            extra * count,
            rng,
            None if state is None else state.auxiliary,
            rank,
            chunk,
            warmup,
        )
        self.diagnostics.update(auxiliary=aux.diagnostics, fit_multiplier=self.fit_multiplier)
        return replace(batch, fit_batch=fit), replace(
            new, auxiliary=walkers, extra_rng=rng.get_state()
        )

    def _draw(self, space, family, count, generator, state, rank, chunk, warmup):
        d = family.n_states
        k, sites, chains = d // 2, len(space.dims), self.n_chains
        if d % 2 or getattr(family, "kramers_paired", False) is not True:
            raise ValueError("QuaternionicMetropolis requires a paired Kramers family")
        n = _check_space(space, k)
        if count < 0 or chunk < 1 or (warmup is not None and warmup < 0):
            raise ValueError("invalid tuple count, warmup or chunk size")
        device = generator.device
        gid = self.measure.identity
        rev = tuple((id(p), p._version) for p in (*family.parameters(), *family.buffers()))

        def finish(batch, new_state):
            return replace(batch, quaternionic=self.measure, model_revision=rev), new_state

        empty = TupleBatch._empty((d, sites), device, gid)
        if count == 0 and not warmup:
            self.diagnostics = dict(mode=self.mode, n_tuples_local=0, active_chains_local=0)
            return finish(empty, state)

        def random(*shape):
            return torch.rand(shape, device=device, dtype=torch.float64, generator=generator)

        def uniform():
            slots = random(chains, k, sites).topk(n, dim=-1).indices
            return slots.new_zeros((chains, k, sites)).scatter_(2, slots, 1)

        evaluated = 0

        def evaluate(rows):
            nonlocal evaluated
            evaluated += len(rows)
            return torch.cat([family(piece) for piece in rows.split(chunk)]).to(torch.complex128)

        def target(x):
            logs = evaluate(x.flatten(0, 1)).view(chains, k, d)
            return logs, _density(self.measure, x, logs)[0]

        bank = (
            GroupProposals(self._group_seeds, device, chains, k, sites, n)
            if self._group_seeds
            else None
        )
        cold = state is None or state.needs_burn_in
        if state is None:
            x = uniform() if bank is None else bank.start()
        else:
            if state.guide_identity != gid or state.configurations.shape != (chains, d, sites):
                raise ValueError("incompatible Kramers walker measure or shape")
            x = _representatives(state.configurations)
            if cold:
                space.check(x.flatten(0, 1))
        logs, current = target(x)
        # Re-draw nodal starts, never pad or substitute retained observations.
        attempt = 0
        for attempt in range(33):
            invalid = current.isneginf()
            if not invalid.any():
                break
            if attempt == 32:
                raise NumericalValueError(
                    "no full-rank Kramers start after 32 retries; check model rank"
                )
            x = torch.where(
                invalid[:, None, None], uniform() if bank is None else bank.start(invalid), x
            )
            logs, current = target(x)
        if not current.isfinite().all():
            raise NumericalValueError("nonfinite Kramers starting density")
        if k > 1:
            # A dependent family can acquire tiny nonzero volumes through LU roundoff.
            f = (logs - logs.real.amax(-1, keepdim=True)).exp()
            if not (torch.linalg.matrix_rank(_paired_rows(f, time_reverse(x)[1])) == d).any():
                raise NumericalValueError("no full-rank Kramers start; check model rank")
        burn = self.n_discard if cold else self.n_rethermalize
        if warmup is not None:
            burn = warmup
        keep = (count + chains - 1) // chains
        sweeps = burn + keep
        hop = FermionHopRule()
        proposals = bank.proposals(sweeps * k) if bank is not None else iter(())
        ids = torch.arange(chains, device=device)
        slots = torch.arange(k, device=device)
        accepted = torch.zeros(chains, dtype=torch.int64, device=device)
        moved = torch.zeros_like(accepted)
        failed = current.new_zeros((), dtype=torch.bool)
        xs, ls = [], []
        for i in range(sweeps):
            for _ in range(k):
                if bank is None:
                    slot = torch.randint(k, (chains,), device=device, generator=generator)
                    local, _ = hop(space, x[ids, slot], generator=generator)
                    fresh = uniform()
                    whole, row, u = random(3, chains, 1, 1)
                else:
                    slot, src, dst, fresh, u3 = next(proposals)
                    local = bank.hop(x[ids, slot], src, dst)
                    whole, row, u = u3[:, :, None, None]
                change = (slots == slot[:, None])[:, :, None]
                single = torch.where(row < self.row_jump, fresh, local[:, None])
                proposal = torch.where(
                    whole < self.tuple_jump, fresh, torch.where(change, single, x)
                )
                if self.cache_rows and k > 1:
                    # Reuse one compact index for both the gather and the scatter.
                    changed = (change | (whole < self.tuple_jump)).flatten().nonzero().flatten()
                    values = evaluate(proposal.flatten(0, 1).index_select(0, changed))
                    proposed = logs.flatten(0, 1).index_copy(0, changed, values).view_as(logs)
                    trial = _density(self.measure, proposal, proposed)[0]
                else:
                    proposed, trial = target(proposal)
                failed |= (trial.isnan() | trial.isposinf()).any()
                take = u[:, 0, 0].log() < trial - current
                accepted += take
                moved += take & (proposal != x).any((1, 2))
                x = torch.where(take[:, None, None], proposal, x)
                current = torch.where(take, trial, current)
                if self.cache_rows and k > 1:
                    logs = torch.where(take[:, None, None], proposed, logs)
            if i >= burn:
                xs.append(_expand(x))
                ls.append(current)
        if failed:
            raise NumericalValueError("nonfinite Kramers proposal density")
        attempts = chains * k * sweeps
        yes, changes, active = torch.stack(
            (accepted.sum(), moved.sum(), moved.count_nonzero())
        ).tolist()
        new = TupleSamplerState(
            _expand(x), sweeps + (state.sweeps if state is not None else 0), yes, attempts, gid
        )
        self.diagnostics = dict(
            mode=self.mode,
            n_tuples_local=count,
            n_states=d,
            n_chains=chains,
            active_chains_local=chains,
            initial_redraws=attempt,
            sweeps_discarded=burn,
            sweeps_retained=keep,
            row_proposals_local=attempts,
            row_changes_local=changes,
            chains_moved_local=active,
            acceptance_rate=new.acceptance_rate,
            move_rate=changes / attempts,
            retained_physical_rows_local=count * d,
            guide_identity=gid,
            rng_advanced=True,
            n_physical_evals_local=evaluated,
            proposal_evals_local=evaluated - chains * k * (1 + attempt),
            cache_rows=self.cache_rows,
        )
        if bank is not None:
            self.diagnostics["group_rates"] = torch.stack([accepted, moved], 1).view(
                len(self._group_seeds), -1, 2
            ).double().mean(1) / (sweeps * k)
        batch = TupleBatch._from_sweeps(xs, ls, count, rank, gid) if count else empty
        return finish(batch, new)
