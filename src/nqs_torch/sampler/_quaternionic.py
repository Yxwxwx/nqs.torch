"""Metropolis on oriented Kramers representatives with a reversible change of measure."""

from dataclasses import replace
from math import log
from operator import index
from typing import Any

import torch

from nqs_torch._precision.failure import NumericalValueError, before_collective
from nqs_torch.distributed import SampleParallel
from nqs_torch.hilbert import Space
from nqs_torch.kramers import _check_space, _paired_rows, time_reverse

from ._batches import QuaternionicMeasure, TupleBatch, TupleSamplerState
from ._multistate import _scope
from .rules import FermionHopRule


def _expand(x):
    return torch.stack((x, time_reverse(x)[0]), 2).flatten(1, 2)


def _representatives(x):
    if x.shape[1] % 2 or not torch.equal(time_reverse(x[:, ::2])[0], x[:, 1::2]):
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


class QuaternionicMetropolis:
    """Sample |det X| times one (row norm squared + row_floor)^(-beta) per pair.

    Chains are local to each worker. A sweep makes K random-slot proposals per
    chain, mixing symmetric single excitations, uniform rows and whole tuples.
    Re-evaluate the initial density at each call, including after a restart.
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
    ):
        self.measure = QuaternionicMeasure(float(beta), float(row_floor))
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
        return dict(
            measure=self.measure.identity,
            n_discard=self.n_discard,
            row_jump=self.row_jump,
            tuple_jump=self.tuple_jump,
        )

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
            guide_identity=self.measure.identity,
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
        _warmup: int | None = None,
    ) -> tuple[TupleBatch, TupleSamplerState | None]:
        """Draw a rank-local batch with full adjacent rows and frozen physical log density."""
        with _scope(parallel, generator.device):
            return before_collective(
                self._draw,
                space,
                family,
                index(n_tuples),
                generator,
                state,
                parallel.rank,
                index(chunk_size),
                _warmup,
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

        def target(x, *, check_rank=False):
            rows = x.flatten(0, 1)
            logs = torch.cat([family(piece) for piece in rows.split(chunk)]).to(torch.complex128)
            if check_rank and k > 1:
                log_norm = logs.real.amax(-1, keepdim=True)
                f = (logs - log_norm.masked_fill(log_norm.isneginf(), 0.0)).exp()
                pairs = _paired_rows(f.view(chains, k, d), time_reverse(x)[1])
                # Singular tuples can acquire a tiny nonzero volume through LU roundoff.
                if not (torch.linalg.matrix_rank(pairs) == d).any():
                    raise NumericalValueError("no full-rank Kramers start; check model rank")
            return _density(self.measure, x, logs.view(chains, k, d))[0]

        cold = state is None or state.needs_burn_in
        if state is None:
            x = uniform()
        else:
            if state.guide_identity != gid or state.configurations.shape != (chains, d, sites):
                raise ValueError("incompatible Kramers walker measure or shape")
            x = _representatives(state.configurations)
        current = target(x)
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
            x = torch.where(invalid[:, None, None], uniform(), x)
            current = target(x)
        if k > 1:
            target(x, check_rank=True)
        if not current.isfinite().all():
            raise NumericalValueError("nonfinite Kramers starting density")
        burn = self.n_discard if cold else self.n_rethermalize
        if warmup is not None:
            burn = warmup
        keep = (count + chains - 1) // chains
        sweeps = burn + keep
        hop = FermionHopRule()
        ids = torch.arange(chains, device=device)
        slots = torch.arange(k, device=device)
        accepted = torch.zeros(chains, dtype=torch.int64, device=device)
        moved = torch.zeros_like(accepted)
        failed = current.new_zeros((), dtype=torch.bool)
        xs, ls = [], []
        for i in range(sweeps):
            for _ in range(k):
                slot = torch.randint(k, (chains,), device=device, generator=generator)
                local, _ = hop(space, x[ids, slot], generator=generator)
                fresh = uniform()
                whole, row, u = random(3, chains, 1, 1)
                change = (slots == slot[:, None])[:, :, None]
                single = torch.where(row < self.row_jump, fresh, local[:, None])
                proposal = torch.where(
                    whole < self.tuple_jump, fresh, torch.where(change, single, x)
                )
                trial = target(proposal)
                failed |= (trial.isnan() | trial.isposinf()).any()
                take = u[:, 0, 0].log() < trial - current
                accepted += take
                moved += take & (proposal != x).any((1, 2))
                x = torch.where(take[:, None, None], proposal, x)
                current = torch.where(take, trial, current)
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
            n_physical_evals_local=(attempts + chains * (1 + attempt)) * k,
        )
        batch = TupleBatch._from_sweeps(xs, ls, count, rank, gid) if count else empty
        return finish(batch, new)
