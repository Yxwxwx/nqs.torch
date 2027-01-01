"""Positive single-pair Metropolis. Independent slots, correlated sweeps."""

from dataclasses import asdict, dataclass, replace
from math import isfinite, log
from operator import index

import torch

from nqs_torch._precision.failure import NumericalValueError, before_collective
from nqs_torch.distributed import SampleParallel
from nqs_torch.hilbert import Space
from nqs_torch.kramers import _check_space, _paired_rows, time_reverse

from ._batches import TupleBatch, TupleSamplerState
from ._multistate import _scope
from ._pair_groups import GroupProposals
from ._quaternionic import _expand, _extra_stream, _PairChains, _representatives
from .rules import FermionHopRule


@dataclass(frozen=True)
class PairPilot:
    """Uniform pilot size (global), tilt, trace-preserving shrinkage and relative tail.

    With samples=0 use identity shape and unit reference mass per pair. Epsilon
    scales the tail relative to the pilot estimate, not a mixture probability.
    """

    samples: int = 512
    beta: float = 0.85
    row_floor: float = 1e-8
    shrinkage: float = 0.05
    epsilon: float = 0.01

    def __post_init__(self):
        if isinstance(self.samples, bool) or index(self.samples) < 0:
            raise ValueError("pilot samples must be a nonnegative integer")
        if not 0 <= self.beta <= 1 or not 0 <= self.shrinkage <= 1:
            raise ValueError("beta and shrinkage must be in [0,1]")
        if not all(isfinite(x) and x > 0 for x in (self.row_floor, self.epsilon)):
            raise ValueError("pilot row_floor and epsilon must be positive finite numbers")

    def log_mass(self, lr):
        return lr - self.beta * torch.logaddexp(lr, lr.new_tensor(log(self.row_floor)))


@dataclass(frozen=True)
class FrozenGuide:
    """The actual proposal target shared by all slots and all audit groups."""

    identity: str
    log_tail: float
    pilot: PairPilot | None
    factor: torch.Tensor | None = None

    def to(self, device):
        return self if self.factor is None else replace(self, factor=self.factor.to(device))

    def log_density(self, logs: torch.Tensor) -> torch.Tensor:
        lr = (2 * logs.real).logsumexp(-1)
        value = lr
        if self.pilot is not None:
            value = self.pilot.log_mass(lr)
            if self.factor is not None:
                unit = (logs - 0.5 * lr.masked_fill(lr.isneginf(), 0)[..., None]).exp()
                value = value + (unit @ self.factor).abs().square().sum(-1).log()
        return torch.logaddexp(value, lr.new_tensor(self.log_tail))


def _uniform(count, sites, electrons, generator):
    u = torch.rand(
        (count, sites), generator=generator, device=generator.device, dtype=torch.float64
    )
    slots = u.topk(electrons, 1).indices
    return slots.new_zeros((count, sites)).scatter_(1, slots, 1)


def _logs(family, rows, chunk):
    return torch.cat([family(piece) for piece in rows.split(chunk)]).to(torch.complex128)


class PositivePairMetropolis(_PairChains):
    """Draw K independent oriented slots and retain both partners of each.

    Choose exactly one of row_offset (q = row norm squared + offset) or
    pilot (tilted leverage plus a uniform positive tail). Recompute all
    densities and refresh the pilot on each call, including after resume.
    """

    mode = "positive_pairs"

    def __init__(
        self,
        *,
        row_offset: float | None = None,
        pilot: PairPilot | None = None,
        n_chains: int = 64,
        n_discard: int = 16,
        n_rethermalize: int = 1,
        row_jump: float = 0.2,
    ):
        if (pilot is None) == (row_offset is None):
            raise ValueError("specify either row_offset or pilot")
        if row_offset is not None and not (isfinite(row_offset) and row_offset > 0):
            raise ValueError("row_offset must be positive and finite")
        if pilot is not None and not isinstance(pilot, PairPilot):
            raise TypeError("pilot must be a PairPilot")
        self.n_chains = index(n_chains)
        self.n_discard = index(n_discard)
        self.n_rethermalize = index(n_rethermalize)
        self.row_jump = float(row_jump)
        if self.n_chains < 1 or min(self.n_discard, self.n_rethermalize) < 0:
            raise ValueError("require positive n_chains and nonnegative warmup sweeps")
        if not 0 < self.row_jump <= 1:
            raise ValueError("require 0 < row_jump <= 1 for full support")
        self.row_offset = row_offset
        self.pilot = pilot
        self.guide_identity = f"positive_pairs:{row_offset!r}:{pilot!r}"
        self._audit_guide: FrozenGuide | None = None
        self.diagnostics = {}

    def checkpoint_config(self) -> dict[str, object]:
        return dict(
            row_offset=self.row_offset,
            pilot=None if self.pilot is None else asdict(self.pilot),
            row_jump=self.row_jump,
            n_discard=self.n_discard,
        )

    @torch.no_grad()
    def _guide(self, space, family, generator, parallel, chunk):
        pilot = self.pilot
        if pilot is None:
            assert self.row_offset is not None
            return FrozenGuide(self.guide_identity, log(self.row_offset), None)
        if not pilot.samples:
            return FrozenGuide(self.guide_identity, log(pilot.epsilon), pilot)

        def draw():
            _, count = parallel.partition(pilot.samples)
            x = _uniform(
                count, len(space.dims), _check_space(space, family.n_states // 2), generator
            )
            logs = (
                _logs(family, x, chunk)
                if count
                else x.new_empty((0, family.n_states), dtype=torch.complex128)
            )
            lr = (2 * logs.real).logsumexp(-1)
            unit = (logs - 0.5 * lr.masked_fill(lr.isneginf(), 0)[:, None]).exp()
            return pilot.log_mass(lr), _paired_rows(unit, time_reverse(x)[1])

        mass, rows = before_collective(draw)
        peak = parallel.max_(mass.max() if len(mass) else mass.new_tensor(-torch.inf))
        if not peak.isfinite():
            raise NumericalValueError("pilot has no nonzero finite pair mass")

        def moment():
            y = rows * (0.5 * (mass - peak)).exp().repeat_interleave(2)[:, None]
            return y.mH @ y

        total = parallel.sum_(before_collective(moment))

        def freeze():
            d = len(total)
            eye = torch.eye(d, dtype=total.dtype, device=total.device)
            shape = total * (d / total.trace().real)
            shape = torch.lerp(shape, eye, pilot.shrinkage)
            L, info = torch.linalg.cholesky_ex(shape)
            if info or not torch.isfinite(L).all():
                raise NumericalValueError("singular pilot shape; use explicit guide shrinkage")
            B = torch.linalg.solve_triangular(L.mH, eye, upper=True)
            # For uniform h, estimated total times h is the per-draw pilot mean.
            scale = (B.mH @ total @ B).trace().real / (2 * pilot.samples)
            tail = float(peak + scale.log()) + log(pilot.epsilon)
            if not isfinite(tail):
                raise NumericalValueError("nonfinite positive pilot tail")
            return FrozenGuide(self.guide_identity, tail, pilot, B)

        return before_collective(freeze)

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
        """Draw rank-local ordered tuples with the product log density."""
        with _scope(parallel, generator.device):
            separate = bool(self.pilot and self.pilot.samples and self._audit_guide is None)
            if (
                state is not None
                and not state.needs_burn_in
                and (state.extra_rng is not None) != separate
            ):
                raise ValueError("positive sampler requires matching pilot RNG state")
            rng = _extra_stream(generator, state, 0x20000000) if separate else generator
            guide = self._audit_guide or self._guide(space, family, rng, parallel, chunk_size)
            batch, new = before_collective(
                self._draw,
                space,
                family,
                index(n_tuples),
                generator,
                state,
                parallel.rank,
                index(chunk_size),
                _warmup,
                guide,
            )
            if separate and new is not None:
                new = replace(new, extra_rng=rng.get_state())
            return batch, new

    def _draw(self, space, family, count, generator, state, rank, chunk, warmup, guide):
        d, sites = family.n_states, len(space.dims)
        k = d // 2
        chains = self.n_chains * k
        if d % 2 or not getattr(family, "kramers_paired", False):
            raise ValueError("positive sampling requires a paired Kramers model")
        n = _check_space(space, k)
        if count < 0 or chunk < 1 or (warmup is not None and warmup < 0):
            raise ValueError("invalid tuple count, warmup or chunk size")
        device = generator.device
        gid = self.guide_identity
        rev = tuple((id(p), p._version) for p in (*family.parameters(), *family.buffers()))
        empty = TupleBatch._empty((d, sites), device, gid)
        if count == 0 and not warmup:
            self.diagnostics = dict(mode=self.mode, n_tuples_local=0, active_chains_local=0)
            return replace(empty, positive=guide, model_revision=rev), state

        def uniform():
            return _uniform(chains, sites, n, generator)

        def target(x):
            return guide.log_density(_logs(family, x, chunk))

        def expand(x):
            return _expand(x.view(self.n_chains, k, sites))

        bank = (
            GroupProposals(self._group_seeds, device, chains, 1, sites, n)
            if self._group_seeds
            else None
        )
        cold = state is None or state.needs_burn_in
        if state is None:
            x = uniform() if bank is None else bank.start().squeeze(1)
        else:
            if (
                state.guide_identity != gid
                or state.configurations.shape != (self.n_chains, d, sites)
                or state.auxiliary is not None
            ):
                raise ValueError("incompatible positive pair walker measure or shape")
            x = _representatives(state.configurations).flatten(0, 1)
            if cold:
                space.check(x)
        current = target(x)
        burn = self.n_discard if cold else self.n_rethermalize
        if warmup is not None:
            burn = warmup
        keep = (count + self.n_chains - 1) // self.n_chains
        sweeps = burn + keep
        hop = FermionHopRule()
        proposals = bank.proposals(sweeps) if bank is not None else iter(())
        yes = torch.zeros(chains, device=device, dtype=torch.int64)
        moved = torch.zeros_like(yes)
        failed = ~current.isfinite().all()
        xs, ls = [], []
        for i in range(sweeps):
            if bank is None:
                jump, u = torch.rand(
                    (2, chains), device=device, generator=generator, dtype=torch.float64
                )
                local, _ = hop(space, x, generator=generator)
                proposal = torch.where((jump < self.row_jump)[:, None], uniform(), local)
            else:
                _, src, dst, fresh, draws = next(proposals)
                local = bank.hop(x, src, dst)
                jump, u = draws[:2]
                proposal = torch.where((jump < self.row_jump)[:, None], fresh.squeeze(1), local)
            trial = target(proposal)
            failed |= ~trial.isfinite().all()
            take = u.log() < trial - current
            moved += take & (x != proposal).any(1)
            yes += take
            x = torch.where(take[:, None], proposal, x)
            current = torch.where(take, trial, current)
            if i >= burn:
                xs.append(expand(x))
                ls.append(current.view(-1, k).sum(1))
        if failed:
            raise NumericalValueError("nonfinite positive pair density")
        attempts = chains * sweeps
        new = TupleSamplerState(
            expand(x),
            sweeps + (state.sweeps if state is not None else 0),
            int(yes.sum()),
            attempts,
            gid,
        )
        self.diagnostics = dict(
            mode=self.mode,
            n_tuples_local=count,
            n_chains=self.n_chains,
            sweeps_discarded=burn,
            sweeps_retained=keep,
            row_proposals_local=attempts,
            acceptance_rate=new.acceptance_rate,
            move_rate=int(moved.sum()) / attempts,
            n_physical_evals_local=chains * (1 + sweeps),
            guide_identity=gid,
            log_tail=guide.log_tail,
            pilot_samples=0
            if guide.pilot is None or self._audit_guide is not None
            else guide.pilot.samples,
        )
        if bank is not None:
            self.diagnostics["group_rates"] = (
                torch.stack([yes, moved], 1).view(len(self._group_seeds), -1, 2).double().mean(1)
                / sweeps
            )
        batch = TupleBatch._from_sweeps(xs, ls, count, rank, gid) if count else empty
        return replace(batch, positive=guide, model_revision=rev), new
