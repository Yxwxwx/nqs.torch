"""Frozen physical panels and finite steps for projected inverse iteration."""

from dataclasses import dataclass, field

import torch

from nqs_torch._precision.failure import before_collective
from nqs_torch.gradient._amplitude import call_functional, realify_residual
from nqs_torch.gradient._grassmann import herm, whiten
from nqs_torch.gradient._ipi import partition_mask, restore_rows
from nqs_torch.hamiltonian._local_rows import split_constant
from nqs_torch.local_energy._one_hop import OneHop
from nqs_torch.objective import BlockIPI
from nqs_torch.objective._ipi import _collect


@dataclass
class Frame:
    q: torch.Tensor
    rotation: torch.Tensor
    singular: torch.Tensor
    energies: torch.Tensor
    residuals: torch.Tensor
    norm: torch.Tensor
    worst: torch.Tensor
    nodes: int
    node_residual: float
    rare_mass: float
    coherence: torch.Tensor
    normalized: torch.Tensor

    x: torch.Tensor
    hx: torch.Tensor
    constant: float

    def retained(self, other, groups=()):
        left = self.q.split(groups, dim=1) if groups else (self.q,)
        right = other.q.split(groups, dim=1) if groups else (other.q,)
        return min(
            float(torch.linalg.svdvals(a.mH @ b)[-1].square())
            for a, b in zip(left, right, strict=True)
        )

    def summary(self):
        return dict(
            energies=self.energies.tolist(),
            residuals=self.residuals.tolist(),
            norm=float(self.norm),
            worst=float(self.worst),
            singular=self.singular.tolist(),
            nodes=self.nodes,
            node_residual=self.node_residual,
            rare_mass=self.rare_mass,
            signed_action=self.coherence.diagonal().real.tolist(),
        )


def physical_frame(x, hx, constant, groups=()):
    """Whiten a single global quadrature. Keep the raw finite-sample residual for selection."""
    if groups:
        frames, spectra = zip(*(whiten(a, rtol=1e-8) for a in x.split(groups, 1)), strict=True)
        z = torch.block_diag(*frames)
        spectrum = torch.cat(spectra).sort(descending=True).values
    else:
        z, spectrum = whiten(x, rtol=1e-8)
    q = x @ z
    hq = hx @ z
    small = q.mH @ hq
    if not torch.isfinite(small).all():
        raise ArithmeticError("nonfinite physical compression")
    mask = partition_mask(x, groups)
    if mask is not None:
        small = small * mask
    horizontal = hq - q @ small
    energies, rotation = torch.linalg.eigh(herm(small))
    r = hq @ rotation - (q @ rotation) * energies
    density = q.abs().square().sum(1)
    nodes = density == 0
    row_mass = r.abs().square().sum(1)
    # Use the same physical column labels across panels, before the arbitrary SVD rotation.
    scale = x.norm(dim=0)
    normalized = x / scale
    signed = normalized.mH @ (hx / scale)
    if not torch.isfinite(r).all():
        raise ArithmeticError("nonfinite physical residual")
    return Frame(
        q,
        z @ rotation,
        spectrum,
        energies + constant,
        r.norm(dim=0),
        horizontal.norm(),
        torch.linalg.matrix_norm(horizontal, ord=2),
        int(nodes.sum()),
        float(row_mass[nodes].sum().sqrt()),
        float(row_mass[density < 1e-10].sum()),
        signed,
        normalized,
        x,
        hx,
        constant,
    )


class PhysicalPanel:
    """Cache only a one-hop stencil. Every trial is evaluated afresh with its own parameters."""

    def __init__(self, h, state, batch, groups=()):
        operator, self.constant = split_constant(h)
        self.parallel = state.parallel
        self.groups = groups
        x = batch.configurations
        self.counts = self.parallel.row_counts(len(x), x.device)
        self.m = state.n_states
        self.chunk = state._neighbor_chunk_size or state.chunk_size
        self.calls = 0
        self.x = x
        self.weight = (-batch.log_measure).exp()
        self.blocks = before_collective(
            lambda: [
                OneHop.build(
                    operator, z, w, execution=state.execution, workspace=state._neighbor_workspace
                )
                for z, w in zip(
                    x.split(state.chunk_size), self.weight.split(state.chunk_size), strict=True
                )
                if len(z)
            ]
        )

    def _local(self, model):
        parts = []
        for op in self.blocks:
            values = torch.cat([model.amplitude(x) for x in op.states.split(self.chunk)])
            parts.append(op.apply(values))
        if not parts:
            return self.weight.new_empty((2, 0, self.m))
        return torch.cat(parts, 1)

    @torch.no_grad()
    def __call__(self, model):
        self.calls += 1
        values = before_collective(self._local, model)
        if self.parallel.size > 1:
            complex_flag = self.parallel.max_(self.weight.new_tensor(int(values.is_complex())))
            if complex_flag:
                values = values.to(torch.complex128)
        x, y = (_collect(t, self.counts, self.parallel) for t in values)
        return physical_frame(x, -y, self.constant, self.groups)

    def cost(self):
        counts = self.weight.new_tensor(
            [sum(len(b.states) for b in self.blocks), sum(len(b.values) for b in self.blocks)]
        )
        sums = torch.cat((counts, self.weight.sum().view(1), self.weight.square().sum().view(1)))
        if self.parallel.size > 1:
            self.parallel.sum_(sums)
        return dict(
            calls=self.calls,
            centers=sum(self.counts),
            kets=int(sums[0]),
            edges=int(sums[1]),
            ess=float(sums[2].square() / sums[3].clamp_min(1e-300)),
        )


def displaced(layout, delta, fn):
    params = {
        name: p + v
        for name, p, v in zip(layout.names, layout.parameters, layout.unflatten(delta), strict=True)
    }
    return call_functional(layout.model, params, fn)


class RejectedStep(ArithmeticError):
    """A rejected step consumes a fresh panel and never commits optimizer state."""


@dataclass(frozen=True)
class Trial(BlockIPI):
    panel: PhysicalPanel | None = None
    groups: tuple[int, ...] = ()
    guard_seed: int = 0
    guard_rows: int | None = None
    confirmation: PhysicalPanel | None = None
    multiplier: float = 1.0
    refit: bool = False
    log: dict = field(default_factory=dict, compare=False)

    @property
    def _groups(self):
        return self.groups

    @torch.no_grad()
    def select_step(self, evaluation, step):
        assert self.panel is not None
        system = evaluation.ipi
        layout = evaluation.layout
        self.log.update(solve=step.diagnostics, design=evaluation.diagnostics, trials=[])
        if step.fit is None or not torch.count_nonzero(step.direction):
            raise RejectedStep("stationary_unverified")
        check = self.panel
        previous = check(layout.model)
        self.log["before"] = previous.summary()
        d = -step.direction
        q = system.basis
        predicted = restore_rows(system.t @ d, q)
        stats = evaluation.diagnostics
        batch = evaluation.measure
        counts = check.parallel.row_counts(len(batch.configurations), q.device)
        mask = partition_mask(q, self.groups)

        def defect(p, goal):
            def local(model):
                y = model.amplitude(batch.configurations, log_scale=stats["log_scale"])
                return y * stats["row_scales"][:, None]

            values = before_collective(displaced, layout, p, local)
            y = _collect(values.to(q.dtype), counts, check.parallel) @ system.whitening
            cross = q.mH @ y
            if mask is not None:
                cross = cross * mask
            if not torch.isfinite(cross).all():
                raise ArithmeticError("nonfinite trial frame")
            sv = torch.linalg.svdvals(cross)
            if sv[-1] <= 1e-8 * sv[0].clamp_min(1.0):
                raise ArithmeticError("ill-conditioned trial frame")
            return goal @ cross - y

        if self.confirmation is not None:
            return self.paired(layout, d, predicted, previous)
        for alpha in (self.multiplier, self.multiplier / 2, self.multiplier / 4):
            p = d * alpha
            record: dict = dict(alpha=alpha, correction="none")
            self.log["trials"].append(record)
            try:
                if self.refit:
                    delta = alpha * predicted
                    goal = q + delta
                    error = defect(p, goal)
                    ratio = float(error.norm() / delta.norm().clamp_min(1e-30))
                    record["nonlinear_defect"] = ratio
                    if ratio > 0.25:
                        record["correction"] = "failed"
                        change = step.fit @ realify_residual(error)
                        for fraction in (1.0, 0.5, 0.25):
                            new = p + fraction * change
                            try:
                                improved = defect(new, goal).norm() < error.norm()
                            except ArithmeticError:
                                continue
                            if improved:
                                p = new
                                record["correction"] = "applied"
                                break
                candidate = displaced(layout, p, check)
                keep = previous.retained(candidate, self.groups)
            except ArithmeticError:
                record["reason"] = "rank"
                continue
            record.update(
                retained=keep,
                residual=float(candidate.norm),
                worst=float(candidate.worst),
                rank_ratio=float(candidate.singular[-1] / candidate.singular[0]),
            )
            if keep >= 0.95 and candidate.norm < previous.norm:
                record["reason"] = "accepted"
                return -p
            record["reason"] = "identity" if keep < 0.95 else "residual"
        raise RejectedStep("no_acceptable_step")

    def paired(self, layout, d, predicted, previous):
        """B chooses a single step. C may veto it, never select another."""
        assert self.panel is not None and self.confirmation is not None
        lengths = torch.stack((predicted.norm(), d.norm())).tolist()
        a0 = min(1.0, *(cap / n for n, cap in zip(lengths, (0.19, 1.0), strict=True) if n > 0))
        for j in range(8):
            alpha = a0 * 2.0 ** (-j)
            delta = d * alpha
            record: dict = dict(alpha=alpha, correction="none")
            self.log["trials"].append(record)
            try:
                value = displaced(layout, delta, self.panel)
            except ArithmeticError:
                record["reason"] = "rank"
                continue
            record.update(compare_frames(previous, value, self.groups))
            if record["reason"] != "accepted":
                continue
            old = self.confirmation(layout.model)
            self.log["c_before"] = old
            try:
                candidate = displaced(layout, delta, self.confirmation)
            except ArithmeticError as exc:
                record["confirmation"] = "rank"
                raise RejectedStep("confirmation_rank") from exc
            result = compare_frames(old, candidate, self.groups)
            record["confirmation"] = result
            if result["reason"] != "accepted":
                raise RejectedStep("confirmation_" + str(result["reason"]))
            self.log["c_accepted"] = candidate
            return -delta
        raise RejectedStep("no_acceptable_step")


def compare_frames(old, new, groups=()):
    keep = old.retained(new, groups)
    reason = "accepted"
    if keep < 0.95:
        reason = "identity"
    elif new.norm >= old.norm:
        reason = "residual"
    elif new.worst > 1.2 * old.worst:
        reason = "spectral_growth"
    return dict(
        retained=keep,
        residual=float(new.norm),
        worst=float(new.worst),
        rank_ratio=float(new.singular[-1] / new.singular[0]),
        reason=reason,
    )
