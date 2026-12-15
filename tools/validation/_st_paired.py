"""IID-only Phase II validation. The direction, test, monitor and score never share draws."""

from __future__ import annotations

import hashlib
import math
from copy import copy
from dataclasses import replace

import numpy as np
import torch
from _st_strata import CoreGuide, ShellGuide, delete_blocks, stratified_health

from nqs_torch.estimator._shifted import shifted_rows
from nqs_torch.sampler import MeasureBatch
from nqs_torch.sampler.rules import IndependentRule


class Guide:
    """Sector uniform, constrained, or a fixed mixture with a known marginal."""

    def __init__(self, space, uniform=1.0, *, table=None):
        if not 0 <= uniform <= 1:
            raise ValueError("invalid uniform fraction")
        self.space = space
        self.uniform = uniform
        self.base = space.constrained_proposal
        self.table = table
        if uniform:
            space.index.require_int64()
            if space.index.dimension < 1:
                raise ValueError("empty sector")

    @classmethod
    def sparse(cls, space, x, weights, epsilon):
        space.check(x)
        rows, idx = torch.unique(x, dim=0, return_inverse=True)
        mass = torch.zeros(len(rows), device=x.device, dtype=torch.float64)
        mass.index_add_(0, idx, weights.double())
        rule = IndependentRule(space, rows, mass, table_probability=1 - epsilon)
        return cls(space, float(space.index.dimension <= torch.iinfo(torch.int64).max), table=rule)

    def fingerprint(self):
        return f"{self.uniform}:{self.table.fingerprint() if self.table else 'broad'}"

    def log_probability(self, x):
        self.space.check(x)
        if not self.uniform:
            q = self.base.log_probability(x)
        else:
            q = x.new_full(
                (len(x),),
                math.log(self.uniform) - math.log(self.space.index.dimension),
                dtype=torch.float64,
            )
            if self.uniform < 1:
                q = torch.logaddexp(q, self.base.log_probability(x) + math.log1p(-self.uniform))
        return q if self.table is None else self.table._log_mass(x, q)

    def sample(self, n, *, generator):
        device = generator.device

        def choose(p):
            return torch.rand(n, generator=generator, device=device, dtype=torch.float64) < p

        if self.uniform:
            ranks = torch.randint(
                self.space.index.dimension, (n,), device=device, generator=generator
            )
            x = self.space.index.unrank(ranks)
            if self.uniform < 1:
                x = torch.where(
                    choose(self.uniform)[:, None], x, self.base.sample(n, generator=generator)[0]
                )
        else:
            x = self.base.sample(n, generator=generator)[0]
        if self.table is not None:
            rows = self.table._rows[self.table._draw_table(n, generator)]
            x = torch.where(choose(self.table._p)[:, None], rows, x)
        return x, self.log_probability(x)


def proposal_record(batch, seed, epoch, attempt, stream):
    key = (seed, epoch, attempt, stream)
    digest = hashlib.sha256(batch.configurations.cpu().numpy().tobytes())
    digest.update(batch.log_measure.cpu().numpy().tobytes())
    return dict(
        stream_key=key,
        guide=batch.guide_identity,
        draw_sha=digest.hexdigest(),
        draws=len(batch.configurations),
        core=getattr(batch, "core_size", 0),
    )


def make_guide(space, config, source=None, *, stream="T"):
    """All roles share a specification. Prior weights must be frozen before drawing."""
    roles = {"T", "V", "F", "B1", "B2"}
    proposals = config.get("proposals", {})
    if set(proposals) - roles or stream not in roles | {"fit", "pilot"}:
        raise ValueError("unknown proposal stream")
    choice = proposals.get(stream, {"kind": "uniform"})
    kind = choice["kind"]
    if kind == "uniform":
        return Guide(space)
    if source is None or not source:
        raise ValueError("missing frozen proposal source")
    from _st_prior import tensor

    selected = sorted(source, key=lambda k: (-abs(source[k]), k))
    x = tensor(selected)
    weight = torch.tensor([abs(source[k]) ** 2 for k in selected], dtype=torch.float64)
    if not torch.isfinite(weight).all() or not weight.sum() > 0:
        raise ValueError("invalid source")
    if kind == "shell":
        return ShellGuide(space, x, weight, choice["uniform"], choice["source"])
    if kind == "sparse":
        return Guide.sparse(space, x, weight, choice["uniform"])
    if kind in ("core", "table_core") and stream in roles:
        if not 0 < choice["size"] <= len(x):
            raise ValueError("invalid core size")
        core = x[: choice["size"]]
        if kind == "table_core":
            from _st_strata import TableCoreGuide

            return TableCoreGuide(
                space, core, space.index.rank(x), weight, uniform=choice["uniform"]
            )
        return CoreGuide(space, core)
    raise ValueError("unknown or unsupported role proposal")


def draw(guide, n, seed, epoch, attempt, stream, device="cpu"):
    if stream not in {"T", "B1", "B2", "V", "F", "fit", "pilot"}:
        raise ValueError("unknown stream")
    key = hashlib.sha256(repr((seed, epoch, attempt, stream)).encode()).digest()
    generator = torch.Generator(device=device).manual_seed(int.from_bytes(key[:8], "big"))
    if isinstance(guide, CoreGuide):
        if stream not in {"T", "B1", "B2", "V", "F"}:
            raise ValueError("unsupported deterministic stratum")
        return guide.draw(n, generator)
    x, q = guide.sample(n, generator=generator)
    return MeasureBatch(x, q, proposal_log_prob=q, guide_identity=guide.fingerprint())


def ordered_draw(guide, n, seed, epoch, attempt, stream, device: str | torch.device = "cpu"):
    """Replay the same CPU stream across workers, including its exact core."""
    batch = draw(guide, n, seed, epoch, attempt, stream)
    if torch.device(device).type == "cpu":
        return batch
    if batch.proposal_log_prob is None:
        raise ValueError("missing sampling density")
    return replace(
        batch,
        configurations=batch.configurations.to(device),
        log_measure=batch.log_measure.to(device),
        proposal_log_prob=batch.proposal_log_prob.to(device),
    )


def compressed(batch):
    if getattr(batch, "core_size", 0):
        raise ValueError("deterministic centers must retain their stratum")
    if any(v is not None for v in (batch.weights, batch.counts, batch.chain_ids, batch.time_ids)):
        raise ValueError("ordered unweighted IID draws required")
    x, inv, c = torch.unique(batch.configurations, dim=0, return_inverse=True, return_counts=True)
    idx = torch.empty_like(c).scatter_(0, inv, torch.arange(len(inv), device=x.device))
    q = batch.log_measure[idx]
    if not torch.equal(q[inv], batch.log_measure):
        raise ValueError("inconsistent marginal")
    return replace(batch, configurations=x, counts=c, log_measure=q, proposal_log_prob=q), inv


def training_batch(batch, *, compress_tail=False):
    """Keep quadrature weights distinct from proposal probabilities in a stratified T."""
    k = getattr(batch, "core_size", 0)
    if not k:
        return compressed(batch)[0]
    if not compress_tail or len(batch.configurations) == k:
        return batch
    if (
        batch.proposal_log_prob is None
        or any(
            v is not None for v in (batch.counts, batch.weights, batch.time_ids, batch.chain_ids)
        )
        or not torch.equal(batch.proposal_log_prob[k:], batch.log_measure[k:])
    ):
        raise ValueError("ordered core and unweighted random tail required")
    tail, _ = compressed(MeasureBatch(batch.configurations[k:], batch.log_measure[k:]))
    if tail.counts is None:
        raise ValueError("missing tail multiplicities")
    return replace(
        batch,
        configurations=torch.cat((batch.configurations[:k], tail.configurations)),
        log_measure=torch.cat((batch.log_measure[:k], tail.log_measure)),
        proposal_log_prob=torch.cat((batch.proposal_log_prob[:k], tail.log_measure)),
        counts=torch.cat((tail.counts.new_ones(k), tail.counts)),
    )


def rows(h, state, batch, omega):
    if state.parallel.size != 1:
        raise ValueError("ordered IID calibration is single rank")
    probe = copy(state)
    probe.set_fixed_batch(batch)
    probe.n_samples = len(batch.configurations)
    if probe.memory is not None:
        from nqs_torch.objective import ShiftedTarget

        probe.plan_memory(h, objective=ShiftedTarget(omega), need_tangent=False, atomic_step=False)
    return shifted_rows(h, probe, omega, 0.0)


def contributions(f, a, g, b):
    """Six real row sums. Inputs already include the square root of the measure."""

    def inner(x, y):
        return (x.conj() * y).real

    u, v = g - f, b - a
    return np.stack(
        (
            inner(f, a),
            inner(a, a),
            inner(b, b),
            inner(u, a) + inner(f, v) + inner(u, v),
            2 * inner(a, v) + inner(v, v),
            inner(f, v) - inner(a, u),
        ),
        axis=-1,
    )


def jackknife(blocks, beta, *, core=None):
    """Recompute both ratios for each deletion, batched over leading dimensions."""
    total = blocks.sum(-2, keepdims=True)
    sums = np.concatenate((total, total - blocks), axis=-2)
    if core is not None:
        sums = delete_blocks(blocks, core)
    n, d, e, dn, dd, c = np.moveaxis(sums, -1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        delta = (dn + beta * c - (n / d) * dd) / e
        minimum = np.minimum(d / d[..., :1], e / e[..., :1]).min(-1)
    leave = delta[..., 1:]
    se = leave.std(axis=-1) * math.sqrt(leave.shape[-1] - 1)
    valid = (
        (d > 0).all(-1)
        & (e > 0).all(-1)
        & np.isfinite(delta).all(-1)
        & np.isfinite(se)
        & (se > 0)
        & (minimum > 0.5)
    )
    return delta[..., 0], se, minimum, valid


def rounding_floor(terms, beta):
    """Roundoff scale for a paired difference, which never subtracts absolute losses."""
    n, d, e, _, _, _ = np.moveaxis(terms.sum(-2), -1, 0)
    u, v, c = np.moveaxis(abs(terms[..., 3:]).sum(-2), -1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return 64 * np.finfo(float).eps * (u + beta * c + abs(n / d) * v) / e


def paired(a, b, beta, critical) -> dict:
    for row in (a, b):
        batch = row.batch
        if any(
            v is not None for v in (batch.weights, batch.counts, batch.chain_ids, batch.time_ids)
        ):
            raise ValueError("ordered IID draws required")
    if (
        a.batch is not b.batch
        or a.diagnostics["omega"] != b.diagnostics["omega"]
        or a.diagnostics["eta"]
        or b.diagnostics["eta"]
    ):
        raise ValueError("confirmation requires the same frozen batch, shift and zero eta")
    k = getattr(a.batch, "core_size", 0)
    n = len(a.f) - k
    if n and (n % 16 or n < 32):
        raise ValueError("requires 16 equal IID blocks")
    scale = torch.maximum(a.scale, b.scale)

    def pair(data):
        return tuple((v * (data.scale - scale).exp()).cpu().numpy() for v in (data.f, data.a))

    terms = contributions(*pair(a), *pair(b))
    if n:
        delta, se, minimum, ok = jackknife(
            terms[k:].reshape(16, -1, 6).sum(1), beta, core=terms[:k].sum(0) if k else None
        )
    else:
        numerator, d, e, dn, dd, c = terms.sum(0)
        delta = (dn + beta * c - numerator / d * dd) / e
        se, minimum, ok = 0.0, 1.0, np.isfinite(delta) and min(d, e) > 0
    influence = (
        terms[:, 3]
        + beta * terms[:, 5]
        - (terms[:, 0].sum() / terms[:, 1].sum()) * terms[:, 4]
        - delta * terms[:, 2]
    )
    influence = influence[k:]
    peak = float(np.max(abs(influence)) / max(np.sum(abs(influence)), 1e-300)) if n else 0.0
    valid = [stratified_health(row, 2) for row in (a, b)]
    healthy = ok and peak < 0.5 and all(valid)

    def finite(v):
        return float(v) if np.isfinite(v) else None

    floor = rounding_floor(terms, beta)
    decision = (
        "invalid_measure"
        if not healthy
        else "accept"
        if delta + critical * se < -floor
        else "rise"
        if delta - critical * se > floor
        else "unresolved"
    )
    return dict(
        delta=finite(delta),
        se=finite(se),
        minimum=finite(minimum),
        peak=finite(peak),
        decision=decision,
        draws=n,
        floor=float(floor),
        critical=critical,
        old=a.diagnostics,
        new=b.diagnostics,
    )


def monitor(data, omega, reference=None):
    """Physical ratios use a centered residual, including at exact nodes."""
    f, a = data.f, data.a
    k = getattr(data.batch, "core_size", 0)
    m = len(f) - k
    if (
        (m and (m % 16 or m < 32))
        or data.batch.weights is not None
        or data.batch.time_ids is not None
        or data.batch.counts is not None
        or data.batch.chain_ids is not None
    ):
        raise ValueError("independent, uncompressed equal IID blocks required")

    def estimates(f, a, ref):
        mass = f.abs().square().sum()
        z = (f.conj() * a).real.sum() / mass
        y = [omega - z, (a - z * f).norm() / mass.sqrt()]
        if ref is not None:
            y.append((ref.conj() * f).sum().abs().square() / (mass * ref.abs().square().sum()))
        return torch.stack(y)

    full = estimates(f, a, reference)
    if not m:
        se = torch.zeros_like(full)
    else:
        ids = torch.arange(m, device=f.device) // (m // 16)
        reps = []
        for j in range(16):
            keep = torch.cat((torch.ones(k, dtype=torch.bool, device=f.device), ids != j))

            def retained(x):
                y = x[keep]
                if k:
                    y[k:] *= math.sqrt(16 / 15)
                return y

            reps.append(
                estimates(
                    retained(f), retained(a), None if reference is None else retained(reference)
                )
            )
        se = torch.stack(reps).std(0, correction=0) * math.sqrt(15)
    if not torch.isfinite(full).all() or not torch.isfinite(se).all():
        raise ArithmeticError("invalid_monitor")
    d = data.diagnostics
    healthy = stratified_health(data, 4)
    result = dict(healthy=healthy, stats=d)
    for label, value, error in zip(
        ("energy", "sigma", "overlap")[: len(full)], full.tolist(), se.tolist(), strict=True
    ):
        result[label] = value
        result[label + "_radius"] = 2.13145 * error
    return result


def freeze_source(folder, config, reference):
    """Keep the proposal table with the endpoint. Never rebuild it from final samples."""
    if not config.get("proposals"):
        return None
    source = getattr(reference, "coefficients", None)
    if not source:
        raise ValueError("configured proposal requires a frozen witness")
    with (folder / "proposal.npz").open("xb") as f:
        np.savez(
            f,
            rows=np.asarray([list(x) for x in source], dtype=np.uint8),
            amplitudes=np.asarray(list(source.values())),
        )
    return source


def frozen_guide(folder, space, config, hashes, *, stream="F"):
    source = None
    if config.get("proposals"):
        from _spectral import digest

        path = folder / "proposal.npz"
        if digest(path) != hashes[path.name]:
            raise ValueError("changed proposal table")
        with np.load(path) as data:
            source = dict(zip(map(bytes, data["rows"]), data["amplitudes"], strict=True))
    return make_guide(space, config, source, stream=stream)
