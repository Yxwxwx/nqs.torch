"""NQS-only search and joint readout optimization, for validation experiments."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Callable

import torch
from _st_block import extract
from _st_evidence import Request, affinity, locate, statistics
from _st_expand import boundary_heads, expand
from _st_readout import paired, physical, trial
from torch.linalg import LinAlgError  # pyright: ignore[reportAttributeAccessIssue]


@dataclass
class Measurements:
    """Weighted basis and physical H action on one ordered, fresh quadrature."""

    data: torch.Tensor
    core: int
    diagonal: torch.Tensor | None = None


@dataclass
class NeuralSpace:
    """The sampler evaluates all shared features in one fixed column gauge.

    measure(H, stream, index, multiplier) must use disjoint RNG keys and
    return Measurements. The first feature is a cold single neural wavefunction.
    """

    measure: Callable
    rank: int
    pretrain: int
    refine: int
    sector: object = None
    save: Callable | None = None
    expansions: int = 1
    max_rank: int = 32
    outer: Callable | None = None


class STNQS:
    """Experimental driver. All selections precede the independent endpoint."""

    def __init__(self, H, *, variational_state, roots=(), window=None):
        self.h = H
        self.state = variational_state
        self.request = Request(tuple(roots), window)
        self.events = []
        self.calls = {}
        self.costs = {}

    def _draw(self, stream, multiplier=1):
        index = self.calls.get(stream, 0)
        self.calls[stream] = index + 1
        start = perf_counter()
        batch = self.state.measure(self.h, stream, index, multiplier)
        self.costs[stream] = self.costs.get(stream, 0.0) + perf_counter() - start
        return batch

    def _save(self, tag, **data):
        if self.state.save is not None:
            self.state.save(tag, data)

    def _optimize(
        self,
        c,
        *,
        label,
        mode,
        shift,
        steps,
        metric,
        horizontal=False,
        radius=0.08,
        bracket=None,
        anchor=None,
    ):
        """Only a confirmed coefficient matrix can replace the current readout."""
        initial = c if anchor is None else anchor
        for i in range(steps):
            start = perf_counter()
            b = self._draw(label + "/train")
            entry = dict(
                label=label, step=i, mode=mode, shift=shift, metric=metric, horizontal=horizontal
            )
            try:
                proposal, info = trial(
                    b.data,
                    c,
                    mode=mode,
                    shift=shift,
                    metric=metric,
                    horizontal=horizontal,
                    radius=radius,
                )
                entry.update(info)
                if proposal is not None:
                    for k in (1, 2):
                        check = self._draw(label + f"/confirm_{k}", k)
                        result = paired(check.data, check.core, c, proposal, mode, shift)
                        entry[f"B{k}"] = result
                        entry["status"] = result["status"]
                        if result["status"] != "uncertain":
                            break
                    if entry["status"] == "accepted":
                        check = self._draw(label + "/monitor")
                        e, u, r = physical(check.data, proposal)
                        _, q, _ = physical(check.data, initial)
                        match = affinity(q, u)
                        entry.update(energy=e, sigma=float(r), match=match)
                        outside = bracket is not None and (
                            float(e.min()) <= bracket[0] or float(e.max()) >= bracket[1]
                        )
                        entry["outside"] = outside
                        if (
                            outside
                            or not torch.isfinite(e).all()
                            or (mode != "physical" and match < 0.5)
                        ):
                            entry["status"] = "identity_rollback"
                        else:
                            c = proposal
            except ArithmeticError as exc:
                entry.update(status="numerical_rejection", reason=str(exc))
            entry["seconds"] = perf_counter() - start
            self.events.append(entry)
        return c

    def pretrain(self):
        batch = self._draw("initialize")
        data = batch.data
        start = data.new_zeros((data.shape[-1], 1))
        # Select an initial *single* neural head by a physical pilot.
        # Never use an excited-state search as the ground-state solver.
        x, hx = data
        mass = x.abs().square().sum(0)
        score = (x.conj() * hx).sum(0).real / mass
        valid = (mass > 0) & torch.isfinite(score)
        if not valid.any():
            raise ArithmeticError("no finite initial head")
        start[score.masked_fill(~valid, torch.inf).argmin()] = 1.0
        ground = self._optimize(
            start,
            label="ground",
            mode="physical",
            shift=0.0,
            steps=self.state.pretrain,
            metric="physical",
            radius=0.15,
        )
        self._save("ground", start=start, ground=ground)
        return ground

    def locate(self, ground, *, precondition=True):
        fit = self._draw("fit")
        data = fit.data
        eye = torch.eye(len(ground), dtype=data.dtype, device=data.device)
        n = self.state.rank
        if not 2 <= n < len(ground):
            raise ValueError("reserve at least one hidden feature for a signed residual")
        base = torch.cat((ground, eye[:, : n - 1]), dim=1)
        pilot = extract(*(data @ base))
        first, last = self.request.interval(pilot.energy)
        if last < first or last + 1 >= len(pilot.energy):
            raise ArithmeticError("expand search for a complete bracket")
        basis, history = expand(
            data,
            base,
            self.request,
            diagonal=fit.diagonal if precondition else None,
            rounds=self.state.expansions,
            limit=self.state.max_rank,
        )
        e = history[-1]["energy"]
        first, last = self.request.interval(e)
        edges = self.request.window or (
            float((e[first - 1] + e[first]) * 0.5) if first else None,
            float((e[last] + e[last + 1]) * 0.5),
        )
        # Train an independent folded readout in the previously unused complement.
        # Neither V1 nor V2 enters this fit.
        other = self._draw("probe")
        combined, heads = boundary_heads(other.data, basis, edges)
        probe = None
        if heads:
            check = extract(*(other.data @ combined), required=last + 2)
            probe = combined @ check.coeff
        valid = [self._draw(f"verify_{k}") for k in (1, 2)]
        checks = [b.data for b in valid]
        if any(b.core != fit.core for b in valid):
            raise ValueError("use one frozen quadrature policy")
        log = {}
        for method in ("ritz", "ls"):
            try:
                spec, info = locate(
                    self.request,
                    data,
                    checks,
                    fit.core,
                    method=method,
                    origin=float(pilot.energy[0]),
                    probe=probe,
                    basis=basis,
                )
            except ArithmeticError as exc:
                if method != "ls":
                    raise
                log[method] = dict(rejected=str(exc))
                continue
            log[method] = dict(spec=vars(spec), info=info)
        self._save(
            "locator",
            basis=basis,
            history=history,
            heads=heads,
            probe=probe,
            probe_fit=other.data,
            log=log,
            fit=data,
            checks=checks,
        )
        primary = log["ritz"]
        info = primary["info"]
        frozen = basis @ primary["spec"]["coeff"]
        if self.request.roots and self.request.roots[0] == 0:
            info["omega"] = None
        return frozen, info

    def refine(self, c, info, *, mode="st", extra=0, label="joint", steps=None):
        roots = info["computed_roots"]
        i, j = roots[0], roots[-1] + 1 + extra
        if extra < 0 or j > c.shape[1]:
            raise ArithmeticError("missing requested guard")
        if i == 0:
            mode = "physical"
        shift = info["omega"]
        if mode == "fold":
            shift = sum(info["window"]) * 0.5
        if mode == "physical":
            shift = 0.0
        if mode == "st" and (shift is None or "invalid_shift" in info["reasons"]):
            raise ArithmeticError("no usable internal shift")
        return self._optimize(
            c[:, i:j],
            label=label,
            mode=mode,
            shift=shift,
            steps=self.state.refine if steps is None else steps,
            metric={"physical": "physical", "fold": "center", "st": "shifted"}[mode],
            horizontal=False,
            bracket=info["window"] if not extra and mode != "physical" else None,
        )

    def run(self):
        """Automatic path. A weak proposal can be inspected but never counts as a result."""
        start = perf_counter()
        ground = frozen = result = None
        stage = "ground"
        termination = "abstained"
        try:
            ground = self.pretrain()
            stage = "location"
            located = perf_counter()
            try:
                frozen, info = self.locate(ground)
            except (ArithmeticError, LinAlgError) as exc:
                # One fresh fit with raw labels. Do not change the physical
                # request or retry a statistically inconclusive decision.
                self.events.append(dict(label=stage, status="retry_raw", reason=str(exc)))
                frozen, info = self.locate(ground, precondition=False)
            finally:
                self.costs["location"] = perf_counter() - located
            if info["role"] == "native_auto":
                stage = "refinement"
                outer = self.state.outer
                proposal = self.refine(frozen, info) if outer is None else outer(self, frozen, info)
                stage = "rotation"
                fit = self._draw(stage)
                rotation = extract(*(fit.data @ proposal), required=proposal.shape[1])
                result = proposal @ rotation.coeff
                termination = "budget"
        except (ArithmeticError, LinAlgError) as exc:
            info = dict(
                requested_roots=list(self.request.roots),
                window=self.request.window,
                role="native_probe",
                reasons=[f"{stage}: {exc}"],
                identity_status="unresolved",
                ordinal_status="unresolved",
                count_status="unresolved",
            )
        self._save("sealed", ground=ground, starting=frozen, coeff=result, decision=info)
        evaluation = {}
        if result is not None:
            try:
                end = self._draw("endpoint")
                stats = statistics(end.data, result, end.core)
                evaluation = dict(
                    # The endpoint may re-diagonalize the sealed span for
                    # reporting. Never feed its rotation back into result.
                    physical_ritz=stats["ritz"],
                    residuals=stats["ritz_residual"],
                    uncertainty=stats["ritz_radius"],
                    frozen_energy=stats["energy"],
                    frozen_residuals=stats["residual"],
                    frozen_uncertainty=stats["radius"],
                    endpoint=stats,
                )
                self._save("endpoint", **evaluation)
            except (ArithmeticError, LinAlgError) as exc:
                termination = "endpoint_unresolved"
                evaluation = dict(endpoint_error=str(exc))
        self.costs["total"] = perf_counter() - start
        return dict(
            **evaluation,
            **info,
            sector=self.state.sector,
            ground=ground,
            coeff=result,
            steps=self.events,
            costs=self.costs,
            termination=termination,
        )
