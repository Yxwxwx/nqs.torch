"""Opt-in conditional refinement for the validation STNQS driver."""

from __future__ import annotations

from dataclasses import dataclass, replace
from time import perf_counter
from typing import Callable

from _st_cycle import Frame, joint_step, labels
from torch.linalg import LinAlgError  # pyright: ignore[reportAttributeAccessIssue]


@dataclass(frozen=True)
class FusionRounds:
    """Adapt a replayable, append-only feature provider to NeuralSpace.outer.

    grow(measure, batch, coefficients, step, discover) returns a *new*
    measurement callable and the first probe index. Its columns must be
    [unchanged old bank, new predictions, independent probes]. The provider
    owns its immutable model snapshot and caches. Save its recipe separately
    alongside the driver events for offline replay. No judge inputs are used.
    """

    grow: Callable
    gated: bool = True

    def __call__(self, driver, frozen, info):
        roots = info["computed_roots"]
        start, stop = roots[0], roots[-1] + 1
        if start == 0:
            return driver.refine(frozen, info, mode="physical")
        frame = Frame(
            frozen,
            frozen[:, start:stop],
            (frozen[:, :start], frozen[:, stop : stop + 1]),
        )
        window = info["window"]
        for step in range(driver.state.refine):
            previous = driver.state
            begin = perf_counter()
            name = f"fusion/{step}"
            event: dict[str, object] = dict(label=name)
            try:
                train = driver._draw(name + "/train")
                c, meta = labels(train.data, frame, window, switch=self.gated)
                event.update(meta)
                measure, probe = self.grow(previous.measure, train, c, step, meta["discovery"])
                driver.state = replace(previous, measure=measure)
                fit = driver._draw(name + "/fit")

                def draw(role):
                    batch = driver._draw(f"{name}/{role}")
                    return batch.data, batch.core

                candidate, result = joint_step(
                    fit.data,
                    frame,
                    window,
                    draw,
                    new_index=len(frame.active),
                    probe_index=probe,
                    protect_fold=self.gated,
                    limit=min(previous.max_rank, fit.data.size(-1)),
                )
            except (ArithmeticError, LinAlgError) as exc:
                driver.state = previous
                event.update(status="numerical_rejection", reason=str(exc))
            except Exception:
                driver.state = previous
                raise
            else:
                # A physical veto can still retain independent exploratory columns.
                frame = candidate
                event.update(result, active=frame.active, report=frame.report)
            event["seconds"] = perf_counter() - begin
            driver.events.append(event)
            driver._save(name, **event)
        return frame.report
