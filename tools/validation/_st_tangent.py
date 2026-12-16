"""A shared, matrix-free tangent for nonlinear multi-output validation models."""

from __future__ import annotations

import torch
from _st_block import Metric, objective, total
from _st_response import amplitudes

from nqs_torch.gradient._amplitude import RealParameterLayout
from nqs_torch.optimizer.solver import conjugate_gradient


class Tangent:
    """One immutable linearization on weighted physical rows.

    The metric and loss can use different shifts. For instance, a folded
    objective can use the Grassmann metric at the lower boundary. The
    physical channel is always the first one. Parameters are real even for
    complex output columns.
    """

    @torch.no_grad()
    def __init__(
        self,
        rows,
        model,
        *,
        mode,
        shift,
        metric,
        metric_shift=None,
        horizontal=False,
        chunk=8192,
        group=None,
    ):
        self.rows = rows
        self.layout = RealParameterLayout(model)
        self.version = self.layout.version_signature()
        self.chunk = chunk
        self.group = group
        if metric not in ("physical", "shifted", "center"):
            raise ValueError("unknown tangent space")
        # Store the unshifted pair (Psi, -H Psi) once; transform cotangents
        # back to these coordinates before the shared VJP.
        x, mh = rows.evaluate(lambda t: amplitudes(model, t), chunk=chunk)
        y = -mh if mode == "physical" else shift * x + mh
        result = objective(x, y, mode, horizontal=horizontal, group=group)
        self.value = result.value
        gx, gy = result.cotangent
        self.force = self._pull(gx, -gy) if mode == "physical" else self._pull(gx + shift * gy, gy)
        self.shift = (
            None if metric == "physical" else shift if metric_shift is None else metric_shift
        )
        base = x if self.shift is None else self.shift * x + mh
        self.metric = Metric(base, project=metric != "center", group=group)

    def _guard(self):
        self.layout.verify()
        if self.layout.version_signature() != self.version:
            raise RuntimeError("model changed during the tangent solve")

    def _pull(self, x, y):
        self._guard()
        v = self.rows.pullback(self.layout, torch.stack((x, y)), chunk=self.chunk)
        return total(v, self.group)

    def push(self, v):
        self._guard()
        x, y = self.rows.push(self.layout, v, chunk=self.chunk)
        return self.metric.push(x if self.shift is None else self.shift * x + y)

    def pull(self, cotangent):
        g = self.metric.pull(cotangent)
        if self.shift is None:
            return self._pull(g, torch.zeros_like(g))
        return self._pull(self.shift * g, g)

    def solve(self, ridge, *, tolerance=1.0e-8, max_steps=200):
        if ridge <= 0:
            raise ValueError("positive SR damping required")

        def apply(v):
            return self.pull(self.push(v)) + ridge * v

        self._guard()
        return conjugate_gradient(apply, -self.force, tolerance=tolerance, max_steps=max_steps)
