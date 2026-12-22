"""Reconstruct a sealed sum of neural bath responses for independent measurements.

The training code may fit corrections in successive small frames. Treat their
coefficients as additive amplitudes of one state. Every image is evaluated at
the requested physical coupling, including the crossing terms between surfaces.
"""

from copy import copy

import torch

from nqs_torch.models.vibronic import Features

from .bath_response import BathResponse


def _readout(frame, theta, levels, seed):
    if frame.shape[1] != len(theta) + 1 or not torch.isfinite(theta).all():
        raise ValueError("invalid frozen response readout")
    net = Features(1, len(theta), torch.Generator().manual_seed(seed))
    hidden = net(torch.arange(levels, dtype=torch.double)[:, None])
    params = theta * (1 + 0.1 * torch.tanh(hidden * theta))
    return frame[:, 0] + params @ frame[:, 1:].T


def _passive_frame(b, upper, strings, center):
    """Rebuild the separable kernel from local matrix exponentials at the frozen shift."""
    if not center < b.upper_floor:
        raise ValueError("no positive gap above the expansion center")
    if (
        strings.ndim != 2
        or not len(strings)
        or strings.shape[1] != len(upper)
        or strings.dtype != torch.long
        or strings[:, b.site].any()
        or (strings < 0).any()
        or (strings >= b.levels).any()
    ):
        raise ValueError("invalid passive string")
    # The occupations are in the local lower-surface basis. Exponentiate the
    # shifted operators directly, independently of the training eigensystem.
    shifted = upper - torch.diag_embed(torch.linalg.eigvalsh(upper)[:, :1].expand(-1, b.levels))
    kernel = torch.linalg.matrix_exp(-b.times[:, None, None, None] * shifted)
    modes = torch.arange(len(upper))
    products = kernel.permute(1, 3, 0, 2)[modes, strings].transpose(1, 2)
    part = copy(b)
    part.cache = type(b.cache)()
    part.products = products.flatten(0, 1)
    part.images = (upper @ part.products.unsqueeze(-1)).squeeze(-1)
    part.weights = b.weights * torch.exp((center - b.energy) * b.times)
    part.width = len(b.protected) + len(strings) * len(b.indices)
    return part


class _Selected(BathResponse):
    """Exact upper action on a bounded set of strings and its entire exterior.

    For each site, group profiles by all other occupations. Each group
    then has a single small local matrix action. Lookup a missing group
    at a zero sentinel, independently of the central amplitude.
    """

    def __init__(self, b, upper, strings, profiles):
        self.frame, self.site, self.levels = b.frame, b.site, b.levels
        self.protected, self.indices = b.protected, b.indices
        self.width = len(self.protected) + len(self.indices)
        if (
            profiles.shape != (len(strings), len(self.indices))
            or not torch.isfinite(profiles).all()
            or strings.shape != (len(strings), len(upper))
            or strings.dtype != torch.long
            or not len(strings)
            or (strings[:, b.site] != 0).any()
            or (strings < 0).any()
            or (strings >= b.levels).any()
            or b.levels > 256
        ):
            raise ValueError("invalid selected response")
        rows = [bytes(row) for row in strings.tolist()]
        self.support = {row: i + 1 for i, row in enumerate(rows)}
        if len(self.support) != len(rows):
            raise ValueError("duplicate passive source")
        self.values = torch.nn.functional.pad(profiles, (0, 0, 1, 0))
        self.actions = []
        for j, a in enumerate(upper):
            if j == b.site:
                continue
            fibers = {}
            ids = [fibers.setdefault(w[:j] + w[j + 1 :], len(fibers) + 1) for w in rows]
            values = profiles.new_zeros(len(fibers) + 1, b.levels, len(b.indices))
            values[ids, strings[:, j]] = profiles
            self.actions.append((j, fibers, a @ values))

    def _spectators(self, x):
        words = [bytes(r) for r in x.tolist()]
        value = self.values[[self.support.get(w, 0) for w in words]]
        image = torch.zeros_like(value)
        for j, groups, action in self.actions:
            ids = [groups.get(w[:j] + w[j + 1 :], 0) for w in words]
            image += action[ids, x[:, j]]
        return torch.stack((value, image), 0).unsqueeze(-1)


class FrozenBath:
    """Only expose the conditional evaluation needed by the post-seal judge."""

    def __init__(self, op, cfg, record):
        self.base = b = BathResponse(
            op,
            cfg["free_index"],
            poles=cfg.get("poles", 20),
            capacity=32768,
            relaxed=cfg["relaxed"],
            enriched=cfg["enriched"],
        )
        self.law, self.frame, self.site, self.levels = b.law, b.frame, b.site, b.levels
        self.tau, self.center = record["tau"], record["center"]
        self.parts = [b]
        self.readouts = [_readout(record["frame"], record["theta"], self.levels, cfg["seed"])]
        patches = record.get("patches", [])
        if patches:
            upper = b.frame.rotation.mT @ op.local_matrices()[1] @ b.frame.rotation
            for patch in patches:
                matrix = patch["coeff"]
                if matrix[:, 0].any() or matrix[: len(b.protected)].any():
                    raise ValueError("residual has a duplicate anchor or protected amplitude")
                if "profiles" in patch:
                    self.parts.append(_Selected(b, upper, patch["strings"], patch["profiles"]))
                else:
                    self.parts.append(_passive_frame(b, upper, patch["strings"], self.center))
                self.readouts.append(
                    _readout(matrix, patch["theta"], self.levels, patch.get("seed", cfg["seed"]))
                )
        for part, w in zip(self.parts, self.readouts, strict=True):
            if w.shape != (self.levels, part.width) or not torch.isfinite(w).all():
                raise ValueError("invalid response shape or non-finite values")

    @property
    def state(self):
        return self.tau, self.center, self.readouts

    def ladder(self, rows, tau, center, coefficients, at):
        if tau != self.tau or center != self.center:
            raise ValueError("inconsistent frozen response")
        q, h = self.base.ladder(rows, tau, center, coefficients[0], at)
        for part, r in zip(self.parts[1:], coefficients[1:], strict=True):
            dq, dh = part.ladder(rows, tau, center, r, at)
            q.add_(dq)
            h.add_(dh)
        return q, h
