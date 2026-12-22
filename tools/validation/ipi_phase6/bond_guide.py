"""Independent oscillator proposal for local displacements and adjacent pairs."""

import math

import torch


class BondGuide:
    """A mixture of a supplied defensive law and a two-state hidden chain.

    Draw independent geometric site counts and Bernoulli bond indicators.
    Each active bond adds a quantum to both endpoints. Saturate occupations
    at the local cutoff. Marginalize the incoming bond at each site, including
    all paths that saturate a site, to evaluate the *actual* sampling density.
    """

    def __init__(self, base):
        _, n, levels = base.tables.shape
        if n < 2 or levels < 2 or base.total is not None:
            raise ValueError("need an open chain without a global occupation cutoff")
        self.base = base
        self.n = n
        self.cap = levels - 1
        # One expected site quantum and one expected pair before saturation.
        self.ratio = 1 / (n + 1)
        self.bond = 1 / (n - 1)
        levels_idx = torch.arange(levels, device=base.tables.device)
        extra = levels_idx[:, None] - torch.arange(3, device=levels_idx.device)
        mass = self.ratio ** extra.clamp_min(0).double()
        self.local = torch.where(
            levels_idx[:, None] == self.cap, mass, mass * (1 - self.ratio) * (extra >= 0)
        )

    def draw(self, count, generator):
        x = self.base.draw(count, generator)
        if count == 0:
            return x

        def random(width):
            return torch.rand(
                (count, width), device=x.device, generator=generator, dtype=torch.double
            )

        sites = (torch.log1p(-random(self.n)) / math.log(self.ratio)).long()
        pairs = random(self.n - 1) < self.bond
        sites[:, :-1] += pairs
        sites[:, 1:] += pairs
        return torch.where(random(1) < 0.5, x, sites.clamp_max_(self.cap))

    def log_prob(self, rows):
        if rows.ndim != 2 or rows.shape[1] != self.n:
            raise ValueError("wrong number of oscillator sites")
        absent = self.local.new_ones(len(rows))
        present = torch.zeros_like(absent)
        log_mass = torch.zeros_like(absent)
        for i, probabilities in enumerate(self.local[rows.T].unbind()):
            p0, p1, p2 = probabilities.unbind(1)
            edge = self.bond if i < self.n - 1 else 0.0
            absent, present = (
                (1 - edge) * (absent * p0 + present * p1),
                edge * (absent * p1 + present * p2),
            )
            scale = absent + present
            log_mass += scale.log()
            # A saturated edge can force a node in the hidden component.
            safe = torch.where(scale > 0, scale, 1.0)
            absent, present = absent / safe, present / safe
        return torch.logaddexp(log_mass, self.base.log_prob(rows)) - math.log(2)
