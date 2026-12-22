"""A single shared readout for disconnected oscillator creation products.

For a vacuum anchor q, write the first-order response as q(D+W) + U,
where D and W create the mean displacement and adjacent pair and U is
the centered electronic response with one quantum. Add the profile
q(D+W)^2/2 + U(D+W). Its three- and four-quantum components solve the
second-order free equation exactly away from poles. This does not include
the connected two-force response. The coefficient is learned, not set by
the path coordinate.
"""

import torch

from .cross import CrossChart, CrossState
from .linked import creations, fields
from .orbital_mixed import OrbitalFeatures


class CloudState(CrossState):
    """Retain both mixed responses and trade one surplus readout for the cloud."""

    mean: torch.Tensor
    scale: torch.Tensor
    displacement: torch.Tensor
    pairs: torch.Tensor
    keep: torch.Tensor

    @torch.no_grad()
    def __init__(self, source, guide, count, seed, op):
        el = source.electronic
        if not isinstance(el, OrbitalFeatures):
            raise ValueError("require a complete mixed response on the vacuum anchor")
        super().__init__(source, guide, count, seed)
        n = op.n
        spare = torch.arange(7 * n // 2, len(self.theta), device=self.theta.device)
        available = (
            (spare != el.base.base.slot)
            & (~torch.isin(spare + 1, el.slots))
            & (~torch.isin(spare + 1, el.base.slots))
        )
        if not available.any():
            raise ValueError("one surplus readout is required")
        self.slot = int(spare[available][0])
        self.vib[self.slot] = 0
        self.elec[self.slot] = 0
        keep = torch.ones_like(self.theta)
        keep[self.slot] = 0
        self.register_buffer("keep", keep)
        force, d, w = fields(op, el.base.base.bank.bonds.optical)
        self.register_buffer("mean", force)
        self.register_buffer("scale", -0.5 * op.t * op.g / op.omega)
        self.register_buffer("displacement", d)
        self.register_buffer("pairs", w)

    def emission(self, x, left):
        if left:
            bank = self.electronic.base.base.bank
            q = bank.bonds(x)[0][:, None]
            even, odd = bank.response(x, bank.bonds).chunk(2, 1)
            u = (even + odd - q * self.mean) * self.scale
            return torch.cat((q, u), 1)
        single, pair, square = creations(x, self.displacement, self.pairs)
        pure = (single * 0.5 + pair) @ self.displacement + 0.5 * square
        return torch.cat((pure[:, None], single + pair), 1)

    def _factors(self, rows, left, theta):
        v, d = super()._factors(rows, left, theta * self.keep)
        return v, d * torch.cat((self.keep, self.keep))

    def _columns(self, x, left, theta):
        a = self.emission(x, left)
        if not left:
            a = a * theta[self.slot]
        return torch.cat((self._factors(x, left, theta)[0], a), 1)

    def amplitude(self, x, theta=None, *, log_scale=0.0):
        t = self.theta if theta is None else theta
        e = self.n_electronic
        value = (self._columns(x[:, :e], True, t) * self._columns(x[:, e:], False, t)).sum(1)
        if isinstance(log_scale, float) and log_scale == 0.0:
            return value
        return value * torch.exp(-torch.as_tensor(log_scale, dtype=t.dtype, device=t.device))

    def factor_values(self, d, y):
        def el(rows):
            return self._columns(rows, True, self.theta)

        def vib(rows):
            return self._columns(rows, False, self.theta)

        return el(d), vib(y), el, vib

    def chart(self, indices=None):
        if indices is None:
            indices = torch.arange(len(self.theta), device=self.theta.device)
        return CloudChart(self, self.theta.detach().clone(), indices)


class CloudChart(CrossChart):
    """The same separable factors contribute to the value and to one JVP."""

    def __init__(self, model, theta, indices):
        super().__init__(model, theta, indices)
        weights = torch.cat(
            (theta[model.slot : model.slot + 1], (indices == model.slot).to(theta.dtype))
        )
        self.mix = torch.cat((self.mix, weights.expand(len(model.mean) + 1, -1)), 0)

    def factor(self, x, left):
        return torch.cat((super().factor(x, left), self.model.emission(x, left)), 1)
