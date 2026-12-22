"""Finite vibronic Hamiltonians evaluated on int64 bra rows, in eV."""

from math import pi, sqrt

import torch

from nqs_torch.hilbert import Q, Space

from ._rows import Connections


def _inputs(x, width):
    if x.dtype != torch.int64 or x.ndim != 2 or x.shape[1] != width:
        raise ValueError(f"expected int64 configurations with {width} sites")


def _pack(x, diagonal, deltas, values):
    owner, col = torch.where(values != 0)
    offsets = torch.zeros(len(x) + 1, dtype=torch.long, device=x.device)
    offsets[1:] = (values != 0).sum(1).cumsum(0)
    return Connections(diagonal, offsets, x[owner] + deltas[owner, col], values[owner, col])


def _shifts(x, levels):
    # Both directions at each oscillator, including exact zero at a hard wall.
    m = x.shape[1]
    eye = torch.eye(m, device=x.device, dtype=x.dtype)
    delta = torch.cat((-eye, eye))
    values = torch.cat((x, (x + 1) * (x < levels - 1)), 1).double().sqrt()
    return delta, values


class TwoSurface:
    """Parity-reduced linear vibronic coupling with a diagonal harmonic bath.

    The first surface has the selected odd parity. The second has even parity.
    Modes that change parity have off-diagonal linear couplings only. The
    other modes have surface-dependent diagonal linear couplings only.
    """

    def __init__(
        self,
        omega,
        linear,
        flip,
        offset,
        *,
        slope=(0.0, 0.0),
        levels,
        total=None,
        zero_point=True,
        device=None,
    ):
        def tensor(a):
            return torch.as_tensor(a, device=device, dtype=torch.float64)

        self.omega = tensor(omega)
        self.linear = tensor(linear)
        self.flip = tensor(flip)
        self.offset = tensor(offset)
        self.slope = tensor(slope)
        self.modes = len(self.omega)
        self.levels = levels
        self.total = total
        self.zero_point = zero_point
        self.parity = self.flip != 0
        if (
            self.linear.shape != (2, self.modes)
            or self.flip.shape != (self.modes,)
            or self.offset.shape != (2,)
            or self.slope.shape != (2,)
        ):
            raise ValueError("incompatible surface dimensions")
        if (
            levels < 2
            or (total is not None and not 0 <= total < levels)
            or (self.linear[:, self.parity] != 0).any()
            or not self.parity.any()
        ):
            raise ValueError("invalid local levels, total cutoff or parity couplings")
        if not all(
            torch.isfinite(a).all()
            for a in (self.omega, self.linear, self.flip, self.offset, self.slope)
        ):
            raise ValueError("nonfinite surface parameter")

    @property
    def space(self):
        """Product domain. The optional total cutoff is imposed by the proposal and rows."""
        return Space([[Q()] * self.levels for _ in range(self.modes)])

    def surface(self, x):
        return 1 - (x * self.parity).sum(1) % 2

    def local_matrices(self):
        """Uncoupled local blocks, excluding the electronic offsets."""
        n = torch.arange(self.levels, device=self.omega.device, dtype=self.omega.dtype)
        q = torch.diag((n[1:] / 2).sqrt(), 1)
        return self.omega[:, None, None] * torch.diag(n + 0.5 * self.zero_point) + self.linear[
            :, :, None, None
        ] * (q + q.T)

    def connections(self, x, tau=1.0):
        _inputs(x, self.modes)
        side = self.surface(x)
        diag = (x.double() + 0.5 * self.zero_point) @ self.omega + (self.offset + tau * self.slope)[
            side
        ]
        delta, coef = _shifts(x, self.levels)
        if self.total is not None:
            coef[:, self.modes :] *= x.sum(1, keepdim=True) < self.total
        coeff = (self.linear[side] + tau * self.flip) / sqrt(2)
        return _pack(x, diag, delta.expand(len(x), -1, -1), coef * coeff.repeat(1, 2))


class PeierlsChain:
    """Open, half-filled PPP–Peierls chain. Sites are [up, down, phonons].

    Each spin string uses increasing site order. A nearest-neighbor move
    crosses no fermionic modes. The free path retains all zero-point terms.
    """

    def __init__(
        self, n, *, nmax=2, t=2.539, u=10.06, omega=0.2, gamma=0.602, coupling=0.115, device=None
    ):
        if n < 2 or n % 2 or nmax < 0 or omega <= 0 or t <= 0 or coupling < 0:
            raise ValueError("expected an even open chain and physical oscillator parameters")
        self.n = self.modes = n
        self.levels = nmax + 1
        self.t, self.u = t, u
        self.spring = omega * sqrt(2)
        self.g = sqrt(coupling * pi * self.spring / (2 * t))
        self.force = 2 * gamma * t * self.g
        self.omega = torch.full((n,), self.spring, dtype=torch.float64, device=device)
        self.omega[0] = self.omega[-1] = omega
        bonds = torch.arange(n - 1, device=device)
        lengths = torch.tensor([1.35, 1.46], device=device, dtype=torch.float64)[bonds % 2]
        self.positions = self.omega.new_zeros((n, 2))
        self.positions[1:, 0] = lengths.cumsum(0) * sqrt(3) / 2
        self.positions[1:, 1] = (lengths * (1 - 2 * (bonds % 2))).cumsum(0) / 2
        dist = torch.linalg.vector_norm(self.positions[:, None] - self.positions[None, :], dim=2)
        self.repulsion = (u / torch.sqrt(1 + (dist * (u / 14.397)) ** 2)).fill_diagonal_(0.0)

    @property
    def space(self):
        up = [Q(), Q(1, 1, 0)]
        down = [Q(), Q(1, -1, 0)]
        return Space(
            [up] * self.n + [down] * self.n + [[Q()] * self.levels] * self.n, target=Q(self.n, 0, 0)
        )

    def electronic_diagonal(self, d):
        up, down = d.double().chunk(2, 1)
        q = up + down - 1
        return self.u * ((up - 0.5) * (down - 0.5)).sum(1) + 0.5 * ((q @ self.repulsion) * q).sum(1)

    def connections(self, x, tau=1.0):
        n = self.n
        _inputs(x, 3 * n)
        b = len(x)
        d, y = x.split([2 * n, n], 1)
        diag = tau * self.electronic_diagonal(d) + (y.double() + 0.5) @ self.omega
        delta, v = _shifts(y, self.levels)
        v = v / 2
        bond = torch.arange(n - 1, device=x.device)
        i = torch.cat((bond, bond + n))
        j = i % n
        sign = d[:, i + 1] - d[:, i]
        hop = -self.t * sign.abs().double()
        raw = [hop]
        # Columns describe local changes. Decode only the nonzero ones.
        modes = [i]
        shifts = [torch.full_like(i, -1)]
        shifts2 = [torch.full_like(i, -1)]

        def append(val, h, b1, b2=None):
            raw.append(val)
            modes.append(h if h is not None else torch.full_like(b1, -1))
            shifts.append(b1)
            shifts2.append(b2 if b2 is not None else torch.full_like(b1, -1))

        for a in (0, n):
            append(-tau * self.force * v[:, a : a + 1], None, bond[:1] + a)
            append(tau * self.force * v[:, a + n - 1 : a + n], None, bond[:1] + a + n - 1)
            for c in (0, n):
                append(
                    -tau * self.spring * v[:, bond + a] * v[:, bond + 1 + c],
                    None,
                    bond + a,
                    bond + 1 + c,
                )
            for offset in (0, 1):
                r = j + offset + a
                append(tau * self.g * (2 * offset - 1) * hop * v[:, r], i, r)
        val = torch.cat(raw, 1)
        row, k = torch.where(val != 0)
        off = torch.zeros(b + 1, dtype=x.dtype, device=x.device)
        off[1:] = (val != 0).sum(1).cumsum(0)
        z = x[row]
        ix = torch.arange(len(z), device=x.device)
        a = torch.cat(modes)[k]
        left = a.clamp_min(0)
        change = (a >= 0) * (z[ix, left + 1] - z[ix, left])
        z[ix, left] += change
        z[ix, left + 1] -= change
        for ids in (shifts, shifts2):
            r = torch.cat(ids)[k]
            z[ix, 2 * n + r % n] += (r >= 0) * (2 * (r // n) - 1)
        return Connections(diag, off, z, val[row, k])

    def factor_actions(self, d, y, u, v, electronic, vibration, tau=1.0):
        """Stream (weight, A U, B V) for independently sized input pools."""
        n = self.n
        h_e = tau * self.electronic_diagonal(d)[:, None] * u
        h_v = ((y.double() + 0.5) @ self.omega)[:, None] * v

        # A tile is local to the bra pool. The two pools may be different
        # sizes, even empty on one rank. Always yield the same bond order.
        def scatter(values, x, rows, ids, size):
            out = values.new_zeros((size, len(x), values.shape[1]))
            out[ids, rows] = values
            return out

        def evaluate(fn, rows, template):
            if not len(rows):
                return template[:0]
            return torch.cat([fn(b) for b in rows.split(8192)])

        def position(sites, pair=False):
            # Group all valid ladder moves before evaluating neural columns.
            width = len(sites)
            nterms = 4 if pair else 2
            s = sites.repeat_interleave(nterms)
            code = torch.arange(nterms, device=y.device).repeat(width)
            a = code % 2
            mass = (y[:, s] + a) * (y[:, s] + a < self.levels)
            if pair:
                b = code // 2
                mass = mass * (y[:, s + 1] + b) * (y[:, s + 1] + b < self.levels)
            row, idx = torch.where(mass > 0)
            z = y[row]
            r = torch.arange(len(row), device=y.device)
            z[r, s[idx]] += 2 * a[idx] - 1
            if pair:
                z[r, s[idx] + 1] += 2 * (code[idx] // 2) - 1
            coeff = mass[row, idx].double().sqrt() * (0.25 if pair else 0.5)
            val = coeff[:, None] * evaluate(vibration, z, v)
            return scatter(val, y, row, idx, len(s)).unflatten(0, (width, nterms)).sum(1)

        bonds = torch.arange(n - 1, device=d.device)
        first = prev = position(bonds[:1])[0]
        tile = max(1, min(16, 32768 // max(len(d), len(y), 1)))
        for sites in bonds.split(tile):
            ix = torch.cat((sites, sites + n))
            row, idx = torch.where(d[:, ix] != d[:, ix + 1])
            z = d[row]
            ids = torch.arange(len(row), device=d.device)
            z[ids, ix[idx]] = 1 - z[ids, ix[idx]]
            z[ids, ix[idx] + 1] = 1 - z[ids, ix[idx] + 1]
            h = scatter(evaluate(electronic, z, u), d, row, idx, len(ix))
            hop = h.unflatten(0, (2, len(sites))).sum(0)
            curr = position(sites + 1)
            for a, bv in zip(hop.unbind(0), curr.unbind(0), strict=True):
                yield -tau * self.t * self.g, a, bv - prev
                prev = bv
            h_e -= self.t * hop.sum(0)
            h_v -= tau * self.spring * position(sites, pair=True).sum(0)
        h_v += tau * self.force * (prev - first)
        yield 1.0, h_e, v
        yield 1.0, u, h_v
