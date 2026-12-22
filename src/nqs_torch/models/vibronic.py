"""Signed electronic and oscillator factors for a single physical state."""

from heapq import heappop, heappush
from math import pi, sqrt

import torch
from torch import nn


def orbital_frame(n, *, device=None):
    if n < 2 or n % 2:
        raise ValueError("an even chain is required")
    i = torch.arange(1, n + 1, device=device, dtype=torch.float64)
    return (2 / (n + 1)) ** 0.5 * torch.sin(pi / (n + 1) * i[:, None] * i[: n // 2 + 1])


def singlet_components(d, orbitals):
    """Return the coherent components before spin summation, in alpha-beta order."""
    n = orbitals.shape[-2]
    occ = d.reshape(len(d), 2, n).argsort(dim=-1, descending=True, stable=True)[:, :, : n // 2]
    if orbitals.ndim == 2:
        mat = orbitals[occ]
    else:
        idx = torch.arange(len(d), device=d.device)
        mat = orbitals[idx[:, None, None], occ]
    base = torch.linalg.det(mat[..., :-1])
    single = torch.linalg.det(torch.cat((mat[..., :-2], mat[..., -1:]), -1))
    return base[:, 0] * base[:, 1], single[:, 0] * base[:, 1], base[:, 0] * single[:, 1]


def singlet_amplitude(d, orbitals, optical):
    gs, up, down = singlet_components(d, orbitals)
    return (up + down) / sqrt(2) if optical else gs


def low_products(local_energies, offsets, parity, count):
    """Ascending eigenproducts of a two-surface uncoupled oscillator bath.

    A mode changing electronic parity must have monotone bare oscillator energies.
    On each surface partition the odd modes by the first occupied odd site.
    """
    e = local_energies.tolist()
    bias = offsets.tolist()
    odd = parity.tolist()
    modes = len(odd)
    sites = [j for j, active in enumerate(odd) if active]
    if count < 1 or not sites:
        raise ValueError("expected a positive count and a nonempty parity mask")
    heap = []
    seen = set()

    def insert(x):
        if x in seen:
            return
        seen.add(x)
        side = 1 - sum(x[j] for j in sites) % 2
        value = bias[side] + sum(e[side][j][k] for j, k in enumerate(x))
        heappush(heap, (value, x))

    vacuum = (0,) * modes
    insert(vacuum)
    for i in sites:
        insert(vacuum[:i] + (1,) + vacuum[i + 1 :])
    result = []
    while heap and len(result) < count:
        energy, x = heappop(heap)
        result.append((energy, x))
        # Same-surface neighbors. Any even parity configuration can be reduced
        # to vacuum by removing pairs. Odd parity leaves a single quantum.
        for j in range(modes):
            if not odd[j] and x[j] + 1 < len(e[0][j]):
                insert(x[:j] + (x[j] + 1,) + x[j + 1 :])
        for k, i in enumerate(sites):
            for j in sites[k:]:
                y = list(x)
                y[i] += 1
                y[j] += 1
                if y[i] < len(e[0][i]) and y[j] < len(e[0][j]):
                    insert(tuple(y))
    return result


def product_values(y, columns):
    """Evaluate signed local products without dividing by a center amplitude."""
    p = columns.new_ones((len(y), len(columns)))
    for j in range(y.shape[1]):
        p = p * columns[:, j, :].T[y[:, j]]
    return p


class ProductVibronicNQS(nn.Module):
    """One signed state with a fixed anchor and coupled nonlinear readouts.

    Each callable bank supplies (profile, hidden) on its own sites. Column zero
    of the profiles is the anchor. One real readout per remaining channel
    controls both factors. A zero readout has a live vibrational differential.
    """

    def __init__(
        self,
        electronic,
        vibration,
        n_electronic,
        rank,
        *,
        linear=False,
        device=None,
        anchor_tangent=False,
    ):
        super().__init__()
        self.electronic = electronic
        self.vibration = vibration
        self.n_electronic = n_electronic
        self.linear = linear
        self.anchor_tangent = anchor_tangent
        self.theta = nn.Parameter(torch.zeros(rank - 1, dtype=torch.float64, device=device))

    def _factors(self, rows, left, theta):
        data, hidden = (self.electronic if left else self.vibration)(rows)
        t = hidden * theta
        val = t.tanh()
        deriv = (1 - val.square()) * hidden
        if left:
            f, d = 1 + 0.1 * val, 0.1 * deriv
            if self.linear:
                f, d = torch.ones_like(f), torch.zeros_like(d)
        elif self.anchor_tangent:
            # Preserve the requested physical response exactly at zero output.
            f, d = theta * (1 + 0.1 * val), 1 + 0.1 * (val + theta * deriv)
            if self.linear:
                f, d = theta.expand_as(val), torch.ones_like(val)
        else:
            f, d = theta + 0.1 * val, 1 + 0.1 * deriv
            if self.linear:
                d = 1 + 0.1 * hidden
                f = d * theta
        return torch.cat((data[:, :1], data[:, 1:] * f), 1), data[:, 1:] * d

    real_amplitudes = True
    amplitude_supports_row_scale = True

    def amplitude(self, x, theta=None, *, log_scale=0.0):
        e = self.n_electronic
        t = self.theta if theta is None else theta
        values = (self._factors(x[:, :e], True, t)[0] * self._factors(x[:, e:], False, t)[0]).sum(1)
        if isinstance(log_scale, float) and log_scale == 0.0:
            return values
        return values * torch.exp(-torch.as_tensor(log_scale, device=x.device, dtype=values.dtype))

    def factor_values(self, d, y):
        """Return matched electronic and vibrational amplitude factors."""

        def electronic(rows):
            return self._factors(rows, True, self.theta)[0]

        def vibration(rows):
            return self._factors(rows, False, self.theta)[0]

        return electronic(d), vibration(y), electronic, vibration

    def forward(self, x):
        return self.amplitude(x).to(torch.complex128).log()

    def jvp(self, x, delta):
        return torch.func.jvp(lambda t: self.amplitude(x, t), (self.theta,), (delta,))[1]

    def chart(self, indices=None):
        if indices is None:
            indices = torch.arange(len(self.theta), device=self.theta.device)
        return ProductChart(self, self.theta.detach().clone(), indices)


class ProductChart:
    """Freeze a state and selected readout directions, replayable on arbitrary rows."""

    def __init__(self, model, theta, indices):
        self.model = model
        self.theta = theta
        self.indices = indices.clone()
        r = len(theta) + 1
        m = len(indices)
        self.mix = theta.new_zeros((r + 2 * m, 1 + m))
        self.mix[:r, 0] = 1.0
        self.mix[r : r + m, 1:] = self.mix[r + m :, 1:] = torch.eye(
            m, dtype=theta.dtype, device=theta.device
        )

    def factor(self, x, left):
        v, d = self.model._factors(x, left, self.theta)
        a, b = v[:, self.indices + 1], d[:, self.indices]
        return torch.cat((v, a, b) if left else (v, b, a), 1)

    def left(self, d):
        return self.factor(d, True)

    def right(self, y):
        return self.factor(y, False)

    def __call__(self, x):
        n = self.model.n_electronic
        return (self.left(x[:, :n]) * self.right(x[:, n:])) @ self.mix


class Features(nn.Module):
    def __init__(self, n, m, gen):
        super().__init__()
        for name, a, b in [("first", n, 32), ("second", 32, 32), ("output", 32, m)]:
            self.register_buffer(
                name,
                torch.randn((a, b), device=gen.device, dtype=torch.float64, generator=gen)
                / sqrt(a),
            )

    def forward(self, x):
        return (((x @ self.first).tanh() @ self.second).tanh() @ self.output).tanh()


class Phonons(nn.Module):
    products: torch.Tensor

    def __init__(self, products, gen, reflect, characters=None):
        super().__init__()
        self.register_buffer("products", products)
        self.reflect = reflect
        self.register_buffer("characters", characters)
        self.features = Features(products.shape[1], len(products) - 1, gen)

    def forward(self, y):
        amp = product_values(y, self.products)
        h = self.features(y.double())
        if self.reflect:
            sign = 1 - 2 * (y.sum(1, keepdim=True) % 2)
            if self.characters is not None:
                sign = sign * self.characters
            amp = 0.5 * (amp + sign * product_values(y.flip(1), self.products))
            h = 0.5 * (h + self.features(y.flip(1).double()))
        return amp, h


class Identity(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, d):
        return d.new_ones((len(d), self.m + 1), dtype=torch.float64), d.new_zeros(
            (len(d), self.m), dtype=torch.float64
        )


class ChargeBondFeatures(nn.Module):
    """Spin-summed, charge-conditioned orbital responses in two reflection sectors."""

    kind: torch.Tensor
    index: torch.Tensor

    def __init__(self, n, optical, roles, gen, response=None):
        super().__init__()
        from ._vibronic_response import OpenShellBonds

        self.bonds = OpenShellBonds(n, optical, device=gen.device)
        self.features = Features(n, len(roles) - 1, gen)
        self.response = response
        kinds = (
            "charge",
            "bond",
            "force",
            "asymmetric",
            "pair",
            "displace",
            "response",
            "response_odd",
        )
        self.register_buffer(
            "kind", torch.tensor([kinds.index(k) for k, _ in roles[1:]], device=gen.device)
        )
        self.register_buffer("index", torch.tensor([j for _, j in roles[1:]], device=gen.device))
        self.n = n

    def forward(self, d):
        a, b = self.bonds(d)
        q = (d[:, : self.n] + d[:, self.n :] - 1).double()
        hidden = 0.5 * (self.features(q).square() + self.features(q.flip(1)).square())
        n = self.n
        # Spin-summed hopping is the orbital derivative. Reflection-odd
        # coefficients must multiply reflection-odd oscillator factors.
        zero = a[:, None] * 0
        force = torch.cat([b, zero], 1) - torch.cat([zero, b], 1)
        bond = 0.5 * (b + b.flip(1))
        i = self.index
        j = i % (n // 2)
        charge = torch.stack([(q[:, : n - k] * q[:, k:]).sum(1) / sqrt(n - k) for k in range(n)], 1)
        feature = torch.where(i < n, charge[:, i % n], hidden)
        columns = torch.where(self.kind == 0, feature * a[:, None], bond[:, j])
        columns = torch.where(self.kind == 2, 0.5 * (force - force.flip(1))[:, j], columns)
        columns = torch.where(self.kind == 3, 0.5 * (force + force.flip(1))[:, j], columns)
        columns = torch.where(self.kind == 4, a[:, None], columns)
        columns = torch.where((self.kind > 0) & (i >= n // 2), columns * hidden, columns)
        if self.response is not None:
            resolved = self.response(d, self.bonds)
            columns = torch.where(self.kind == 5, a[:, None], columns)
            index = i + (self.kind == 7) * (resolved.shape[1] // 2)
            columns = torch.where(self.kind >= 6, resolved[:, index % resolved.shape[1]], columns)
        return torch.cat([a[:, None], columns], 1), hidden


def peierls_state(
    n,
    levels,
    width,
    *,
    optical=False,
    excited_end=False,
    device=None,
    linear=False,
    seed=0,
    phonon_to_hopping=None,
):
    """Hückel singlet with inversion-adapted electronic and vibrational responses."""
    from ._vibronic_response import OrbitalResponse, chain_responses, conditioned_chain

    if width < 1 or n < 2 or n % 2:
        raise ValueError("expected positive width and an even open chain")
    gen = torch.Generator(device=device or "cpu").manual_seed(seed)
    response = None
    factory = chain_responses
    if phonon_to_hopping is not None and levels > 1:
        ratios = torch.as_tensor(phonon_to_hopping, dtype=torch.float64, device=gen.device)
        if (
            ratios.shape != (n,)
            or not torch.isfinite(ratios).all()
            or (ratios <= 0).any()
            or not torch.equal(ratios, ratios.flip(0))
        ):
            raise ValueError("expected positive inversion-symmetric phonon to hopping ratios")
        factory = conditioned_chain
        response = OrbitalResponse(ratios, 1.0, lowering=excited_end)
    products, roles = factory(n, levels, width + 1, excited_end, device=gen.device)
    characters = torch.tensor(
        [-1 if k in ("asymmetric", "response_odd") else 1 for k, _ in roles], device=gen.device
    )
    return ProductVibronicNQS(
        ChargeBondFeatures(n, optical, roles, gen, response),
        Phonons(products, gen, True, characters),
        2 * n,
        width + 1,
        device=gen.device,
        linear=linear,
        anchor_tangent=True,
    )
