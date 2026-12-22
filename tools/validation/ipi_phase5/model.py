"""One signed spin singlet. A bond tag and an oscillator occupation are distinct inputs."""

from copy import deepcopy
from itertools import combinations, combinations_with_replacement
from math import comb

import torch
from torch import nn
from torch.func import functional_call, grad, vmap

FP = torch.float64


def minors(m, occupation, columns):
    """Node-safe exterior product, including singular minors."""
    sites = torch.argsort(-occupation, dim=-1, stable=True)[:, :3]
    rows = m.gather(2, sites[:, None, :, None].expand(-1, 2, -1, 6))
    a, b, c = rows[..., columns].unbind(2)
    return (
        a[..., 0] * (b[..., 1] * c[..., 2] - b[..., 2] * c[..., 1])
        - a[..., 1] * (b[..., 0] * c[..., 2] - b[..., 2] * c[..., 0])
        + a[..., 2] * (b[..., 0] * c[..., 1] - b[..., 1] * c[..., 0])
    )


def encode(n):
    return torch.cat((n == 1, n == 2), -1).to(FP)


class Orbitals(nn.Module):
    """Couple two spin-3/2 orbital groups to zero in alpha-then-beta order."""

    up: torch.Tensor
    down: torch.Tensor
    cg: torch.Tensor

    def __init__(self):
        super().__init__()
        cols = list(combinations(range(6), 3))
        self.register_buffer("up", torch.tensor(cols))
        self.register_buffer(
            "down", torch.tensor([[i for i in range(6) if i not in x] for x in cols])
        )
        left = [sum(i < 3 for i in x) for x in cols]
        self.register_buffer(
            "cg",
            torch.tensor(
                [
                    (-1) ** (sum(x) - count) / (2 * comb(3, count))
                    for x, count in zip(cols, left, strict=True)
                ],
                dtype=FP,
            ),
        )
        self.electronic = nn.Sequential(nn.Linear(6, 16, dtype=FP), nn.Tanh())
        self.phonon = nn.Sequential(nn.Linear(12, 16, dtype=FP), nn.Tanh())
        self.mixer = nn.Sequential(
            nn.Linear(48, 16, dtype=FP), nn.Tanh(), nn.Linear(16, 16, dtype=FP), nn.Tanh()
        )
        self.orbitals = nn.Linear(16, 72, dtype=FP)
        self.coeff = nn.Linear(16, 2, dtype=FP)
        with torch.no_grad():
            self.orbitals.bias.copy_(torch.linalg.qr(torch.randn(2, 6, 6, dtype=FP)).Q.flatten())
            self.orbitals.weight.mul_(0.35)
            self.coeff.bias.copy_(torch.tensor([0.5, 1.0], dtype=FP))

    def forward(self, a, b, n):
        u = self.electronic((a + b - 1).to(FP))
        v = self.phonon(encode(n))
        h = self.mixer(torch.cat((u, v, u * v), -1))
        m = self.orbitals(h).view(-1, 2, 6, 6)
        det = minors(m, a, self.up) * minors(m, b, self.down)
        return (self.coeff(h) * (det * self.cg).sum(-1)).sum(-1)


def derivatives(layer, inputs):
    active = {k: v for k, v in layer.named_parameters() if v.requires_grad}

    def row(weights, *args):
        return functional_call(layer, weights, tuple(x[None] for x in args)).reshape(())

    grads = vmap(grad(row), in_dims=(None,) + (0,) * len(inputs))(active, *inputs)
    return torch.cat([t.flatten(1) for t in grads.values()], dim=1)


class Vibronic(nn.Module):
    """Three branches with a common anchor and fixed initial subtraction."""

    strings: torch.Tensor
    nums: torch.Tensor
    scale: torch.Tensor
    tags: torch.Tensor
    anchor: torch.Tensor
    phonon: torch.Tensor
    envelope: torch.Tensor
    shapes: torch.Tensor
    inverse: torch.Tensor
    reversal: torch.Tensor
    coeffs: torch.Tensor
    radix: torch.Tensor
    index: torch.Tensor
    bits: torch.Tensor
    csf: torch.Tensor

    def __init__(self, path, seed, variant="mixed"):
        if variant not in {"mixed", "bond_scalar", "frozen", "paired"}:
            raise ValueError(variant)
        super().__init__()
        self.sign = path.sign
        self.variant = variant
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            self.live = nn.ModuleDict(
                dict(
                    bond=Orbitals(),
                    direct=Orbitals(),
                    scalar=nn.Sequential(
                        nn.Linear(12, 16, dtype=FP),
                        nn.Tanh(),
                        nn.Linear(16, 16, dtype=FP),
                        nn.Tanh(),
                        nn.Linear(16, 1, dtype=FP),
                    ),
                )
            )
        self.initial = deepcopy(self.live).requires_grad_(False)
        for name, x in self.live.named_parameters():
            if variant == "frozen":
                x.requires_grad_(".coeff." in name or name.startswith("scalar.4."))
            elif variant == "bond_scalar" and name.startswith("direct."):
                x.requires_grad_(False)
        occ = torch.tensor([[int(i in a) for i in range(6)] for a in combinations(range(6), 3)])
        strings = torch.stack((occ.repeat_interleave(20, dim=0), occ.repeat(20, 1)), dim=1)
        eye = torch.eye(6, dtype=torch.long)
        tags = eye[:-1] + 2 * eye[1:]
        shapes = torch.as_tensor(path.Y)
        self.reflected = None
        if variant == "paired":
            # Development ablation only. Quadratic bond sources share the same G.
            pairs = list(combinations_with_replacement(range(5), 2))
            extra = torch.stack([eye[i] + eye[j] for i, j in pairs])
            tags = torch.cat((tags, extra))
            self.reflected = [4, 3, 2, 1, 0] + [5 + pairs.index((4 - j, 4 - i)) for i, j in pairs]
            vib = path.sector.vib
            cross = torch.stack([torch.as_tensor(vib[i] @ (vib[j] @ path.f)) for i, j in pairs], 1)
            f = torch.as_tensor(path.f)
            cross -= torch.outer(f, f @ cross)
            shapes = torch.cat((shapes, 0.2 * cross / cross.norm(dim=0)), dim=1)
        bits = 2 ** torch.arange(6)
        index = torch.full((64,), -1, dtype=torch.long)
        index[occ @ bits] = torch.arange(20)
        for key, value in dict(
            strings=strings,
            nums=path.occ,
            tags=tags,
            anchor=path.u,
            phonon=path.f,
            envelope=path.envelope,
            shapes=shapes,
            inverse=path.ph,
            reversal=path.rev,
            coeffs=path.parity,
            radix=(int(path.occ.max()) + 1) ** torch.arange(5, -1, -1),
            bits=bits,
            index=index,
            csf=path.Z,
        ).items():
            self.register_buffer(key, torch.as_tensor(value).clone())
        a, b = strings.unbind(1)
        init = torch.stack([self.initial["bond"](a, b, t.expand_as(a)) for t in tags])
        scale = init.norm(dim=1)
        if scale.min() < 1e-10:
            raise ArithmeticError("singular initial bond amplitude")
        self.register_buffer("scale", scale)

    def active(self):
        return [x for x in self.live.parameters() if x.requires_grad]

    def parameters_flat(self):
        return torch.cat([x.detach().flatten() for x in self.active()])

    @torch.no_grad()
    def install(self, p):
        params = self.active()
        for x, y in zip(params, p.split([u.numel() for u in params]), strict=True):
            x.copy_(y.view_as(x))

    def forward(self, sites):
        """Interleaved physical amplitude. Solver coordinates use alpha-then-beta."""
        if sites.dtype != torch.long or sites.ndim != 2 or sites.shape[1] != 12:
            raise ValueError("expected int64 [batch,12]")
        x, n = sites.split(6, dim=1)
        if ((x < 0) | (x > 3) | (n < 0) | (n > self.nums.max())).any():
            raise ValueError("local occupation outside the physical basis")
        a, b = x & 1, x >> 1
        if ((a.sum(1) != 3) | (b.sum(1) != 3)).any():
            raise ValueError("expected three electrons of each spin")
        i = 20 * self.index[(a * self.bits).sum(-1)] + self.index[(b * self.bits).sum(-1)]
        j = (n * self.radix).sum(-1)
        phase = 1 - 2 * (((b.cumsum(1) - b) * a).sum(1) % 2)
        return phase * self.values(i, j)

    def bond(self, jac):
        a, b = self.strings.unbind(1)
        size = len(self.tags)
        args = (a.repeat(size, 1), b.repeat(size, 1), self.tags.repeat_interleave(400, dim=0))
        y = self.live["bond"](*args) - self.initial["bond"](*args)
        value = y.view(size, 400).T / self.scale
        if not jac:
            return value, None, None
        j = derivatives(self.live["bond"], args).view(size, 400, -1) / self.scale[:, None, None]
        # The exact row space of the derivative lives in spin/charge-adapted
        # electronic coordinates. A QR changes parameter coordinates only.
        reduced = self.csf.T @ j
        basis = torch.linalg.qr(reduced.flatten(0, 1).T, mode="reduced").Q
        return value, (j @ basis).transpose(0, 1), basis

    def scalar(self, jac):
        n = encode(self.nums)
        y = self.live["scalar"](n) - self.initial["scalar"](n)
        return y.flatten(), derivatives(self.live["scalar"], (n,)) if jac else None

    def direct(self, i, j, jac):
        ii = torch.cat((i, self.inverse[i], self.reversal[i], self.inverse[self.reversal[i]]))
        n = self.nums[j]
        nn4 = torch.cat((n, n, n.flip(1), n.flip(1)))
        args = (*self.strings[ii].unbind(1), nn4)
        phase = self.coeffs[j]

        def project(z):
            v, c, r, rc = z.chunk(4)
            p = phase if z.ndim == 1 else phase[:, None]
            return (v + self.sign * c + p * (self.sign * r + rc)) * 0.25

        z = self.live["direct"](*args) - self.initial["direct"](*args)
        return project(z), project(derivatives(self.live["direct"], args)) if jac else None

    def values(self, i, j):
        g = self.bond(False)[0]
        s = self.scalar(False)[0]
        x = self.combine(i, j, g, s)
        assert isinstance(x, torch.Tensor)
        if self.variant != "bond_scalar":
            x = x + self.envelope[j] * self.direct(i, j, False)[0]
        return self.anchor[i] * self.phonon[j] + x

    def combine(self, i, j, g, s):
        """P maps a bond into its reflected partner. Pure scalar has even parity."""
        gi = g + self.sign * g[self.inverse]
        reflected = gi[self.reversal]
        partner = reflected.flip(1) if self.reflected is None else reflected[:, self.reflected]
        gs = (gi + self.sign * partner) * 0.25
        r = (self.nums[j].flip(1) * self.radix).sum(-1)
        w = self.anchor[i] * self.envelope[j]
        if s.ndim == 1:
            return (self.shapes[j] * gs[i]).sum(1) + 0.5 * w * (s[j] + self.coeffs[j] * s[r])
        if self.reflected is not None:
            bond = torch.bmm(self.shapes[j, None, :], gs[i]).squeeze(1)
        else:
            bond = (self.shapes[j, :, None] * gs[i]).sum(1)
        return bond, 0.5 * w[:, None] * (s[j] + self.coeffs[j, None] * s[r])

    @torch.no_grad()
    def evaluate(self, ids, jac=False, chunk=4096):
        """Fresh call-local features only. No stored joint table or stale parameter key."""
        ij = torch.as_tensor(ids, device=self.anchor.device)
        g, dg, lift = self.bond(jac)
        s, ds = self.scalar(jac)
        result = self.anchor.new_empty(len(ids))
        design = None
        nb = 0
        nd = sum(p.numel() for p in self.live["direct"].parameters() if p.requires_grad)
        if jac:
            assert dg is not None and ds is not None
            nb = dg.size(-1)
            design = self.anchor.new_empty((len(ids), nb + nd + ds.size(1)))
        for offset in range(0, len(ids), chunk):
            part = slice(offset, offset + chunk)
            i, j = ij[part] // len(s), ij[part] % len(s)
            delta = self.combine(i, j, g, s)
            assert isinstance(delta, torch.Tensor)
            value = self.anchor[i] * self.phonon[j] + delta
            if design is not None:
                bg, bs = self.combine(i, j, dg, ds)
                design[part, :nb] = bg
                design[part, nb + nd :] = bs
            if nd:
                direct, gradients = self.direct(i, j, jac)
                value.addcmul_(direct, self.envelope[j])
                if design is not None:
                    assert gradients is not None
                    design[part, nb : nb + nd] = gradients * self.envelope[j, None]
            result[part] = value
        return result, design, lift


class Legacy:
    """Original 53 coordinates, including the explicit uncoupled response. Exact only."""

    def __init__(self, path, seed, device):
        from ..ipi_phase4.orbitals import Conditioned

        self.net = Conditioned(path.sector, "joint", seed, path.k, device)
        self.p = self.net.p
        self.n = path.n
        self.z = torch.as_tensor(path.Z, device=device)
        if len(self.p) != 53:
            raise ValueError("expected joint53")

    def install(self, p):
        self.p = p

    def parameters_flat(self):
        return self.p.clone()

    def state_dict(self):
        return {name: x for name, x in vars(self.net).items() if isinstance(x, torch.Tensor)}

    def evaluate(self, ids, jac=False):
        x, j = self.net.state(self.p, jac)

        def expand(t):
            return (self.z @ t.reshape(self.z.size(1), -1)).view(400 * self.n, -1)[ids]

        return expand(x)[:, 0], expand(j) if jac else None, None
