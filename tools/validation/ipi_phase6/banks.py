"""Development dictionaries. Only oscillator-sized eigensystems enter initialization."""

from math import sqrt

import torch
from torch import nn

from nqs_torch.models._vibronic_response import oscillator_responses
from nqs_torch.models.vibronic import (
    Features,
    Identity,
    Phonons,
    ProductVibronicNQS,
    low_products,
    orbital_frame,
    peierls_state,
    singlet_amplitude,
)
from nqs_torch.sampler.vibronic import DeterminantGuide, ProductGuide


class ChargeFeatures(nn.Module):
    frame: torch.Tensor

    def __init__(self, frame, optical, m, gen):
        super().__init__()
        self.register_buffer("frame", frame)
        self.optical = optical
        self.features = Features(len(frame), m, gen)

    def forward(self, d):
        n = len(self.frame)
        a = singlet_amplitude(d, self.frame, self.optical)
        q = (d[:, :n] + d[:, n:] - 1).double()
        h = 0.5 * (self.features(q).square() + self.features(q.flip(1)).square())
        metrics = torch.stack(
            [(q * q.roll(k, 1)).sum(1) / sqrt(n) for k in range(min(n // 2, h.shape[1]))], 1
        )
        f = torch.cat((metrics, 1 + h[:, metrics.shape[1] :]), 1)
        return torch.cat((a[:, None], a[:, None] * f), 1), h


def _phonon_products(chain, target, m):
    n = chain.n
    eye = torch.eye(chain.levels, dtype=torch.float64, device=chain.omega.device)
    anchor = eye[0].expand(n, -1).clone()
    if target == "opt1":
        anchor[0] = eye[1]
        anchor *= 2 ** (0.5 / n)
    factors = [anchor]
    for j in range(m):
        p = anchor.clone()
        k = j - n // 2
        if k >= 0:
            # Alternating collective displacements and two-site phonon responses.
            if k % 2:
                i = (k // 2) % (n - 1)
                p[i : i + 2] = eye[1]
            else:
                disp = (1 - 2 * (torch.arange(n, device=p.device) % 2)).double()
                p[:, 1] += 0.05 * (1 + k // 2) * disp
                p /= p.norm(dim=1, keepdim=True)
        factors.append(p)
    return torch.stack(factors)


def _surface_products(op, target, m, *, response=False):
    h = op.local_matrices()
    e, u = torch.linalg.eigh(h)
    if op.total is not None:
        ranks = low_products(e, op.offset, op.parity, 64)
        roots = [x for _, x in ranks if x[0] % 2]
        label = roots[int(target)]
    elif target in ("gs", "16"):
        label = (0,) * op.modes
    else:
        label = (1, int(target == "nu6a_nu1"), int(target != "plus0")) + (0,) * (op.modes - 3)
    if response:
        return oscillator_responses(h, op.offset, op.parity, label, m + 1, total=op.total)
    device = e.device
    modes = torch.arange(op.modes, device=device)

    def product(x):
        side = 1 - sum(x[j] for j in flips) % 2
        return u[side, modes, :, torch.tensor(x, device=device)]

    flips = torch.where(op.parity)[0].tolist()
    source = product(label)
    factors = [source]
    side = 1 - sum(label[j] for j in flips) % 2
    energy = op.offset[side] + e[side, modes, list(label)].sum()
    gap = op.offset[1 - side] + e[1 - side, :, 0].sum() - energy
    times = [0.0, 0.75, 2.5, 6.0] if gap > 0 and op.total is None else [0.0]
    for time in times:
        w = u[1 - side]
        local = w.mT @ source.unsqueeze(2)
        decay = (-time * (e[1 - side] - e[1 - side, :, :1])).exp()
        z = (w @ (local * decay.unsqueeze(2))).squeeze(2)
        z = z / z.norm(dim=1, keepdim=True)
        for j in flips:
            for t in (label[j] - 1, label[j] + 1):
                if 0 <= t < op.levels:
                    col = z.clone()
                    col[j] = u[1 - side, j, :, t]
                    factors.append(col)
    for _, x in low_products(e, op.offset, op.parity, m + 3):
        if x != label:
            factors.append(product(x))
        if len(factors) > m:
            break
    return torch.stack(factors[: m + 1])


def prepare(op, target, m, seed, linear=False, *, response=False, conditioned=False):
    device = op.omega.device
    gen = torch.Generator(device=device).manual_seed(seed)
    chain = hasattr(op, "factor_actions")
    if conditioned and not (chain and response):
        raise ValueError("orbital response requires a chain response bank")
    if chain and response:
        model = peierls_state(
            op.n,
            op.levels,
            m,
            optical=target != "gs",
            excited_end=target == "opt1",
            device=device,
            linear=linear,
            seed=seed,
            phonon_to_hopping=op.omega / op.t if conditioned else None,
        )
        eguide = DeterminantGuide(orbital_frame(op.n, device=device), optical=target != "gs")
        factors: torch.Tensor = model.vibration.products
    else:
        if chain:
            frame = orbital_frame(op.n, device=device)
            left = ChargeFeatures(frame, target != "gs", m, gen)
            eguide = DeterminantGuide(frame, optical=target != "gs")
            factors = _phonon_products(op, target, m)
        else:
            left = Identity(m)
            eguide = None
            factors = _surface_products(op, target, m, response=response)
        bank = Phonons(factors, gen, chain)
        model = ProductVibronicNQS(
            left,
            bank,
            2 * op.n if chain else 0,
            m + 1,
            linear=linear,
            device=device,
            anchor_tangent=response,
        )
    tables = factors.square()
    if chain:
        tables = torch.cat((tables, tables.flip(1)))
    weights = tables.new_full((len(tables),), 0.45 / len(tables))
    weights[0] += 0.45
    tables = torch.cat((tables, torch.ones_like(tables[:1])))
    guide = ProductGuide(
        torch.cat((weights, weights.new_tensor([0.1]))), tables, total=getattr(op, "total", None)
    )
    return model, eguide, guide
