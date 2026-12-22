"""Selected spin-free double replacements for a half-filled open sine chain."""

import math

import torch


def _select(probe, budget):
    """Screen in the free frame, before any pilot or holdout draws.

    For a pair (ia,jb) score the direct and exchanged spin contractions
    together. CoulombResponse already holds J divided by twice the sum of
    the two orbital gaps. The exchange denominator is the same. The
    spin-summed squared weight is proportional to J² + K² - JK.
    Keep one representative per charge orbit. Only even relative inversion
    contributes to the vacuum correction. No row-dependent pair table.
    """
    m = len(probe.orbitals) // 2
    size = m * m
    idx = torch.arange(size)
    partner = idx.view(m, m).flip((0, 1)).T.flatten()
    parity = (idx // m + idx % m) % 2
    # Rank once on the host. Work in strips so the candidate list is bounded.
    table = probe.direct.detach().cpu()
    flat = (idx // m) * (2 * m) + m + idx % m
    keys = idx[:0]
    scores = table.new_empty(0)
    for left in idx.split(8):
        a = left[:, None]
        b = idx[None, :]
        u, v = partner[a], partner[b]
        mask = (a <= b) & (parity[a] == parity[b])
        mask &= a * size + b <= torch.minimum(u, v) * size + torch.maximum(u, v)
        i, j = torch.where(mask)
        i = left[i]
        direct = table[flat[i], flat[j]]
        exchange = table[flat[i] - i % m + j % m, flat[j] - j % m + i % m]
        score = direct.square() + exchange.square() - direct * exchange
        keys = torch.cat((keys, i * size + j))
        scores = torch.cat((scores, score))
        order = torch.argsort(scores, descending=True, stable=True)[:budget]
        scores, keys = scores[order], keys[order]
    return keys // size, keys % size, partner


class SelectedPairs:
    """Evaluate charge-even spin-singlet pair amplitudes, including optical nodes."""

    def __init__(self, probe, budget):
        if budget < 1:
            raise ValueError("positive pair budget required")
        self.probe = probe
        n = len(probe.orbitals)
        m = n // 2
        i, j, partner = _select(probe, budget)
        a, b = torch.cat((i, partner[i])), torch.cat((j, partner[j]))
        c, e = a - a % m + b % m, b - b % m + a % m
        self.indices = torch.stack((a, b, c, e)).to(probe.orbitals.device)
        self.sign = probe.orbitals.new_ones(len(i))

    def __call__(self, d):
        probe = self.probe
        frame = probe.frame
        u = probe.orbitals
        m = len(u) // 2
        z = d.reshape(len(d), 2, len(u)).double()
        p = frame.sine + z @ frame.pairs
        amp = (0.5 * (z * (frame.sine + p)).sum((1, 2)) + frame.log_scale).exp()
        dc = z.cumsum(-1)
        sign = 1 - 2 * ((dc.unsqueeze(2) - dc.unsqueeze(3)) % 2)
        sign *= torch.where(frame.cos[:, None] < frame.cos[None, :], -1.0, 1.0)
        ratios = (p.unsqueeze(2) - p.unsqueeze(3) - frame.pairs).exp()
        trans = torch.where(
            z.unsqueeze(3).bool() & ~z.unsqueeze(2).bool(), sign * ratios, 0.0
        ) + torch.diag_embed(z)
        k = u[:, :m].T @ trans.mT @ u[:, m:]
        a, b, c, e = self.indices.unbind()

        def wick(x, y):
            left, right = x.flatten(2), y.flatten(2)
            direct = left.sum(1).index_select(1, a) * right.sum(1).index_select(1, b)
            exchange = left.index_select(2, c) * right.index_select(2, e)
            return direct - exchange.sum(1)

        pair = wick(k, k)
        if probe.optical:
            # Differentiate the closed-shell pair amplitude before projection.
            dk = -k[..., :, :1] * k[..., -1:, :]
            pair = pair * k[:, :, -1, 0].sum(1, keepdim=True) + wick(dk, k) + wick(k, dk)
            amp = amp / math.sqrt(2.0)
        first, second = pair.chunk(2, dim=1)
        return amp[:, None] * (first + second)
