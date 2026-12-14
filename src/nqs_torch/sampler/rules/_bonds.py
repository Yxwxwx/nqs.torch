"""Spin-conserving hops on a fixed undirected graph."""

import torch

from nqs_torch._dispatch import use_triton_metropolis


def _active(x, edges, bits):
    src, dst = edges.unbind(1)
    changed = x[:, src] ^ x[:, dst]
    if bits == 1:
        return changed
    return torch.cat((changed & 1, changed >> 1), 1)


def _hop(x, edges, bits, u):
    # Rank zero is a self loop even on bipartite graphs with flat weights.
    active = _active(x, edges, bits)
    ranks = active.cumsum(1)
    size = ranks[:, -1] + 1
    rank = (u * size).long()
    choice = (ranks < rank[:, None]).sum(1)
    pair = edges[choice % len(edges)]
    flip = (rank > 0).long() << (choice // len(edges))
    y = x.scatter(1, pair, x.gather(1, pair) ^ flip[:, None])
    reverse = 1 + _active(y, edges, bits).sum(1)
    return y, (size.double() / reverse).log()


def active_hop(x, edges, bits, generator):
    u = torch.rand(len(x), device=x.device, dtype=torch.float64, generator=generator)
    if len(x) and len(edges) * bits <= 1024 and use_triton_metropolis(x):
        from nqs_torch._kernels.triton.sampler.hop import hop

        return hop(x, edges, bits, u)
    # Bound the temporary chain-by-edge tensors for large sparse lattices.
    chunk = max(1, (1 << 20) // (len(edges) * bits))
    if len(x) <= chunk:
        return _hop(x, edges, bits, u)
    parts = [_hop(a, edges, bits, b) for a, b in zip(x.split(chunk), u.split(chunk), strict=True)]
    y, correction = zip(*parts, strict=True)
    return torch.cat(y), torch.cat(correction)
