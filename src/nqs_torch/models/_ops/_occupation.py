"""Encode local occupations without sector enumeration or host synchronization."""

import torch


def check_shape(x, sites):
    """Check the public configuration type and shape without reading device values."""
    if not isinstance(x, torch.Tensor) or x.dtype != torch.int64 or x.ndim != 2:
        raise ValueError("configurations must be an int64 tensor of shape [batch, sites]")
    if x.shape[1] != sites:
        raise ValueError(f"configurations must have {sites} sites")


def occupation_bits(x, bits):
    """SZ occupations are ordered as alpha then beta at each site; SGF is binary."""
    return x if bits == 1 else torch.stack((x & 1, x >> 1), dim=-1).flatten(1)


def visible_bits(space, encoding):
    """Return the number of binary features per site in the chosen encoding."""
    if encoding == "binary" and all(dim == 2 for dim in space.dims):
        return 1
    if encoding == "occupation" and all(
        len(site) == 4
        and site[0].types[:2] == ("U1Fermi", "U1")
        and tuple(q.values[:2] for q in site) == ((0, 0), (1, 1), (1, -1), (2, 0))
        for site in space.charges
    ):
        return 2
    raise ValueError("use encoding='binary' on binary sites or 'occupation' on canonical SZ sites")


def visible_features(x, sites, bits, dtype):
    check_shape(x, sites)
    return 2 * occupation_bits(x, bits).to(dtype) - 1


def occupied_rows(x, modes, bits, count):
    """Gather the lowest `count` occupied modes, in the ordered Fock basis."""
    check_shape(x, modes.numel() // bits)
    keys = torch.where(occupation_bits(x, bits) != 0, modes, modes.numel())
    return keys.topk(count, dim=-1, largest=False, sorted=True).values


def hole_phase(rows):
    """Phase of b†_{h1}...b†_{hn}|filled> in the original electron basis."""
    return 1 - 2 * (rows.sum(dim=-1) & 1)
