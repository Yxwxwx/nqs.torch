"""Encode local occupations without sector enumeration or host synchronization."""

from dataclasses import dataclass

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


@dataclass(frozen=True)
class SpatialOrder:
    """Group equal spatial occupations before splitting packed inference batches."""

    flip_parity: int | None

    def __call__(self, codes):
        # Alternating (alpha, beta) bits, with site zero in the low pair.
        width = 8 * codes.element_size()
        mask = ((1 << width) - 1) // 3
        inverse = phase = None
        if self.flip_parity is not None:
            alpha, beta = codes & mask, (codes >> 1) & mask
            partner = (alpha << 1) | beta
            # At M_s = 0 a pi rotation contributes (-1)^(N_beta + doubles + S).
            # The signed comparison only chooses which member represents a pair.
            parity = alpha & beta
            shift = width // 2
            while shift >= 2:
                parity = parity ^ (parity >> shift)
                shift //= 2
            negative = (partner < codes) & ((parity & 1) != self.flip_parity)
            phase = 1 - 2 * negative.to(torch.int8)
            codes, inverse = torch.unique(torch.minimum(codes, partner), return_inverse=True)

        # The sum fits in each two-bit field. Complementing all occupations
        # preserves the same groups in the hole representation.
        order = ((codes & mask) + ((codes >> 1) & mask)).argsort()
        restore = torch.empty_like(order)
        restore[order] = torch.arange(len(order), device=order.device)
        return codes[order], restore if inverse is None else restore[inverse], phase
