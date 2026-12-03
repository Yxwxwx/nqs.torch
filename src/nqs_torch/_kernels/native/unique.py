"""Optional exact hash deduplication for single-word packed occupations."""

import torch


def _ops(device):
    return torch.ops.nqs_torch_musa if device.type == "musa" else torch.ops.nqs_torch_simt


def try_unique_codes(codes):
    """Use the registered hash operator within its bounded workspace."""
    if 1024 <= codes.numel() <= 1 << 18:
        op = getattr(_ops(codes.device), "packed_unique", None)
        if op is not None:
            return op(codes)
    return None


def try_unique_states(centers, neighbors, sites, bits):
    """Use the registered hash-and-decode operator within its workspace."""
    # Bound the decoded buffer before reading the number of unique words.
    if centers.ndim == 1 and 1024 <= centers.numel() + neighbors.numel() <= 1 << 16:
        op = getattr(_ops(centers.device), "packed_states", None)
        if op is not None:
            return op(centers, neighbors, sites, bits)
    return None
