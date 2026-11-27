"""Optional exact hash deduplication for NVIDIA packed occupations."""

import torch


def try_unique_codes(codes):
    """Use the registered hash operator within its bounded workspace."""
    if 1024 <= codes.numel() <= 1 << 18:
        op = getattr(torch.ops.nqs_torch_simt, "packed_unique", None)
        if op is not None:
            return op(codes)
    return None


def try_unique_states(centers, neighbors, sites, bits):
    """Use the registered hash-and-decode operator within its workspace."""
    # Bound the decoded buffer before reading the number of unique words.
    if 1024 <= centers.numel() + neighbors.numel() <= 1 << 16:
        op = getattr(torch.ops.nqs_torch_simt, "packed_states", None)
        if op is not None:
            return op(centers, neighbors, sites, bits)
    return None
