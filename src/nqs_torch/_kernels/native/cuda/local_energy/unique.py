"""Optional exact hash deduplication for NVIDIA packed occupations."""

from nqs_torch._dispatch import use_native_unique
from nqs_torch._native import native_operator


def try_unique_codes(codes):
    """Use the registered hash operator within its bounded workspace."""
    if 1024 <= codes.numel() <= 1 << 18 and use_native_unique(codes.device):
        op = native_operator(codes.device, "packed_unique")
        if op is not None:
            return op(codes)
    return None


def try_unique_states(centers, neighbors, sites, bits):
    """Use the registered hash-and-decode operator within its workspace."""
    # Bound the decoded buffer before reading the number of unique words.
    if 1024 <= centers.numel() + neighbors.numel() <= 1 << 16 and use_native_unique(centers.device):
        op = native_operator(centers.device, "packed_states")
        if op is not None:
            return op(centers, neighbors, sites, bits)
    return None
