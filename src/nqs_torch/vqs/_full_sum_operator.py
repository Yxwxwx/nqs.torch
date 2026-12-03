"""Bounded, contiguous CSR rows for repeated exact expectations."""

import torch

from nqs_torch._dispatch import use_device_assembly
from nqs_torch.exact._operator import (
    _assemble_csr,
    _assemble_device_csr,
    _bytes_per_row,
    _csr_budget,
    _device_csr_mm,
)


def build_csr(H, start, count, device, budget, chunk):
    """Assemble only the local bra interval and return its persistent storage size."""
    upper = _csr_budget(H, count)
    reserved = upper if device.type == "cpu" else 2 * upper
    per_row = _bytes_per_row(H)
    chunk = min(chunk, 128, (budget - reserved) // per_row)
    if not count or chunk < 1:
        return None, 0
    if use_device_assembly(device):
        return _assemble_device_csr(H, chunk, start, start + count, device, "auto"), upper
    spare = budget - reserved - chunk * per_row
    matrix = _assemble_csr(H, chunk, start, start + count, spare)
    owned = matrix.indptr.nbytes + matrix.indices.nbytes + matrix.data.nbytes
    if device.type == "cpu":
        return matrix, owned
    return (
        torch.sparse_csr_tensor(
            torch.from_numpy(matrix.indptr).to(device),
            torch.from_numpy(matrix.indices).to(device),
            torch.from_numpy(matrix.data).to(device),
            size=matrix.shape,
            device=device,
            check_invariants=False,
        ),
        owned,
    )


def apply_csr(matrix, amplitude):
    """Apply local CSR rows to a replicated ket, preserving real/imaginary parts."""
    amplitude = amplitude.resolve_conj()
    if not isinstance(matrix, torch.Tensor):
        return torch.from_numpy(matrix @ amplitude.contiguous().numpy())
    if amplitude.is_complex() and not matrix.is_complex():
        parts = _device_csr_mm(matrix, torch.view_as_real(amplitude), tune=True)
        return torch.view_as_complex(parts.contiguous())
    return _device_csr_mm(matrix, amplitude.to(matrix.dtype)[:, None], tune=True)[:, 0]
