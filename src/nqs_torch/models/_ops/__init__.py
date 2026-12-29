"""Shared tensor algorithms for wavefunction models."""

from typing import TypedDict

import torch


class _Factory(TypedDict):
    device: str | torch.device | None
    dtype: torch.dtype
