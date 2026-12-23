"""Replay an additive global and selected neural fit for a frozen-state audit."""

import torch

from .bath_residual import FrozenBath, _readout, _Selected


class JointBath(FrozenBath):
    """Rebuild both parts from the same nonlinear readout, including at nodes."""

    def __init__(self, op, cfg, record):
        super().__init__(op, cfg, record)
        if "joint" not in record:
            return
        patch = record["joint"]
        b = self.base
        n, k = len(b.protected), len(b.indices)
        a, frame = patch["global_column"], patch["coeff"]
        theta, profiles = patch["theta"], patch["profiles"]
        if (
            a.shape != (b.width,)
            or theta.shape != (1 + k,)
            or frame.shape != (n + k, 1 + k)
            or any(
                t.dtype != torch.double or not t.isfinite().all()
                for t in (a, frame, theta, profiles)
            )
            or a[0] != 0
            or frame[:, 0].any()
            or frame[:n].any()
        ):
            raise ValueError("invalid joint fit or duplicate anchor")
        # Initializing two smaller feature maps would draw different hidden
        # weights, even with the same seed. Split only after evaluating the net.
        axes = torch.nn.functional.pad(torch.eye(k + 1, dtype=theta.dtype), (1, 0))
        c = _readout(axes, theta, b.levels, patch["seed"])
        full = self.readouts[0] + c[:, :1] * a
        selected = c[:, 1:] @ frame[:, 1:].T
        if not (full.isfinite().all() and selected.isfinite().all()):
            raise ValueError("non-finite joint readout")
        rotation = b.frame.rotation
        upper = rotation.mT @ op.local_matrices()[1] @ rotation
        self.parts.append(_Selected(b, upper, patch["strings"], profiles))
        self.readouts[0] = full
        self.readouts.append(selected)
