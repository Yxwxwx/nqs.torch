"""Leverage-score integration of physical rows drawn in Born tuples."""

import torch

from nqs_torch._precision.failure import NumericalValueError, before_collective
from nqs_torch._wavefunction import scale_amplitude


@torch.no_grad()
def marginal_rows(phi, action, scales, offsets, weights, parallel):
    """Return scaled physical rows and their frozen log scales.

    For S = F* F the inclusion probability of x in a volume sample is
    F[x] S^-1 F[x]*. Estimate S up to a common factor by Tyler iteration.
    The sample contains K rows per tuple, so each row inherits its tuple
    weight. Row-normalization cancels in both sides of the moment equation.
    """
    k = phi.shape[-1]

    def normalize():
        # Only a common row gauge and global column gauges cancel. Undo
        # tuple-dependent column gauges before estimating the marginal.
        shift = 0.0 if offsets is None else offsets[:, None, :]
        peak = (phi.abs().log() + shift).amax(-1, keepdim=True)
        if not peak.isfinite().all():
            raise NumericalValueError("zero or nonfinite Born marginal row")
        log_scale = scales - shift + peak
        f = scale_amplitude(phi, shift - peak)
        h = scale_amplitude(action, shift - peak)
        if not (
            f.isfinite().all()
            & h.isfinite().all()
            & torch.linalg.slogdet(f).logabsdet.isfinite().all()
        ):
            raise NumericalValueError("invalid positive-mass Born tuple or Hamiltonian action")
        return f.reshape(-1, k), h.reshape(-1, k), log_scale.reshape(-1, k)

    f, h, gauge = before_collective(normalize)
    mass = weights.repeat_interleave(k)
    gram = torch.eye(k, device=f.device, dtype=f.dtype)
    for i in range(256):
        inv = torch.linalg.inv_ex(gram).inverse

        def moment():
            leverage = ((f @ inv) * f.conj()).sum(-1).real
            weight = mass / leverage
            return weight, f.mH @ (weight[:, None] * f)

        weight, local = before_collective(moment)
        moment_matrix = parallel.sum_(local)
        updated = (moment_matrix + moment_matrix.mH) * (0.5 * k / moment_matrix.trace().real)
        if k == 1 or i % 8 == 7:
            error = float(((updated - gram) @ inv).norm())
            if error <= 1e-11:
                break
            if not error < float("inf"):
                raise NumericalValueError("singular marginal NES overlap")
        gram = updated
    else:
        raise NumericalValueError("marginal NES overlap did not converge")

    def scale():
        root = weight.sqrt()[:, None]
        if not (root.isfinite() & (root > 0)).all():
            raise NumericalValueError("invalid marginal NES integration weights")
        return f * root, h * root, gauge - root.log()

    return (*before_collective(scale), dict(marginal_iterations=i + 1, marginal_residual=error))
