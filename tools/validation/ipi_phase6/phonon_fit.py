"""Fit a candidate electronic response for the one-phonon sector.

A pilot proposes one direction. Its scale is fitted separately by the
signed physical equation. This module never selects a state or an energy.
"""

import torch


def charge_lags(d, orbitals):
    """Multiply orbital responses by reflection-even charge autocorrelations."""
    up, down = d.chunk(2, dim=1)
    z = (up + down - 1).to(orbitals.dtype)
    n = z.shape[1]
    lag = torch.nn.functional.pad(z, (0, n - 1)).unfold(1, n, 1)
    corr = (lag * z[:, None]).sum(2)
    scale = torch.arange(n, 0, -1, dtype=z.dtype, device=z.device).rsqrt()
    return (orbitals[:, :, None] * (corr * scale)[:, None]).flatten(1)


class PhononFit:
    """Stream real FP64 weighted rows, then reflect their sufficient statistics.

    For a column permutation P with signs relative to the electronic
    anchor, reflected features equal F P. The one-phonon residual transforms
    with the opposite sign and reversed sites. The global parity cancels.
    Each distinct oscillator shift needs one small Gram matrix. Neither
    memory nor the number of factorizations grows with the pilot size.
    """

    def __init__(self, permutation, signs, shifts):
        width = len(signs)
        ids = torch.arange(width, device=signs.device)
        if (
            permutation.shape != (width,)
            or permutation.dtype != torch.long
            or signs.shape != (width,)
            or not width
            or shifts.ndim != 1
            or not len(shifts)
            or signs.dtype != torch.double
            or shifts.dtype != torch.double
            or permutation.device != signs.device
            or shifts.device != signs.device
            or not torch.equal(permutation.sort().values, ids)
            or not torch.equal(permutation[permutation], ids)
            or not torch.equal(signs, signs[permutation])
            or not (signs.abs() == 1).all()
            or not torch.equal(shifts, shifts.flip(0))
            or not shifts.isfinite().all()
        ):
            raise ValueError("expected an involutive signed reflection and symmetric FP64 shifts")
        self.permutation, self.signs = permutation, signs
        self.sites = len(shifts)
        self.blocks = []
        for shift in shifts.unique():
            cols = (shifts == shift).nonzero().flatten()
            n = width + len(cols)
            self.blocks.append((shift, cols, signs.new_zeros((n, n))))

    @torch.no_grad()
    def add(self, features, images, residual):
        """Supply F, H_e F and (H-E)ψ, all including the same square-root weights."""
        if (
            features.shape != (len(features), len(self.signs))
            or images.shape != features.shape
            or residual.shape != (len(features), self.sites)
            or any(
                x.device != self.signs.device or x.dtype != torch.double
                for x in (features, images, residual)
            )
        ):
            raise ValueError("inconsistent real FP64 pilot blocks")
        for shift, cols, gram in self.blocks:
            tile = torch.cat((images + shift * features, -residual[:, cols]), 1)
            gram.addmm_(tile.T, tile)

    @torch.no_grad()
    def solve(self):
        """Return symmetry-projected coefficients, resolved ranks and pilot losses."""
        p, sign = self.permutation, self.signs
        width = len(p)
        beta = sign.new_zeros((width, self.sites))
        stats = []
        for shift, cols, gram in self.blocks:
            if not gram.isfinite().all():
                raise ArithmeticError("nonfinite response statistics")
            head = gram[:width, :width]
            lhs = head + head[p][:, p] * sign * sign[:, None]
            cross = gram[:width, width:]
            rhs = cross - sign[:, None] * cross[p].flip(1)
            total = 2 * gram[width:, width:].trace()
            scale = lhs.diagonal().clamp_min(0).sqrt()
            if total == 0 or scale.max() == 0:
                stats.append((float(shift), 0, 0.0 if total == 0 else 1.0))
                continue
            scale = scale.clamp_min(1.0e-8 * scale.max())
            lhs = lhs / scale[:, None] / scale
            eig, u = torch.linalg.eigh((lhs + lhs.T) * 0.5)
            keep = eig > 1.0e-10 * eig[-1]
            basis = u[:, keep]
            projection = basis.T @ (rhs / scale[:, None])
            c = (basis @ (projection / eig[keep, None])) / scale[:, None]
            beta[:, cols] = 0.5 * (c - sign[:, None] * c[p].flip(1))
            captured = (projection.square() / eig[keep, None]).sum()
            loss = (1 - captured / total).clamp_min(0).sqrt()
            stats.append((float(shift), int(keep.sum()), float(loss)))
        if not beta.isfinite().all():
            raise ArithmeticError("nonfinite one-phonon pilot coefficients")
        return beta, stats
