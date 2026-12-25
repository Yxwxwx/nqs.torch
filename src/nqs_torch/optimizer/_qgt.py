"""The weighted real-parameter quantum geometric tensor."""

from math import isfinite

import torch

from nqs_torch.distributed import SampleParallel

from .solver import SolveResult, positive_definite, relative_residual, spectral_solve


def diagonal_shift(value, *, allow_zero=False):
    if not isfinite(value) or (value < 0 if allow_zero else value <= 0):
        raise ValueError(
            "diag_shift must be finite and nonnegative"
            if allow_zero
            else "diag_shift must be finite and positive"
        )
    return float(value)


def relative_shift(coefficient, trace, count):
    """Use the global sample count before splitting complex rows."""
    if count <= 0:
        raise ValueError("relative damping requires a nonempty global sample")
    scale = max(float(trace) / count, torch.finfo(torch.float64).tiny)
    return diagonal_shift(diagonal_shift(coefficient) * scale)


def operator_shift(coefficient, matvec, size, count, device):
    """Trace a matrix-free metric one column at a time without retaining its columns."""
    unit = torch.zeros(size, dtype=torch.float64, device=device)
    trace = unit.new_zeros(())
    for i in range(size):
        unit[i] = 1
        trace.add_(matvec(unit)[i])
        unit[i] = 0
    return relative_shift(coefficient, trace, count)


def diagonal_scale(value):
    if not isfinite(value) or value < 0:
        raise ValueError("diag_scale must be finite and nonnegative")
    return float(value)


class QGT:
    """Factored QGT from local log derivatives [B,P] and globally normalized weights."""

    def __init__(self, jacobian, weights, *, parallel=SampleParallel()):
        if (
            jacobian.ndim != 2
            or weights.shape != (len(jacobian),)
            or weights.dtype != torch.float64
            or weights.device != jacobian.device
        ):
            raise ValueError("QGT expects [B,P] derivatives and FP64 weights [B] on one device")
        if jacobian.dtype not in (torch.float64, torch.complex128):
            raise ValueError("QGT expects FP64 or complex128 log derivatives")
        self.parallel = parallel
        self.weights = weights
        self.n_parameters = jacobian.shape[1]
        mean = parallel.sum_((weights[:, None] * jacobian).sum(0))
        centered = (jacobian - mean) * weights.sqrt()[:, None]
        if centered.is_complex():
            self.design = torch.cat((centered.real, centered.imag))
            self.complex = True
        else:
            self.design = centered
            self.complex = False

    @classmethod
    def from_design(cls, design, *, parallel=SampleParallel(), complex_rows=True):
        """Wrap an already-centered realified design matrix [R, P] for shared dual/dense solves."""
        if design.ndim != 2 or design.dtype != torch.float64:
            raise ValueError("QGT.from_design expects a 2D FP64 realified design matrix [R, P]")
        obj = cls.__new__(cls)
        obj.parallel = parallel
        obj.weights = None
        obj.n_parameters = design.shape[1]
        obj.design = design
        obj.complex = bool(complex_rows)
        return obj

    def relative_shift(self, coefficient, local_samples=None):
        if local_samples is None:
            local_samples = len(self.design) // (2 if self.complex else 1)
        trace = torch.linalg.vector_norm(self.design).square()
        total, count = self.parallel.sum_(
            torch.stack((trace, trace.new_tensor(local_samples)))
        ).tolist()
        return relative_shift(coefficient, total, count)

    def diagonal(self):
        """Return the global diagonal diag(G) without materializing P-by-P."""
        return self.parallel.sum_(self.design.square().sum(0))

    def regularization_diagonal(self, *, diag_shift=0.0, diag_scale=0.0, diag_regularization=None):
        """Build the real diagonal regularization vector r = λ + ρ diag(G) + r_extra."""
        shift = diagonal_shift(diag_shift, allow_zero=True)
        scale = diagonal_scale(diag_scale)
        reg = torch.full(
            (self.n_parameters,), shift, dtype=self.design.dtype, device=self.design.device
        )
        if scale > 0.0:
            reg.add_(self.diagonal(), alpha=scale)
        if diag_regularization is not None:
            extra = torch.as_tensor(
                diag_regularization, dtype=self.design.dtype, device=self.design.device
            )
            if extra.shape != (self.n_parameters,):
                raise ValueError(
                    f"diag_regularization must have shape ({self.n_parameters},), got {tuple(extra.shape)}"
                )
            if not torch.isfinite(extra).all() or (extra < 0).any():
                raise ValueError("diag_regularization must be finite and nonnegative")
            reg.add_(extra)
        return reg

    def matvec(self, vector, *, diag_shift=0.0, diag_scale=0.0, diag_regularization=None):
        """Apply the global real covariance matrix and optional diagonal regularization."""
        X = self.design
        result = self.parallel.sum_(X.T @ (X @ vector))
        if diag_scale == 0.0 and diag_regularization is None:
            return result + diagonal_shift(diag_shift, allow_zero=True) * vector
        reg = self.regularization_diagonal(
            diag_shift=diag_shift, diag_scale=diag_scale, diag_regularization=diag_regularization
        )
        return result + reg * vector

    def dense(self, *, memory_budget_bytes=1 << 28):
        """Materialize the symmetric P-by-P matrix within the requested budget."""
        if self.n_parameters**2 * 8 > memory_budget_bytes:
            raise MemoryError("dense QGT exceeds the parameter-space memory budget")
        return self.parallel.sum_(self.design.T @ self.design)

    def solve(self, gradient, *, diag_shift=1e-3, memory_budget_bytes=1 << 28):
        """Solve (S + λ I)d = gradient with a checked Cholesky factorization."""
        return self._solve_regularized(gradient, diagonal_shift(diag_shift), memory_budget_bytes)

    def solve_rhs(
        self,
        rhs,
        *,
        diag_shift=1e-3,
        diag_scale=0.0,
        diag_regularization=None,
        memory_budget_bytes=1 << 28,
    ):
        """Solve (G + diag(r)) v = rhs with Cholesky, requiring strictly positive r."""
        reg = self.regularization_diagonal(
            diag_shift=diag_shift, diag_scale=diag_scale, diag_regularization=diag_regularization
        )
        if not bool((reg > 0).all()):
            raise ValueError(
                "Cholesky solve requires strictly positive diagonal regularization; "
                "use a rank-aware spectral solver for singular systems"
            )
        return self._solve_regularized(rhs, reg, memory_budget_bytes)

    def _solve_regularized(self, rhs, reg, memory_budget_bytes):
        if rhs.shape != (self.n_parameters,):
            raise ValueError("QGT expects a parameter-space RHS vector")
        matrix = self.dense(memory_budget_bytes=memory_budget_bytes // 3)
        matrix.diagonal().add_(reg)
        solution = positive_definite(matrix, rhs)
        return SolveResult(solution, relative_residual(matrix.mv, solution, rhs), 1)

    def solve_spectral(
        self,
        rhs,
        *,
        diag_shift=0.0,
        diag_scale=0.0,
        diag_regularization=None,
        hard_cutoff=0.0,
        smooth_cutoff=0.0,
        snr_filter=None,
        memory_budget_bytes=1 << 28,
        return_spectrum=False,
    ):
        """Solve (G + diag(r)) v = rhs using rank-aware symmetric eigendecomposition."""
        reg = self.regularization_diagonal(
            diag_shift=diag_shift, diag_scale=diag_scale, diag_regularization=diag_regularization
        )
        matrix = self.dense(memory_budget_bytes=memory_budget_bytes // 3)
        matrix.diagonal().add_(reg)
        return spectral_solve(
            matrix,
            rhs,
            hard_cutoff=hard_cutoff,
            smooth_cutoff=smooth_cutoff,
            snr_filter=snr_filter,
            return_spectrum=return_spectrum,
        )

    def realify_euclidean(self, residual):
        """Realify a target already in the Euclidean residual space (no extra sqrt(W))."""
        if self.complex:
            imaginary = residual.imag if residual.is_complex() else torch.zeros_like(residual)
            return torch.cat((residual.real, imaginary))
        return residual.real

    def realify(self, target):
        """Realify a complex or real sample target weighted by sqrt(W), with no factor of 2."""
        if self.weights is None:
            raise ValueError(
                "realify(sample_target) requires sample weights; use realify_euclidean"
            )
        residual = self.weights.sqrt() * target
        return self.realify_euclidean(residual)

    def rhs_euclidean(self, residual):
        """Return Xᵀ q for a target already in the Euclidean residual space."""
        epsilon = self.realify_euclidean(residual)
        return self.parallel.sum_(self.design.T @ epsilon)

    def rhs(self, target):
        """Return Re(Dᴴ W target) for a frozen sample target, with no factor of 2."""
        epsilon = self.realify(target)
        return self.parallel.sum_(self.design.T @ epsilon)

    def force(self, centered_energy):
        """Return the real parameter-space energy gradient for frozen local energies."""
        return self.rhs(2 * centered_energy)

    def _epsilon(self, centered_energy):
        return self.realify(2 * centered_energy)
