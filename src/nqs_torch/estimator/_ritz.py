"""Balanced Hermitian pencils and principal angles in a physical inner product."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import torch


@dataclass(frozen=True)
class GeneralizedRitzResult:
    """Generalized Ritz result with the supplied Gram spectrum and equilibrated rank."""

    energies: torch.Tensor
    eigenvectors: torch.Tensor
    gram_eigenvalues: torch.Tensor
    effective_rank: int
    rank_deficient: bool
    orthonormality_error: float
    anti_hermitian_S_norm: float
    anti_hermitian_H_norm: float
    min_gram_eigenvalue: float
    nes_direct_eigenvalues: torch.Tensor | None = None


def _gram_column_norms(overlap: torch.Tensor) -> torch.Tensor:
    diagonal = overlap.diagonal(dim1=-2, dim2=-1).real
    return diagonal.abs().sqrt().masked_fill(diagonal == 0, 1.0)


def _divide_ritz_coordinates(matrix: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    if matrix.is_complex():
        return torch.view_as_complex(torch.view_as_real(matrix.resolve_conj()) / scale[..., None])
    return matrix / scale


def _equilibrate_ritz(matrix: torch.Tensor, norms: torch.Tensor) -> torch.Tensor:
    rows, columns = norms.unsqueeze(-1), norms.unsqueeze(-2)
    products = rows * columns
    subnormal = products < torch.finfo(norms.dtype).tiny
    # Both norms are below one for subnormal products, so divide by them separately.
    first = torch.where(subnormal, rows, 1.0)
    last = torch.where(subnormal, columns, products)
    return _divide_ritz_coordinates(_divide_ritz_coordinates(matrix, first), last)


def _hermitian_part(matrix: torch.Tensor) -> torch.Tensor:
    summed = matrix + matrix.mH
    return torch.where(summed.isfinite(), 0.5 * summed, 0.5 * matrix + 0.5 * matrix.mH)


def _scaled_frobenius(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    components = torch.view_as_real(matrix.resolve_conj()) if matrix.is_complex() else matrix
    peak = components.abs().amax()
    scale = peak.masked_fill(peak == 0, 1.0)
    return scale, torch.linalg.vector_norm(_divide_ritz_coordinates(matrix, scale))


def _antihermitian_norm(matrix: torch.Tensor, tolerance: float | None, name: str) -> float:
    difference = matrix - matrix.mH
    finite_difference = difference.isfinite().all()
    skew = torch.where(finite_difference, difference, 0.5 * matrix - 0.5 * matrix.mH)
    scale, defect = _scaled_frobenius(skew)
    defect = defect * torch.where(finite_difference, 0.5, 1.0)
    norm = float(defect * scale)
    if tolerance is None:
        return norm
    if tolerance == 0:
        exceeds = not torch.equal(matrix, matrix.mH)
    else:
        matrix_scale, matrix_norm = _scaled_frobenius(matrix)
        common = torch.maximum(scale, matrix_scale)
        limit = torch.maximum(
            common.new_tensor(tolerance) / common,
            tolerance * (matrix_norm * (matrix_scale / common)),
        )
        exceeds = bool(defect * (scale / common) > limit)
    if exceeds:
        raise ValueError(f"{name} matrix anti-Hermitian component {norm:.3e} exceeds tolerance")
    return norm


def solve_generalized_ritz(
    overlap: torch.Tensor,
    hamiltonian: torch.Tensor,
    *,
    rank_tol: float = 1e-10,
    require_full_rank: bool = False,
    hermitian_tol: float | None = None,
    compute_nes_direct: bool = True,
) -> GeneralizedRitzResult:
    """Solve H C = S C diag(E) with rank tested in unit-norm column coordinates.

    The eigenvectors are returned in the supplied coordinates, as are the Gram
    spectrum and anti-Hermitian norms. The complex spectrum of ``S^{-1} H`` is
    retained separately as ``nes_direct_eigenvalues`` when available.
    """
    if rank_tol < 0 or not isfinite(rank_tol):
        raise ValueError("rank_tol must be finite and nonnegative")
    if hermitian_tol is not None and (hermitian_tol < 0 or not isfinite(hermitian_tol)):
        raise ValueError("hermitian_tol must be finite and nonnegative")
    if (
        overlap.ndim != 2
        or not overlap.shape[0]
        or overlap.shape[0] != overlap.shape[1]
        or overlap.shape != hamiltonian.shape
    ):
        raise ValueError("overlap and hamiltonian must be matching square [K, K] matrices")
    k = overlap.shape[0]
    dtype = (
        torch.complex128 if (overlap.is_complex() or hamiltonian.is_complex()) else torch.float64
    )
    S_raw = overlap.detach().to(dtype)
    H_raw = hamiltonian.detach().to(dtype)

    if not torch.isfinite(S_raw).all() or not torch.isfinite(H_raw).all():
        raise ValueError("overlap and hamiltonian matrices must be finite")

    ah_s = _antihermitian_norm(S_raw, hermitian_tol, "overlap")
    ah_h = _antihermitian_norm(H_raw, hermitian_tol, "Hamiltonian")

    norms = _gram_column_norms(S_raw)
    S_balanced = _equilibrate_ritz(S_raw, norms)
    H_balanced = _equilibrate_ritz(H_raw, norms)
    if not torch.isfinite(S_balanced).all() or not torch.isfinite(H_balanced).all():
        raise ValueError("overlap and Hamiltonian must remain finite after column equilibration")
    S_herm = _hermitian_part(S_balanced)
    H_herm = _hermitian_part(H_balanced)

    gram_eigs, U = torch.linalg.eigh(S_herm)
    min_eig = float(gram_eigs[0].item())
    max_eig = float(gram_eigs[-1].item())
    if max_eig <= 0.0:
        raise ValueError(f"overlap Gram matrix has nonpositive spectrum (max eig = {max_eig:.3e})")
    if min_eig < -max(1e-8, rank_tol) * max_eig:
        raise ValueError(
            f"overlap Gram matrix has significant negative eigenvalue {min_eig:.3e} "
            f"(max eig = {max_eig:.3e}); check sampling weights or Hermiticity"
        )

    keep = gram_eigs > rank_tol * max_eig
    eff_rank = int(keep.sum().item())
    rank_deficient = eff_rank < k
    if require_full_rank and rank_deficient:
        raise ValueError(
            f"subspace Gram matrix is rank-deficient: effective rank {eff_rank} < K={k} "
            f"(eigenvalues={gram_eigs.tolist()})"
        )
    if eff_rank == 0:
        raise ValueError("subspace Gram matrix has zero effective rank")

    U_keep = U[:, keep]
    s_keep = gram_eigs[keep]
    W = U_keep * s_keep.rsqrt()[None, :]
    H_white = W.mH @ H_herm @ W
    H_white = _hermitian_part(H_white)
    energies, V = torch.linalg.eigh(H_white)
    balanced_vectors = W @ V

    ident = torch.eye(eff_rank, dtype=dtype, device=balanced_vectors.device)
    ortho_err = float(
        torch.linalg.norm(balanced_vectors.mH @ S_herm @ balanced_vectors - ident).item()
    )

    nes_direct = None
    if compute_nes_direct and not rank_deficient:
        try:
            nes_mat = torch.linalg.solve(S_balanced, H_balanced)
            nes_direct = torch.linalg.eigvals(nes_mat)
            nes_direct = nes_direct[nes_direct.real.argsort(stable=True)]
        except RuntimeError:
            nes_direct = None

    supplied_gram_eigs = torch.linalg.eigvalsh(_hermitian_part(S_raw))
    return GeneralizedRitzResult(
        energies=energies.to(torch.float64),
        eigenvectors=_divide_ritz_coordinates(balanced_vectors, norms[:, None]),
        gram_eigenvalues=supplied_gram_eigs,
        effective_rank=eff_rank,
        rank_deficient=rank_deficient,
        orthonormality_error=ortho_err,
        anti_hermitian_S_norm=ah_s,
        anti_hermitian_H_norm=ah_h,
        min_gram_eigenvalue=float(supplied_gram_eigs[0].item()),
        nes_direct_eigenvalues=nes_direct,
    )


def subspace_principal_angles(U: torch.Tensor, V: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Compute principal angles (radians) and projector distance ||P_U - P_V||_F between subspaces.

    Inputs ``U`` [D, m] and ``V`` [D, n] need not be orthonormal. The smaller
    numerical rank determines the number of angles. Each unmatched dimension
    contributes one to the squared distance, even for nested spans.
    """
    if U.ndim != 2 or V.ndim != 2 or U.shape[0] != V.shape[0]:
        raise ValueError("subspaces must be matrices with the same number of rows")
    dtype = torch.complex128 if (U.is_complex() or V.is_complex()) else torch.float64

    def basis(x: torch.Tensor) -> torch.Tensor:
        x = x.to(dtype)
        if not x.numel():
            return x[:, :0]
        # A column's arbitrary wavefunction normalization must not decide its rank.
        peak = x.abs().amax(dim=0)
        q, r = torch.linalg.qr(x / torch.where(peak > 0, peak, 1.0), mode="reduced")
        # QR alone fills missing dimensions with arbitrary orthogonal vectors.
        left, sigma, _ = torch.linalg.svd(r, full_matrices=False)
        tol = max(x.shape) * torch.finfo(sigma.dtype).eps * sigma[0]
        rank = int((sigma > tol).sum())
        return q if rank == q.shape[1] else q @ left[:, :rank]

    qu, qv = basis(U), basis(V)
    svals = torch.linalg.svdvals(qu.mH @ qv).clamp(0.0, 1.0)
    angles = torch.acos(svals)
    unmatched = abs(qu.shape[1] - qv.shape[1])
    proj_dist = float((unmatched + 2.0 * (1.0 - svals.square()).sum()).sqrt())
    return angles, proj_dist
