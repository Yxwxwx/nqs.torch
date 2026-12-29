#pragma once

#include <ATen/core/Tensor.h>
#include <c10/util/Exception.h>
#include <cstdint>
#include <tuple>

namespace nqs_torch {
inline int64_t matrix_order(const at::Tensor& matrix) {
    TORCH_CHECK(matrix.is_cuda() && (matrix.scalar_type() == at::kDouble ||
                                     matrix.scalar_type() == at::kComplexDouble),
                "batched factorization expects a supported CUDA float64 or complex128 tensor");
    TORCH_CHECK(!matrix.requires_grad() && !matrix.is_neg() && !matrix.is_conj(),
                "batched factorization requires materialized inference storage");
    TORCH_CHECK(matrix.dim() >= 2 && matrix.size(-1) == matrix.size(-2) &&
                    matrix.transpose(-2, -1).is_contiguous(),
                "batched factorization requires contiguous, column-major square matrices");
    return matrix.size(-1);
}

std::tuple<at::Tensor, at::Tensor> batched_lu_(at::Tensor matrix);
// Private pivoted factors for determinant inference; input storage is preserved.
std::tuple<at::Tensor, at::Tensor, at::Tensor> cublas_lu(const at::Tensor& matrix);
// Result [..., 2] holds the log magnitude and real sign or complex unit phase.
at::Tensor warp_slogdet(const at::Tensor& matrix);
at::Tensor panel_slogdet(const at::Tensor& matrix);
std::tuple<at::Tensor, at::Tensor> spin_slogdet(const at::Tensor& spatial, const at::Tensor& spins,
                                                const at::Tensor& factors);
// [unique, sets, sites, N] with occupied modes [B, N] and source rows [B].
std::tuple<at::Tensor, at::Tensor> indexed_spin_slogdet(const at::Tensor& spatial,
                                                        const at::Tensor& modes,
                                                        const at::Tensor& factors,
                                                        const at::Tensor& source);
std::tuple<at::Tensor, at::Tensor> indexed_complex_slogdet(const at::Tensor& spatial,
                                                           const at::Tensor& modes,
                                                           const at::Tensor& factors,
                                                           const at::Tensor& source);
} // namespace nqs_torch
