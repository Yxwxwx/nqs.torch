// Invert a private column-major Cholesky factor, writing only the lower triangle.
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/Exceptions.h>
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAGuard.h>
#include <cusolverDn.h>
#include <torch/library.h>

#include <climits>
#include <optional>

#ifndef NQS_SIMT_NAMESPACE
#define NQS_SIMT_NAMESPACE nqs_torch_simt
#endif

namespace {
std::optional<at::Tensor> potri_lower_(at::Tensor factor) {
    TORCH_CHECK(factor.is_cuda() && factor.dim() == 2 && factor.scalar_type() == at::kDouble &&
                    !factor.requires_grad() && !factor.is_neg(),
                "expected a materialized FP64 CUDA Cholesky factor for inference");
    const auto n = factor.size(0);
    TORCH_CHECK(n > 0 && n <= INT_MAX && factor.size(1) == n && factor.stride(0) == 1 &&
                    factor.stride(1) == n,
                "expected a square column-major Cholesky factor");
    c10::cuda::CUDAGuard guard(factor.device());
    auto handle = at::cuda::getCurrentCUDASolverDnHandle();
    double* data = factor.data_ptr<double>();
    int size = 0;
    TORCH_CUSOLVER_CHECK(
        cusolverDnDpotri_bufferSize(handle, CUBLAS_FILL_MODE_LOWER, n, data, n, &size));
    // Leave the factor intact if this library needs more than the two spare block buffers.
    if (size < 0 || size > 2 * n * n)
        return std::nullopt;
    auto work = at::empty({size}, factor.options());
    auto info = at::empty({}, factor.options().dtype(at::kInt));
    TORCH_CUSOLVER_CHECK(cusolverDnDpotri(handle, CUBLAS_FILL_MODE_LOWER, n, data, n,
                                        work.data_ptr<double>(), size, info.data_ptr<int>()));
    return info;
}
} // namespace

TORCH_LIBRARY_FRAGMENT(NQS_SIMT_NAMESPACE, ops) {
    ops.def("potri_lower_(Tensor(a!) factor) -> Tensor?");
}

TORCH_LIBRARY_IMPL(NQS_SIMT_NAMESPACE, CUDA, ops) {
    ops.impl("potri_lower_", TORCH_FN(potri_lower_));
}
