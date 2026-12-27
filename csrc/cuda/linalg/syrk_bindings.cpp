// Write one triangle of a row Gram into caller-owned scratch.
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/Exceptions.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublas_v2.h>
#include <torch/library.h>

#include <climits>

#ifndef NQS_SIMT_NAMESPACE
#define NQS_SIMT_NAMESPACE nqs_torch_simt
#endif

namespace {
template <cublasFillMode_t Triangle>
void syrk_(at::Tensor out, const at::Tensor& rows) {
    TORCH_CHECK(rows.is_cuda() && rows.device() == out.device() && rows.dim() == 2 &&
                    out.dim() == 2 && out.is_contiguous() && !out.is_alias_of(rows),
                "expected separate CUDA feature and contiguous Gram matrices");
    const auto n = rows.size(0), k = rows.size(1), ld = rows.stride(0);
    TORCH_CHECK(n > 0 && n <= INT_MAX && k > 0 && rows.stride(1) == 1 && ld >= k &&
                    ld <= INT_MAX && out.size(0) == n && out.size(1) == n,
                "invalid feature strides, row count or Gram dimensions");
    TORCH_CHECK(out.scalar_type() == at::kDouble && rows.scalar_type() == at::kDouble &&
                    !out.requires_grad() && !rows.requires_grad() && !out.is_neg() && !rows.is_neg(),
                "expected FP64 Gram scratch and materialized inference features");
    c10::cuda::CUDAGuard guard(rows.device());
    constexpr double alpha = 1., beta = 0.;
    // The column-major cuBLAS view transposes both the input and the output.
    TORCH_CUDABLAS_CHECK(cublasDsyrk(at::cuda::getCurrentCUDABlasHandle(), Triangle,
                                      CUBLAS_OP_T, n, k, &alpha, rows.const_data_ptr<double>(), ld,
                                      &beta, out.data_ptr<double>(), n));
}
} // namespace

TORCH_LIBRARY_FRAGMENT(NQS_SIMT_NAMESPACE, ops) {
    ops.def("syrk_lower_(Tensor(a!) out, Tensor rows) -> ()");
    ops.def("syrk_upper_(Tensor(a!) out, Tensor rows) -> ()");
}

TORCH_LIBRARY_IMPL(NQS_SIMT_NAMESPACE, CUDA, ops) {
    ops.impl("syrk_lower_", TORCH_FN(syrk_<CUBLAS_FILL_MODE_UPPER>));
    ops.impl("syrk_upper_", TORCH_FN(syrk_<CUBLAS_FILL_MODE_LOWER>));
}
