// Private column-major factors with LAPACK pivots and per-matrix info.
#include "batched_lu.h"

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <limits>
#include <mublas_v2.h>
#include <musa_runtime.h>
#include <torch_musa/csrc/aten/musa/MUSAContextLight.h>
#include <torch_musa/csrc/core/MUSAException.h>
#include <torch_musa/csrc/core/MUSAStream.h>

namespace nqs_torch::musa {
namespace {
__global__ void pointers(char* data, int64_t stride, void** addresses, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        addresses[i] = data + i * stride;
}
// SDK 5.2 may report zero info at a zero pivot and leaves order-one pivots unwritten.
__global__ void check_pivots(const double* lu, int n, int parts, int* pivots, int* info) {
    __shared__ int first;
    if (threadIdx.x == 0)
        first = n;
    __syncthreads();
    const int64_t base = static_cast<int64_t>(blockIdx.x) * n * n;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const double* pivot = lu + (base + static_cast<int64_t>(j) * (n + 1LL)) * parts;
        if (pivot[0] == 0.0 && (parts == 1 || pivot[1] == 0.0))
            atomicMin(&first, j);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        if (n == 1) {
            pivots[blockIdx.x] = 1;
            info[blockIdx.x] = first == 0;
        } else if (first < n && info[blockIdx.x] >= 0)
            info[blockIdx.x] = first + 1;
    }
}
} // namespace
std::tuple<at::Tensor, at::Tensor, at::Tensor> batched_lu(const at::Tensor& matrix) {
    TORCH_CHECK(
        matrix.device().type() == c10::DeviceType::PrivateUse1 && matrix.layout() == at::kStrided &&
            (matrix.scalar_type() == at::kDouble || matrix.scalar_type() == at::kComplexDouble) &&
            !matrix.requires_grad(),
        "expected a MUSA FP64 or complex128 inference tensor");
    TORCH_CHECK(matrix.dim() >= 2 && matrix.size(-1) == matrix.size(-2),
                "expected square matrices");
    const auto n = matrix.size(-1);
    TORCH_CHECK(n > 0 && n <= std::numeric_limits<int>::max(),
                "matrix order outside muBLAS bounds");
    const auto count = matrix.numel() / n / n;
    TORCH_CHECK(count <= std::numeric_limits<int>::max(), "batch outside muBLAS bounds");
    c10::DeviceGuard guard(matrix.device());
    auto lu = matrix.resolve_conj()
                  .resolve_neg()
                  .transpose(-1, -2)
                  .clone(at::MemoryFormat::Contiguous)
                  .transpose(-1, -2);
    auto ints = matrix.options().dtype(at::kInt);
    auto piv = at::empty(matrix.sizes().slice(0, matrix.dim() - 1), ints);
    auto info = at::empty(matrix.sizes().slice(0, matrix.dim() - 2), ints);
    const auto stream = c10::musa::getCurrentMUSAStream();
    if (count && n > 1) {
        auto storage = at::empty({count}, matrix.options().dtype(at::kLong));
        auto** addresses = reinterpret_cast<void**>(storage.data_ptr<int64_t>());
        pointers<<<(count + 255) / 256, 256, 0, stream>>>(
            static_cast<char*>(lu.data_ptr()), n * n * matrix.element_size(), addresses, count);
        C10_MUSA_KERNEL_LAUNCH_CHECK();
        auto handle = at::musa::getCurrentMUSABlasHandle();
        // SDK 5.2 ignores a null stream after the same handle used another stream.
        if (!stream.stream())
            TORCH_CHECK(mublasSetStream(handle, musaStreamLegacy) == MUBLAS_STATUS_SUCCESS,
                        "muBLAS failed to bind the default stream");
        auto status =
            matrix.is_complex()
                ? mublasZgetrfBatched(handle, n, reinterpret_cast<muDoubleComplex**>(addresses), n,
                                      piv.data_ptr<int>(), info.data_ptr<int>(), count)
                : mublasDgetrfBatched(handle, n, reinterpret_cast<double**>(addresses), n,
                                      piv.data_ptr<int>(), info.data_ptr<int>(), count);
        TORCH_CHECK(status == MUBLAS_STATUS_SUCCESS, "batched muBLAS LU failed, status ",
                    int(status));
    }
    if (count) {
        check_pivots<<<count, 128, 0, stream>>>(static_cast<const double*>(lu.const_data_ptr()), n,
                                                matrix.is_complex() ? 2 : 1, piv.data_ptr<int>(),
                                                info.data_ptr<int>());
        C10_MUSA_KERNEL_LAUNCH_CHECK();
    }
    return {lu, piv, info};
}
} // namespace nqs_torch::musa
