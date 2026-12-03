// Private column-major workspaces for partial-pivot batched cuBLAS LU.
#include "batched_lu.h"

#include <ATen/Functions.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/Exceptions.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublas_v2.h>

#include <cstdint>
#include <limits>

namespace nqs_torch {
namespace {

__global__ void matrix_pointers(char* data, void** pointers, int count, int stride_bytes) {
    const auto i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        pointers[i] = data + i * stride_bytes;
    }
}

} // namespace

std::tuple<at::Tensor, at::Tensor> batched_lu_(at::Tensor matrix) {
    const auto width = matrix_order(matrix);
    TORCH_CHECK(0 < width && width <= 128, "batched_lu_ requires matrix order 1 through 128");
    const auto count = matrix.numel() / (width * width);
    TORCH_CHECK(count <= std::numeric_limits<int>::max(),
                "batched_lu_ batch exceeds cuBLAS limits");
    const c10::cuda::CUDAGuard guard(matrix.device());
    auto pivots =
        at::empty(matrix.sizes().slice(0, matrix.dim() - 1), matrix.options().dtype(at::kInt));
    auto info =
        at::empty(matrix.sizes().slice(0, matrix.dim() - 2), matrix.options().dtype(at::kInt));
    if (count != 0) {
        static_assert(sizeof(double*) == sizeof(std::int64_t));
        auto addresses = at::empty({count}, matrix.options().dtype(at::kLong));
        auto** pointers = reinterpret_cast<void**>(addresses.data_ptr<std::int64_t>());
        const auto stream = at::cuda::getCurrentCUDAStream();
        matrix_pointers<<<(count + 255) / 256, 256, 0, stream>>>(
            static_cast<char*>(matrix.data_ptr()), pointers, count,
            width * width * matrix.element_size());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        auto handle = at::cuda::getCurrentCUDABlasHandle();
        if (matrix.is_complex()) {
            TORCH_CUDABLAS_CHECK(
                cublasZgetrfBatched(handle, width, reinterpret_cast<cuDoubleComplex**>(pointers),
                                    width, pivots.data_ptr<int>(), info.data_ptr<int>(), count));
        } else {
            TORCH_CUDABLAS_CHECK(
                cublasDgetrfBatched(handle, width, reinterpret_cast<double**>(pointers), width,
                                    pivots.data_ptr<int>(), info.data_ptr<int>(), count));
        }
    }
    return {pivots, info};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> cublas_lu(const at::Tensor& matrix) {
    TORCH_CHECK(matrix.dim() >= 2 && matrix.size(-1) == matrix.size(-2),
                "cublas_lu expects square matrices");
    TORCH_CHECK(
        matrix.is_cuda() &&
            (matrix.scalar_type() == at::kDouble || matrix.scalar_type() == at::kComplexDouble) &&
            !matrix.requires_grad() && !matrix.is_neg() && !matrix.is_conj(),
        "cublas_lu expects materialized CUDA inference input");
    const auto n = matrix.size(-1);
    TORCH_CHECK(0 < n && n <= 128 && matrix.numel() / (n * n) <= std::numeric_limits<int>::max(),
                "cublas_lu expects order 1 through 128 and an int32 batch size");
    // cuBLAS overwrites its column-major input. Preserve the caller's matrix and
    // factor the ordinary transpose for row-major input; both determinants agree.
    const auto source =
        matrix.transpose(-1, -2).is_contiguous() ? matrix.transpose(-1, -2) : matrix;
    auto lu = source.clone(at::MemoryFormat::Contiguous).transpose(-1, -2);
    auto [pivots, info] = batched_lu_(lu);
    return {lu, pivots, info};
}

} // namespace nqs_torch
