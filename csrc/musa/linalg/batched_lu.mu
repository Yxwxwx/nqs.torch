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
__global__ void prepare(double* data, int n, int parts, void** addresses, uint8_t* flags) {
    const int64_t size = static_cast<int64_t>(n) * n * parts;
    auto* matrix = data + static_cast<int64_t>(blockIdx.x) * size;
    bool bad = false, extreme = false;
    for (int64_t j = threadIdx.x; j < size; j += blockDim.x) {
        double a = fabs(matrix[j]);
        bad |= !isfinite(a);
        extreme |= a > 0x1p450 || (a != 0.0 && a < 0x1p-450);
    }
    bad = __syncthreads_or(bad);
    extreme = __syncthreads_or(extreme);
    // SDK 5.2 getrf on a nonfinite pivot can write before the matrix allocation.
    if (bad || extreme)
        for (int64_t j = threadIdx.x; j < size; j += blockDim.x)
            matrix[j] = (j % parts == 0 && (j / parts) % (n + 1LL) == 0) ? 1.0 : 0.0;
    if (threadIdx.x == 0) {
        addresses[blockIdx.x] = matrix;
        flags[blockIdx.x] = bad ? 1 : int(extreme) * 2;
    }
}
// A finite extreme column can underflow the library's complex pivot score. Factor
// just these rows on their own block; scaling the divisor keeps multipliers finite.
__device__ void extreme_lu(const double* source, double* lu, int n, int parts, int* pivots,
                           int* info, int& pivot) {
    const int64_t extent = static_cast<int64_t>(n) * n;
    for (int64_t cell = threadIdx.x; cell < extent; cell += blockDim.x) {
        auto src = source + ((cell % n) * n + cell / n) * parts;
        lu[cell * parts] = src[0];
        if (parts == 2)
            lu[cell * parts + 1] = src[1];
    }
    if (threadIdx.x == 0)
        *info = 0;
    __syncthreads();
    for (int k = 0; k < n; ++k) {
        auto* column = lu + static_cast<int64_t>(k) * n * parts;
        if (threadIdx.x == 0) {
            double best = -1.0;
            for (int i = k; i < n; ++i) {
                const auto* z = column + static_cast<int64_t>(i) * parts;
                const double size = parts == 1 ? fabs(z[0]) : fmax(fabs(z[0]), fabs(z[1]));
                if (size > best) {
                    best = size;
                    pivot = i;
                }
            }
            pivots[k] = pivot + 1;
            if (best == 0.0 && !*info)
                *info = k + 1;
        }
        __syncthreads();
        if (pivot != k)
            for (int j = threadIdx.x; j < n; j += blockDim.x) {
                auto* col = lu + static_cast<int64_t>(j) * n * parts;
                for (int c = 0; c < parts; ++c) {
                    double tmp = col[k * parts + c];
                    col[k * parts + c] = col[pivot * parts + c];
                    col[pivot * parts + c] = tmp;
                }
            }
        __syncthreads();
        const double ar = column[k * parts], ai = parts == 2 ? column[k * parts + 1] : 0.0;
        const double scale = fmax(fabs(ar), fabs(ai));
        if (scale > 0.0) {
            const double r = ar / scale, im = ai / scale, norm = r * r + im * im;
            for (int i = k + 1 + threadIdx.x; i < n; i += blockDim.x) {
                auto* z = column + i * parts;
                const double br = z[0] / scale, bi = parts == 2 ? z[1] / scale : 0.0;
                z[0] = (br * r + bi * im) / norm;
                if (parts == 2)
                    z[1] = (bi * r - br * im) / norm;
            }
        }
        __syncthreads();
        const int tail = n - k - 1;
        for (int64_t idx = threadIdx.x; idx < static_cast<int64_t>(tail) * tail;
             idx += blockDim.x) {
            const int i = k + 1 + idx % tail, j = k + 1 + idx / tail;
            auto* col = lu + static_cast<int64_t>(j) * n * parts;
            const auto* lower = column + i * parts;
            const auto* upper = col + k * parts;
            col[i * parts] -= lower[0] * upper[0] - (parts == 2 ? lower[1] * upper[1] : 0.0);
            if (parts == 2)
                col[i * parts + 1] -= lower[0] * upper[1] + lower[1] * upper[0];
        }
        __syncthreads();
    }
}
// SDK 5.2 may report zero info at a zero pivot and leaves order-one pivots unwritten.
__global__ void check_pivots(const double* source, double* lu, int n, int parts, int* pivots,
                             int* info, const uint8_t* flags) {
    __shared__ int first;
    if (threadIdx.x == 0)
        first = n;
    __syncthreads();
    const int64_t base = static_cast<int64_t>(blockIdx.x) * n * n;
    if (n > 1 && flags[blockIdx.x] == 2) {
        extreme_lu(source + base * parts, lu + base * parts, n, parts,
                   pivots + static_cast<int64_t>(blockIdx.x) * n, info + blockIdx.x, first);
        return;
    }
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const double* pivot = lu + (base + static_cast<int64_t>(j) * (n + 1LL)) * parts;
        if (pivot[0] == 0.0 && (parts == 1 || pivot[1] == 0.0))
            atomicMin(&first, j);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        if (n == 1) {
            pivots[blockIdx.x] = 1;
            const bool bad = !isfinite(lu[base]) || (parts == 2 && !isfinite(lu[base + 1]));
            info[blockIdx.x] = bad ? -1 : int(first == 0);
        } else if (flags[blockIdx.x] == 1)
            info[blockIdx.x] = -1;
        else if (first < n && info[blockIdx.x] >= 0)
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
    TORCH_CHECK(n > 0 && n <= std::numeric_limits<int>::max() / 2,
                "matrix order outside muBLAS bounds");
    const auto count = matrix.numel() / n / n;
    TORCH_CHECK(count <= std::numeric_limits<int>::max(), "batch outside muBLAS bounds");
    c10::DeviceGuard guard(matrix.device());
    auto source = matrix.resolve_conj().resolve_neg().contiguous();
    auto lu = source.transpose(-1, -2).clone(at::MemoryFormat::Contiguous).transpose(-1, -2);
    auto ints = matrix.options().dtype(at::kInt);
    auto piv = at::empty(matrix.sizes().slice(0, matrix.dim() - 1), ints);
    auto info = at::empty(matrix.sizes().slice(0, matrix.dim() - 2), ints);
    const auto stream = c10::musa::getCurrentMUSAStream();
    const int parts = matrix.is_complex() ? 2 : 1;
    at::Tensor flags;
    if (count && n > 1) {
        auto storage = at::empty({count}, matrix.options().dtype(at::kLong));
        flags = at::empty({count}, matrix.options().dtype(at::kByte));
        auto** addresses = reinterpret_cast<void**>(storage.data_ptr<int64_t>());
        prepare<<<count, 128, 0, stream>>>(static_cast<double*>(lu.data_ptr()), n, parts, addresses,
                                           flags.data_ptr<uint8_t>());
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
        check_pivots<<<count, 128, 0, stream>>>(
            static_cast<const double*>(source.const_data_ptr()),
            static_cast<double*>(lu.data_ptr()), n, parts, piv.data_ptr<int>(),
            info.data_ptr<int>(), flags.defined() ? flags.data_ptr<uint8_t>() : nullptr);
        C10_MUSA_KERNEL_LAUNCH_CHECK();
    }
    return {lu, piv, info};
}
} // namespace nqs_torch::musa
