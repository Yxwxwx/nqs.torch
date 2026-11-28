// FP64 batched partial-pivot LU and register-resident signed log determinants.
#include "batched_lu.h"

#include <ATen/Functions.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/Exceptions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cublas_v2.h>

#include <math_constants.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>

namespace nqs_torch {
namespace {

__global__ void matrix_pointers(double* data, double** pointers, int count, int stride) {
    const auto i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        pointers[i] = data + i * stride;
    }
}

int64_t matrix_order(const at::Tensor& matrix) {
    TORCH_CHECK(matrix.is_cuda() && matrix.scalar_type() == at::kDouble,
                "batched factorization expects a CUDA float64 tensor");
    TORCH_CHECK(!matrix.requires_grad() && !matrix.is_neg(),
                "batched factorization requires materialized inference storage");
    TORCH_CHECK(matrix.dim() >= 2 && matrix.size(-1) == matrix.size(-2) &&
                    matrix.transpose(-2, -1).is_contiguous(),
                "batched factorization requires contiguous, column-major square matrices");
    return matrix.size(-1);
}

template <int N>
__global__ void warp_slogdet_kernel(const double* matrices, double* logs, int count) {
    constexpr unsigned full = 0xffffffffu;
    const int matrix = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (matrix >= count)
        return;
    const double* a = matrices + static_cast<int64_t>(matrix) * N * N;
    // Unroll the columns so both rows stay in registers for the life of the warp.
    double lower[N], upper[N];
    bool bad = false;
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        lower[j] = a[j * N + lane];
        upper[j] = lane + 32 < N ? a[j * N + lane + 32] : 0.0;
        bad |= !isfinite(lower[j]) || !isfinite(upper[j]);
    }
    const bool invalid = __any_sync(full, bad);
    if (invalid) {
        if (lane == 0) {
            logs[2 * matrix] = CUDART_NAN;
            logs[2 * matrix + 1] = 0.0;
        }
        return;
    }
    // Track the order of uneliminated rows to get the swap sign without moving data.
    uint64_t live = ~uint64_t(0) >> (64 - N);
    bool active_low = true, active_high = lane + 32 < N;
    double diag_low = 1.0, diag_high = 1.0;
    int parity = 0;
    #pragma unroll
    for (int k = 0; k < N; ++k) {
        const double low = active_low ? fabs(lower[k]) : -1.0;
        const double high = active_high ? fabs(upper[k]) : -1.0;
        const bool overflow = __any_sync(full, !isfinite(low) || !isfinite(high));
        double top = fmax(low, high);
        #pragma unroll
        for (int delta = 16; delta; delta >>= 1)
            top = fmax(top, __shfl_xor_sync(full, top, delta));
        const unsigned lo = __ballot_sync(full, low == top && active_low);
        const unsigned hi = __ballot_sync(full, high == top && active_high);
        if (top == 0.0 || overflow) {
            if (lane == 0) {
                logs[2 * matrix] = overflow ? CUDART_NAN : -CUDART_INF;
                logs[2 * matrix + 1] = 0.0;
            }
            return;
        }
        const bool upper_wins = lo == 0;
        const int pivot = __ffs(upper_wins ? hi : lo) - 1;
        const double d = __shfl_sync(full, upper_wins ? upper[k] : lower[k], pivot);
        const auto winner = uint64_t(1) << (pivot + (upper_wins ? 32 : 0));
        parity ^= (__popcll(live & (winner - 1)) & 1) ^ signbit(d);
        live ^= winner;
        if (lane == pivot) {
            if (upper_wins) {
                active_high = false;
                diag_high = d;
            } else {
                active_low = false;
                diag_low = d;
            }
        }
        const bool normal = top >= 0x1p-970 && top <= 0x1p970;
        const double inv = normal ? __drcp_rn(d) : 0.0;
        const double lo_scale = normal ? lower[k] * inv : lower[k] / d;
        const double hi_scale = normal ? upper[k] * inv : upper[k] / d;
        #pragma unroll
        for (int j = k + 1; j < N; ++j) {
            const double v = __shfl_sync(full, upper_wins ? upper[j] : lower[j], pivot);
            if (active_low)
                lower[j] = fma(-lo_scale, v, lower[j]);
            if (active_high)
                upper[j] = fma(-hi_scale, v, upper[j]);
        }
    }
    double total = log(fabs(diag_low)) + log(fabs(diag_high));
    #pragma unroll
    for (int delta = 16; delta; delta >>= 1)
        total += __shfl_down_sync(full, total, delta);
    if (lane == 0) {
        logs[2 * matrix] = total;
        logs[2 * matrix + 1] = parity ? -1.0 : 1.0;
    }
}

constexpr int warp_min_order = 33;
constexpr int warp_max_order = 64;

template <int N>
void launch_warp_slogdet(const double* a, double* out, int count, cudaStream_t stream) {
    warp_slogdet_kernel<N><<<(count + 1) / 2, 64, 0, stream>>>(a, out, count);
}

template <std::size_t... I>
constexpr auto warp_launchers(std::index_sequence<I...>) {
    return std::array{&launch_warp_slogdet<warp_min_order + I>...};
}

// A compile-time order lets the compiler assign the matrix columns to registers.
constexpr auto warp_launch =
    warp_launchers(std::make_index_sequence<warp_max_order - warp_min_order + 1>{});

}  // namespace

std::tuple<at::Tensor, at::Tensor> batched_lu_(at::Tensor matrix) {
    const auto width = matrix_order(matrix);
    TORCH_CHECK(0 < width && width <= 64, "batched_lu_ requires matrix order 1 through 64");
    const auto count = matrix.numel() / (width * width);
    TORCH_CHECK(count <= std::numeric_limits<int>::max(), "batched_lu_ batch exceeds cuBLAS limits");
    const c10::cuda::CUDAGuard guard(matrix.device());
    auto pivots = at::empty(matrix.sizes().slice(0, matrix.dim() - 1), matrix.options().dtype(at::kInt));
    auto info = at::empty(matrix.sizes().slice(0, matrix.dim() - 2), matrix.options().dtype(at::kInt));
    if (count != 0) {
        static_assert(sizeof(double*) == sizeof(std::int64_t));
        auto addresses = at::empty({count}, matrix.options().dtype(at::kLong));
        auto** pointers = reinterpret_cast<double**>(addresses.data_ptr<std::int64_t>());
        const auto stream = at::cuda::getCurrentCUDAStream();
        matrix_pointers<<<(count + 255) / 256, 256, 0, stream>>>(
            matrix.data_ptr<double>(), pointers, count, width * width);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        TORCH_CUDABLAS_CHECK(cublasDgetrfBatched(
            at::cuda::getCurrentCUDABlasHandle(), width, pointers, width,
            pivots.data_ptr<int>(), info.data_ptr<int>(), count));
    }
    return {pivots, info};
}

at::Tensor warp_slogdet(const at::Tensor& matrix) {
    const auto width = matrix_order(matrix);
    TORCH_CHECK(width >= warp_min_order && width <= warp_max_order,
                "warp_slogdet requires matrix order 33 through 64");
    const auto count = matrix.numel() / (width * width);
    TORCH_CHECK(count <= std::numeric_limits<int>::max() / 2, "warp_slogdet batch is too large");
    const c10::cuda::CUDAGuard guard(matrix.device());
    auto shape = matrix.sizes().slice(0, matrix.dim() - 2).vec();
    shape.push_back(2);
    auto result = at::empty(shape, matrix.options());
    if (count != 0) {
        warp_launch[width - warp_min_order](matrix.const_data_ptr<double>(), result.data_ptr<double>(),
                                            count, at::cuda::getCurrentCUDAStream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return result;
}

}  // namespace nqs_torch
