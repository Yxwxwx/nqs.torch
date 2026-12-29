// Real, scaled cofactors of small matrices, including at rank N-1 nodes.
#include <ATen/core/Tensor.h>
#include <ATen/ops/empty_like.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <climits>
#include <cmath>
#include <type_traits>

#ifndef NQS_SIMT_NAMESPACE
#define NQS_SIMT_NAMESPACE nqs_torch_simt
#endif

namespace {
constexpr int width = 16;

__device__ __forceinline__ unsigned group() {
    return threadIdx.x < width ? 0xffffu : 0xffff0000u;
}

template <class T>
__device__ __forceinline__ T from(T x, int lane) {
    return __shfl_sync(group(), x, lane, width);
}

__device__ __forceinline__ double maximum(double x) {
#pragma unroll
    for (int d = width / 2; d; d /= 2)
        x = fmax(x, __shfl_xor_sync(group(), x, d, width));
    return x;
}

__device__ __forceinline__ int first(bool selected) {
    return (__ffs(__ballot_sync(group(), selected)) - 1) % width;
}

// Each half warp owns one matrix. Lane i keeps row i and the two permutations.
template <int N>
__global__ void sweep(const double* matrix, const double* weight, const double* scale,
                      double* output, int count) {
    const int m = 2 * blockIdx.x + threadIdx.x / width;
    if (m >= count)
        return;
    const int i = threadIdx.x % width, base = m * N * N;
    double a[N], row_norm = 0., col_norm = 1.;
    bool finite = true;
#pragma unroll
    for (int j = 0; j < N; ++j) {
        a[j] = i < N ? matrix[base + i * N + j] : 0.;
        finite = finite && isfinite(a[j]);
        row_norm = fmax(row_norm, fabs(a[j]));
    }
    finite = __all_sync(group(), finite);
    if (row_norm == 0.)
        row_norm = 1.;
#pragma unroll
    for (int j = 0; j < N; ++j) {
        a[j] = __ddiv_rn(a[j], row_norm);
        double norm = maximum(fabs(a[j]));
        if (norm == 0.)
            norm = 1.;
        a[j] = __ddiv_rn(a[j], norm);
        if (i == j)
            col_norm = norm;
    }
    // Reproduce the even/odd reduction trees of the Triton reference.
    double row_log = log(row_norm), col_log = log(col_norm);
    double total = row_log + col_log;
    total += __shfl_xor_sync(group(), total, N % 2 ? 8 : 2, width);
    total += __shfl_xor_sync(group(), total, 1, width);
    total += __shfl_xor_sync(group(), total, N % 2 ? 4 : 8, width);
    total += __shfl_xor_sync(group(), total, N % 2 ? 2 : 4, width);
    const double w = weight[m];
    total += log(fabs(w)) - scale[m];
    bool valid = finite && w != 0., negative = w < 0.;
    int row = i, col = i;
#pragma unroll 1
    for (int k = 0; k < N - 1 && valid; ++k) {
        double column = 0.;
#pragma unroll
        for (int j = 0; j < N; ++j)
            if (k == j)
                column = a[j];
        double best = i >= k && i < N ? fabs(column) : -1.;
        double peak = maximum(best);
        int r = first(best == peak);
        // Weak columns require a complete pivot to preserve derivatives at nodes.
        if (peak < 0x1p-26) {
            int idx = k;
#pragma unroll
            for (int j = 0; j < N; ++j) {
                if (i >= k && i < N && j > k && fabs(a[j]) > best) {
                    idx = j;
                    best = fabs(a[j]);
                }
            }
            peak = maximum(best);
            if (peak == 0.) {
                valid = false;
                break;
            }
            r = first(best == peak);
            const int p = from(idx, r);
            double other = 0.;
#pragma unroll
            for (int j = 0; j < N; ++j)
                if (p == j)
                    other = a[j];
#pragma unroll
            for (int j = 0; j < N; ++j) {
                if (p == j)
                    a[j] = column;
                else if (k == j)
                    a[j] = other;
            }
            column = other;
            const int src = i == p ? k : i == k ? p : i;
            col = from(col, src);
            col_log = from(col_log, src);
            negative ^= p != k;
        }
        const double pivot = from(column, r), inv = __drcp_rn(pivot);
        const double old = from(column, k), mul = (i == r ? old : column) * inv;
        total += log(fabs(pivot));
        negative ^= (pivot < 0.) ^ (r != k);
        const int src = i == r ? k : i == k ? r : i;
        row = from(row, src);
        row_log = from(row_log, src);
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const double chosen = from(a[j], r), x = from(a[j], src);
            a[j] = j == k ? (i == k ? inv : -mul)
                          : (i == k ? chosen * inv : fma(-mul, chosen, x));
        }
    }
    // The final Schur complement may vanish. Form the adjugate without dividing by it.
    constexpr int last = N - 1;
    const double u = a[last], schur = from(u, last);
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const double v = from(a[j], last);
        const double adj = j == last ? (i == last ? 1. : -u)
                                     : (i == last ? v : fma(-u, v, schur * a[j]));
        const double magnitude = exp(log(fabs(adj)) + total - from(row_log, j) - col_log);
        const double value = (negative ^ (adj < 0.)) ? -magnitude : magnitude;
        const int original = from(row, j);
        if (i < N)
            output[base + original * N + col] = !finite ? NAN : (!valid || adj == 0. ? 0. : value);
    }
}

at::Tensor weighted_cofactors(const at::Tensor& matrix, const at::Tensor& weight,
                              const at::Tensor& scale) {
    TORCH_CHECK(matrix.is_cuda() && matrix.dim() >= 2 && matrix.size(-2) == matrix.size(-1) &&
                    matrix.size(-1) >= 9 && matrix.size(-1) <= 16 && matrix.numel() <= INT_MAX,
                "expected square CUDA matrices of order 9 through 16 with int32 offsets");
    const int n = matrix.size(-1), count = matrix.numel() / (n * n);
    TORCH_CHECK(weight.numel() == count && scale.numel() == count,
                "expected one weight and log scale per matrix");
    for (const auto* x : {&matrix, &weight, &scale})
        TORCH_CHECK(x->device() == matrix.device() && x->scalar_type() == at::kDouble &&
                        x->is_contiguous() && !x->requires_grad() && !x->is_neg(),
                    "expected materialized contiguous FP64 inputs on the same CUDA device");
    const c10::cuda::CUDAGuard guard(matrix.device());
    auto result = at::empty_like(matrix);
    if (!count)
        return result;
    auto launch = [&](auto order) {
        sweep<decltype(order)::value><<<(count + 1) / 2, 32, 0, c10::cuda::getCurrentCUDAStream()>>>(
            matrix.data_ptr<double>(), weight.data_ptr<double>(), scale.data_ptr<double>(),
            result.data_ptr<double>(), count);
    };
    switch (n) {
        case 9: launch(std::integral_constant<int, 9>{}); break;
        case 10: launch(std::integral_constant<int, 10>{}); break;
        case 11: launch(std::integral_constant<int, 11>{}); break;
        case 12: launch(std::integral_constant<int, 12>{}); break;
        case 13: launch(std::integral_constant<int, 13>{}); break;
        case 14: launch(std::integral_constant<int, 14>{}); break;
        case 15: launch(std::integral_constant<int, 15>{}); break;
        case 16: launch(std::integral_constant<int, 16>{}); break;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return result;
}
} // namespace

TORCH_LIBRARY_FRAGMENT(NQS_SIMT_NAMESPACE, ops) {
    ops.def("weighted_cofactors(Tensor matrix, Tensor weight, Tensor scale) -> Tensor");
}

TORCH_LIBRARY_IMPL(NQS_SIMT_NAMESPACE, CUDA, ops) {
    ops.impl("weighted_cofactors", TORCH_FN(weighted_cofactors));
}
