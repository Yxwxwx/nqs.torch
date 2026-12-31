// Newton iteration for small real Tyler shape matrices in a moving whitened basis.
#include <ATen/core/Tensor.h>
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>
#include <type_traits>

#ifndef NQS_SIMT_NAMESPACE
#define NQS_SIMT_NAMESPACE nqs_torch_simt
#endif

namespace {
constexpr int threads = 256;

__device__ int index_pair(int i, int j) {
    return i >= j ? i * (i + 1) / 2 + j : j * (j + 1) / 2 + i;
}

__device__ int triangle_row(int index) {
    int i = 0;
    while (index_pair(i, i) < index)
        ++i;
    return i;
}

template <int K>
__global__ void fit(const double* __restrict__ packed, int n, double* __restrict__ weights,
                    double* __restrict__ status) {
    // A = yy^T / ||y||^2. Pack both A and its symmetric second moment.
    constexpr int M = K * (K + 1) / 2, D = M * (M + 1) / 2;
    __shared__ double local[D][threads / 32], moment[D], basis[K][K], t[K][K];
    __shared__ double h[M][M + 1], x[K][K], update[K][K], next[K][K], correction2;
    __shared__ bool done, valid;
    const int tid = threadIdx.x, i = tid / K, j = tid % K;
    if (tid < K * K)
        basis[i][j] = i == j;
    if (!tid) {
        status[0] = 0; // Decline unless convergence and conditioning are both verified.
        status[1] = INFINITY;
    }
    __syncthreads();
    for (int iter = 1; iter <= 64; ++iter) {
        double acc[D] = {};
        for (int row = tid; row < n; row += threads) {
            const double* f = packed + row * (K + 1);
            double y[K] = {}, a[M], p = 0;
#pragma unroll
            for (int v = 0; v < K; ++v) {
#pragma unroll
                for (int u = 0; u < K; ++u)
                    y[v] = fma(f[u], basis[u][v], y[v]);
                p = fma(y[v], y[v], p);
            }
            const double inv = 1. / p;
            weights[row] = f[K] * inv;
#pragma unroll
            for (int u = 0; u < K; ++u)
#pragma unroll
                for (int v = 0; v <= u; ++v)
                    a[index_pair(u, v)] = (y[u] * y[v]) * inv;
#pragma unroll
            for (int u = 0; u < M; ++u)
#pragma unroll
                for (int v = 0; v <= u; ++v)
                    acc[index_pair(u, v)] = fma(f[K] * a[u], a[v], acc[index_pair(u, v)]);
        }
#pragma unroll
        for (int l = 0; l < D; ++l) {
            double sum = acc[l];
#pragma unroll
            for (int d = 16; d; d >>= 1)
                sum += __shfl_down_sync(0xffffffffu, sum, d);
            if (!(tid % 32))
                local[l][tid / 32] = sum;
        }
        __syncthreads();
        if (tid < D) {
            double sum = 0;
#pragma unroll
            for (int l = 0; l < threads / 32; ++l)
                sum += local[tid][l];
            moment[tid] = sum;
        }
        __syncthreads();
        if (tid < K * K) {
            double sum = 0;
#pragma unroll
            for (int l = 0; l < K; ++l)
                sum += moment[index_pair(index_pair(i, j), index_pair(l, l))];
            t[i][j] = sum;
            if (i >= j)
                h[index_pair(i, j)][M] = sum - (i == j);
        }
        __syncthreads();
        if (!tid) {
            double err = 0;
            for (int u = 0; u < K; ++u)
                for (int v = 0; v < K; ++v) {
                    double s = t[u][v] - (u == v);
                    err = fma(s, s, err);
                }
            status[1] = sqrt(err);
            done = !(status[1] > 1.e-11) || !isfinite(err);
            valid = isfinite(err);
        }
        __syncthreads();
        if (tid < M * M) {
            // Symmetric coordinates of (TX + XT)/2 - sum mass A tr(AX).
            const int u = tid / M, v = tid % M;
            const int a = triangle_row(u), b = u - index_pair(a, 0);
            const int r = triangle_row(v), s = v - index_pair(r, 0);
            double value = (s == b ? t[a][r] : 0.) + (a == r ? t[b][s] : 0.);
            if (r != s)
                value += (r == b ? t[a][s] : 0.) + (a == s ? t[b][r] : 0.);
            // At convergence lift the scale mode and test a lower bound on all shape curvatures.
            double shift = done ? (a == b && r == s ? 1. / K : 0.) - (u == v ? 1.e-9 : 0.)
                                : (u == v ? 1.e-10 : 0.);
            h[u][v] = 0.5 * value - (r == s ? 1. : 2.) * moment[index_pair(u, v)] + shift;
        }
        __syncthreads();
        // The packed system is diagonally similar to a positive definite matrix.
        for (int l = 0; l < M; ++l) {
            if (done && !tid && !(h[l][l] > 0.))
                valid = false;
            if (tid > l && tid <= M)
                h[l][tid] /= h[l][l];
            __syncthreads();
            const int row = tid / (M + 1), col = tid % (M + 1);
            if (row < M && row != l && col > l)
                h[row][col] = fma(-h[row][l], h[l][col], h[row][col]);
            __syncthreads();
        }
        if (tid < K * K) {
            double norm2 = 0;
#pragma unroll
            for (int u = 0; u < K; ++u)
#pragma unroll
                for (int v = 0; v < K; ++v) {
                    double z = h[index_pair(u, v)][M];
                    norm2 = fma(z, z, norm2);
                }
            if (!tid)
                correction2 = norm2;
            x[i][j] = h[index_pair(i, j)][M] * (-0.5 / sqrt(fmax(1., norm2)));
        }
        __syncthreads();
        // A small moment residual alone can mask a large error along a soft mode.
        if (done && (!valid || correction2 <= 1.e-16)) {
            if (!tid && valid)
                status[0] = iter;
            return;
        }
        if (tid < K * K) {
            double z = 0;
#pragma unroll
            for (int l = 0; l < K; ++l)
                z = fma(x[i][l], x[l][j], z);
            update[i][j] = (i == j) + x[i][j] + 0.5 * z;
        }
        __syncthreads();
        if (tid < K * K) {
            double z = 0;
#pragma unroll
            for (int l = 0; l < K; ++l)
                z = fma(basis[i][l], update[l][j], z);
            next[i][j] = z;
        }
        __syncthreads();
        if (tid < K * K) {
            double norm2 = 0;
#pragma unroll
            for (int u = 0; u < K; ++u)
#pragma unroll
                for (int v = 0; v < K; ++v)
                    norm2 = fma(next[u][v], next[u][v], norm2);
            basis[i][j] = next[i][j] * (sqrt(double(K)) / sqrt(norm2));
        }
        __syncthreads();
    }
}

std::tuple<at::Tensor, at::Tensor> tyler_fit(const at::Tensor& packed) {
    TORCH_CHECK(packed.is_cuda() && packed.scalar_type() == at::kDouble && packed.dim() == 2 &&
                    packed.is_contiguous() && !packed.is_neg() && !packed.requires_grad(),
                "expected contiguous FP64 CUDA Tyler rows");
    const auto n = packed.size(0), k = packed.size(1) - 1;
    TORCH_CHECK(n > 0 && n <= 4096 && k >= 2 && k <= 4, "unsupported Tyler row shape");
    c10::cuda::CUDAGuard guard(packed.device());
    auto weights = at::empty({n}, packed.options());
    auto status = at::empty({2}, packed.options());
    auto dispatch = [&](auto count) {
        constexpr int K = decltype(count)::value;
        fit<K><<<1, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
            packed.data_ptr<double>(), n, weights.data_ptr<double>(), status.data_ptr<double>());
    };
    if (k == 2)
        dispatch(std::integral_constant<int, 2>{});
    else if (k == 3)
        dispatch(std::integral_constant<int, 3>{});
    else
        dispatch(std::integral_constant<int, 4>{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {weights, status};
}
} // namespace

TORCH_LIBRARY_FRAGMENT(NQS_SIMT_NAMESPACE, ops) {
    ops.def("tyler_fit(Tensor packed) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(NQS_SIMT_NAMESPACE, CUDA, ops) {
    ops.impl("tyler_fit", TORCH_FN(tyler_fit));
}
