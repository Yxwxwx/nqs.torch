// In-place factorization of a strided, column-major Cholesky panel.
#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <climits>

#ifndef NQS_SIMT_NAMESPACE
#define NQS_SIMT_NAMESPACE nqs_torch_simt
#endif

namespace {
constexpr int rows = 64;
constexpr int groups = 4;
constexpr int width = rows / groups;

__global__ void __launch_bounds__(rows * groups)
    factor_panel(double* __restrict__ a, int ld, int n, int* info) {
    const int row = threadIdx.x, group = threadIdx.y;
    double x[width];
    __shared__ double column[rows], scale;
    if (row == 0 && group == 0)
        *info = 0;
#pragma unroll
    for (int i = 0; i < width; ++i) {
        const int c = group * width + i;
        x[i] = row < n && c <= row ? a[row + c * ld] : 0.;
    }
    // Keep each row fragment in registers. The owning group publishes one column.
#pragma unroll 1
    for (int block = 0; block * width < n; ++block) {
#pragma unroll
        for (int j = 0; j < width; ++j) {
            const int k = block * width + j;
            if (k >= n)
                break;
            if (row == k && group == block) {
                double d = x[j];
                if (!(d > 0 && isfinite(d))) {
                    *info = k + 1;
                    d = 1.;
                }
                scale = rsqrt(d);
            }
            __syncthreads();
            if (group == block) {
                const double v = x[j] * scale;
                column[row] = v;
                if (row >= k && row < n)
                    a[row + k * ld] = v;
            }
            __syncthreads();
            if (group >= block && row >= group * width) {
                const double r = column[row];
#pragma unroll
                for (int i = 0; i < width; ++i)
                    if (i > j || group > block)
                        x[i] = fma(-r, column[group * width + i], x[i]);
            }
        }
    }
}

constexpr int lanes = 16;
constexpr int solves = rows / lanes;

// Each half warp solves one trailing row. Keep four columns per lane in registers.
__global__ void solve_panel(double* __restrict__ a, int ld, int trailing) {
    constexpr int columns = rows / lanes;
    const int row = blockIdx.x * solves + threadIdx.x / lanes;
    const int lane = threadIdx.x % lanes;
    __shared__ double inverse[rows];
    inverse[threadIdx.x] = __drcp_rn(a[threadIdx.x * (ld + 1)]);
    double x[columns];
#pragma unroll
    for (int j = 0; j < columns; ++j)
        x[j] = row < trailing ? a[rows + row + (j * lanes + lane) * ld] : 0.;
    __syncthreads();
#pragma unroll
    for (int q = 0; q < columns; ++q) {
#pragma unroll
        for (int p = 0; p < lanes; ++p) {
            const int k = q * lanes + p;
            const double v = __shfl_sync(0xffffffffu, x[q], p, lanes) * inverse[k];
#pragma unroll
            for (int j = q; j < columns; ++j) {
                const int col = j * lanes + lane;
                if (col > k)
                    x[j] = fma(-v, a[col + k * ld], x[j]);
            }
            if (lane == p && row < trailing)
                a[rows + row + k * ld] = v;
        }
    }
}

void cholesky_panel_(at::Tensor a, at::Tensor info) {
    TORCH_CHECK(a.is_cuda() && a.dim() == 2 && a.scalar_type() == at::kDouble &&
                    !a.requires_grad() && !a.is_neg(),
                "expected a materialized FP64 CUDA inference panel");
    const auto height = a.size(0), n = a.size(1), ld = a.stride(1);
    TORCH_CHECK(n > 0 && n <= rows && (height == n || (n == rows && height > n)) &&
                    a.stride(0) == 1 && ld >= height && ld <= INT_MAX / n,
                "expected a square panel of order 1 through 64 or a tall 64-column panel");
    TORCH_CHECK(info.device() == a.device() && info.scalar_type() == at::kInt && info.dim() == 0 &&
                    !info.is_neg() && !info.is_alias_of(a),
                "expected separate scalar int32 status on the panel device");
    c10::cuda::CUDAGuard guard(a.device());
    factor_panel<<<1, dim3(rows, groups), 0, c10::cuda::getCurrentCUDAStream()>>>(
        a.data_ptr<double>(), ld, n, info.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (height > n) {
        const int trailing = height - n;
        const int blocks = (trailing + solves - 1) / solves;
        solve_panel<<<blocks, rows, 0, c10::cuda::getCurrentCUDAStream()>>>(a.data_ptr<double>(), ld,
                                                                         trailing);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}
} // namespace

TORCH_LIBRARY_FRAGMENT(NQS_SIMT_NAMESPACE, ops) {
    ops.def("cholesky_panel_(Tensor(a!) panel, Tensor(b!) info) -> ()");
}

TORCH_LIBRARY_IMPL(NQS_SIMT_NAMESPACE, CUDA, ops) {
    ops.impl("cholesky_panel_", TORCH_FN(cholesky_panel_));
}
