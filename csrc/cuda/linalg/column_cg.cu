// FP64 PCG for independent Gram blocks coupled by a small dense ridge.
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#ifndef NQS_SIMT_NAMESPACE
#define NQS_SIMT_NAMESPACE nqs_torch_simt
#endif

namespace {
constexpr int threads = 256;
constexpr int warps = threads / 32;

__device__ double warp_sum(double x) {
#pragma unroll
    for (int d = 16; d; d >>= 1)
        x += __shfl_down_sync(0xffffffffu, x, d);
    return x;
}

__device__ double block_sum(double x) {
    __shared__ double scratch[warps];
    const int tid = threadIdx.x;
    x = warp_sum(x);
    if (!(tid % 32))
        scratch[tid / 32] = x;
    __syncthreads();
    return tid < 32 ? warp_sum(tid < warps ? scratch[tid] : 0.) : 0.;
}

template <bool streaming = false>
__device__ double dot(const double* a, const double* b, int n, int start, int stride) {
    const auto x = reinterpret_cast<const double2*>(a);
    const auto y = reinterpret_cast<const double2*>(b);
    double s = 0, t = 0;
#pragma unroll 8
    for (int i = start; i < n / 2; i += stride) {
        const double2 value = streaming ? __ldcs(x + i) : x[i];
        s = fma(value.x, y[i].x, s);
        t = fma(value.y, y[i].y, t);
    }
    return s + t;
}

__global__ void compress(int n, int h, const double* v, const double* r, double* small) {
    const int j = blockIdx.x;
    double s = block_sum(dot(v + j * n, r + (j / h) * n, n, threadIdx.x, threads));
    if (!threadIdx.x)
        small[j] = s;
}

// Apply the Woodbury inverse (r - V^T V r) / d within each column.
__global__ void expand(int n, int h, int k, const double* v, const double* r, const double* small,
                       const double* ridge, double* z, double* parts) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int row = blockIdx.x * 32 + lane, a = row / n;
    double s = 0;
#pragma unroll 4
    for (int j = warp; j < h; j += warps)
        s = fma(v[(a * h + j) * n + row % n], small[a * h + j], s);
    __shared__ double scratch[warps][32];
    scratch[warp][lane] = s;
    __syncthreads();
    if (!warp) {
        double u = r[row];
#pragma unroll
        for (int j = 0; j < warps; ++j)
            u -= scratch[j][lane];
        u /= ridge[a * (k + 1)];
        z[row] = u;
        double value = warp_sum(u * r[row]);
        if (!lane)
            parts[blockIdx.x] = value;
    }
}

__device__ double reduce(const double* parts, int count) {
    double s = 0;
    for (int i = threadIdx.x; i < count; i += threads)
        s += parts[i];
    return block_sum(s);
}

__global__ void direction(int count, const double* z, double* p, const double* parts, double* rho) {
    const double next = reduce(parts, count / 32);
    __shared__ double beta;
    if (!threadIdx.x) {
        beta = *rho == 0 ? 0. : next / *rho;
        // Separate old and new rho so all blocks can update vectors concurrently.
        if (!blockIdx.x)
            rho[1] = next >= 0. ? next : NAN;
    }
    __syncthreads();
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i < count)
        p[i] = fma(beta, p[i], z[i]);
}

// Each warp owns a full row. Do not materialize the k*n by k*n shifted Gram.
template <bool stream_tail>
__global__ void multiply(int n, int k, int cached, const double* blocks, const double* ridge,
                         const double* p, double* y, double* parts) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int row = blockIdx.x * warps + warp, a = row / n;
    const double *g = blocks + row * n, *v = p + a * n;
    double s = warp_sum(stream_tail && row >= cached ? dot<true>(g, v, n, lane, 32)
                                                      : dot(g, v, n, lane, 32));
    __shared__ double scratch[warps];
    if (!lane) {
        for (int j = 0; j < k; ++j)
            s = fma(ridge[a * k + j], p[j * n + row % n], s);
        y[row] = s;
        scratch[warp] = s * p[row];
    }
    __syncthreads();
    if (!warp) {
        double value = warp_sum(lane < warps ? scratch[lane] : 0.);
        if (!lane)
            parts[blockIdx.x] = value;
    }
}

__global__ void update(int count, const double* parts, double* rho, const double* y,
                       const double* p, double* x, double* r) {
    double denom = reduce(parts, count / warps);
    __shared__ double alpha;
    if (!threadIdx.x) {
        alpha = rho[1] == 0 ? 0. : (denom > 0 ? rho[1] / denom : NAN);
        if (!blockIdx.x)
            rho[0] = rho[1];
    }
    __syncthreads();
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i < count) {
        r[i] = fma(-alpha, y[i], r[i]);
        x[i] = fma(alpha, p[i], x[i]);
    }
}

void column_cg_(const at::Tensor& blocks, const at::Tensor& basis, const at::Tensor& ridge,
                at::Tensor state, int64_t steps) {
    const at::Tensor* tensors[] = {&blocks, &basis, &ridge, &state};
    for (const auto* t : tensors) {
        TORCH_CHECK(t->is_cuda() && t->device() == blocks.device() && t->is_contiguous() &&
                        !t->requires_grad() && !t->is_neg() && t->scalar_type() == at::kDouble &&
                        reinterpret_cast<uintptr_t>(t->data_ptr()) % alignof(double2) == 0,
                    "expected aligned contiguous FP64 CUDA column CG tensors on one device");
    }
    TORCH_CHECK(blocks.dim() == 3 && basis.dim() == 3 && ridge.dim() == 2 && state.dim() == 3,
                "invalid column CG dimensions");
    const auto k = blocks.size(0), n = blocks.size(1), h = basis.size(1);
    TORCH_CHECK(k >= 1 && k <= 8 && n >= 128 && n <= 4096 && n % 32 == 0 && k * n <= 8192 &&
                    blocks.size(2) == n && basis.size(0) == k && basis.size(2) == n &&
                    h > 0 && h <= n && ridge.size(0) == k && ridge.size(1) == k &&
                    state.size(0) == 7 && state.size(1) == k && state.size(2) == n &&
                    steps > 0 && steps <= 128,
                "unsupported column CG shape or iteration count");
    TORCH_CHECK(!state.is_alias_of(blocks) && !state.is_alias_of(basis) && !state.is_alias_of(ridge),
                "column CG state must be private");
    c10::cuda::CUDAGuard guard(blocks.device());
    const auto stream = c10::cuda::getCurrentCUDAStream();
    const int count = k * n;
    const int tiles = (count + threads - 1) / threads;
    // When all rows no longer fit, stream the tail to keep the basis and hot rows in L2.
    const int capacity = at::cuda::getCurrentDeviceProperties()->l2CacheSize / sizeof(double);
    // Near the capacity boundary Ada still favors the branch-free load.
    const bool stream_tail = count * (n + h) > capacity + capacity / 32;
    const int cached = (capacity - 2 * count * h) / n;
    const double* gram = blocks.data_ptr<double>();
    const double* v = basis.data_ptr<double>();
    const double* d = ridge.data_ptr<double>();
    double* x = state.data_ptr<double>();
    double *r = x + count, *p = r + count, *z = p + count;
    double *y = z + count, *parts = y + count, *rho = parts + count;
    for (int i = 0; i < steps; ++i) {
        compress<<<k * h, threads, 0, stream>>>(n, h, v, r, y);
        expand<<<count / 32, threads, 0, stream>>>(n, h, k, v, r, y, d, z, parts);
        direction<<<tiles, threads, 0, stream>>>(count, z, p, parts, rho);
        if (stream_tail)
            multiply<true><<<count / warps, threads, 0, stream>>>(
                n, k, cached, gram, d, p, y, parts);
        else
            multiply<false><<<count / warps, threads, 0, stream>>>(
                n, k, count, gram, d, p, y, parts);
        update<<<tiles, threads, 0, stream>>>(count, parts, rho, y, p, x, r);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}
} // namespace

TORCH_LIBRARY_FRAGMENT(NQS_SIMT_NAMESPACE, ops) {
    ops.def("column_cg_(Tensor blocks, Tensor basis, Tensor ridge, Tensor(a!) state, int steps) -> ()");
}

TORCH_LIBRARY_IMPL(NQS_SIMT_NAMESPACE, CUDA, ops) {
    ops.impl("column_cg_", TORCH_FN(column_cg_));
}
