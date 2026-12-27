// FP64 spatial networks with dense and occupied-site output tiles.
#include "spatial_projection.h"

#include <ATen/Functions.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <climits>
#include <type_traits>

namespace nqs_torch {
namespace {
constexpr int threads = 128;

// Short inner dimensions on Volta. Each thread owns a 4 x 4 output tile.
// Transpose both inputs in shared memory and add the bias after the last FMA.
template <int M, int N, int K, bool Silu>
__global__ void __launch_bounds__(128, (Silu ? 1 : 5)) dense(
    const double* __restrict__ x, const double* __restrict__ weight,
    const double* __restrict__ bias, double* __restrict__ output, int batch, int width, int features) {
    constexpr int nx = N / 4, ny = M / 4;
    static_assert(nx * ny == threads && M * K % threads == 0 && N * K % threads == 0);
    const int tid = threadIdx.x, ii = tid / nx, jj = tid % nx;
    const int start = blockIdx.x * M, col = blockIdx.y * N;
    double total[4][4] = {};
    // For K=16 the transposed stores of each half warp need an odd stride
    // to cover all 16 FP64 bank pairs. K=8 interleaves two groups of eight.
    constexpr int pad = K == 16 ? 3 : 2;
    __shared__ double a[K][M + pad], w[K][N + pad];
    for (int k = 0; k < features; k += K) {
        __syncthreads();
        const int j = k + tid % K;
#pragma unroll
        for (int l = 0; l < M * K / threads; ++l) {
            const int i = (tid + l * threads) / K;
            a[tid % K][i] = start + i < batch && j < features ? x[(start + i) * features + j] : 0.;
        }
#pragma unroll
        for (int l = 0; l < N * K / threads; ++l) {
            const int i = (tid + l * threads) / K;
            w[tid % K][i] = col + i < width && j < features ? weight[(col + i) * features + j] : 0.;
        }
        __syncthreads();
#pragma unroll
        for (int q = 0; q < K; ++q) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
#pragma unroll
                for (int c = 0; c < 4; ++c)
                    total[r][c] = __fma_rn(a[q][ii + ny * r], w[q][jj + nx * c], total[r][c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int j = col + jj + nx * c;
        const double shift = j < width ? bias[j] : 0.;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = start + ii + ny * r;
            if (i < batch && j < width) {
                const double value = total[r][c] + shift;
                output[i * width + j] = Silu ? __ddiv_rn(value, 1. + exp(-value)) : value;
            }
        }
    }
}

__global__ void select_rows(const int64_t* occupation, int* ids, int* counts, int batch, int sites) {
    const int site = blockIdx.y, row = blockIdx.x * threads + threadIdx.x;
    const bool take = row < batch && occupation[row * sites + site] != 0;
    const unsigned active = __ballot_sync(0xffffffff, take);
    if (!active)
        return;
    // The list order is immaterial. Each output row has exactly one writer.
    const int lane = threadIdx.x % 32;
    int base = lane == 0 ? atomicAdd(counts + site, __popc(active)) : 0;
    base = __shfl_sync(0xffffffff, base, 0);
    if (take)
        ids[site * batch + base + __popc(active & ((1u << lane) - 1))] = row;
}

template <int Columns, int Rows = 4, int Panel = 8>
__global__ void project(const double* __restrict__ hidden, const double* __restrict__ weight,
                        const double* __restrict__ bias, double* __restrict__ output,
                        const int* ids, const int* counts, int batch, int features, int sites,
                        int order, int columns) {
    // Short batches expose parallelism across orbital panels as well as sites.
    constexpr int height = 16 * Rows, tile = Panel * Columns, loads = (height + Panel - 1) / Panel;
    constexpr bool split = Rows == 1;
    const int width = split ? columns : tile, offset = split ? blockIdx.z * tile : 0;
    const int site = blockIdx.y, start = blockIdx.x * height;
    const int count = counts[site];
    if (start >= count)
        return;
    const int tid = threadIdx.x, ii = tid / Panel, jj = tid % Panel;
    const int* list = ids + site * batch + start;
    const bool tail = start + height > count;
    int rows[Rows], cols[Columns], input[loads], weights[Columns];
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const int i = ii + 16 * r;
        rows[r] = tail && start + i >= count ? -1 : list[i];
    }
#pragma unroll
    for (int c = 0; c < Columns; ++c) {
        const int j = offset + jj + Panel * c;
        cols[c] = (j / order * sites + site) * order + j % order;
        const int k = offset + tid / 16 + Panel * c;
        const int col = split && k >= width ? 0 : (k / order * sites + site) * order + k % order;
        weights[c] = col * features + tid % 16;
    }
#pragma unroll
    for (int l = 0; l < loads; ++l) {
        const int i = tid / 16 + Panel * l;
        if (i < height)
            input[l] = (tail && start + i >= count ? 0 : list[i]) * features + tid % 16;
    }

    constexpr int pad = split ? 1 : 3;
    __shared__ double x[16][height + pad], w[16][tile + pad];
    double total[Rows][Columns] = {};
    for (int k = 0; k < features; k += 16) {
        __syncthreads();
#pragma unroll
        for (int l = 0; l < loads; ++l) {
            const int i = tid / 16 + Panel * l;
            if (i < height)
                x[tid % 16][i] = hidden[input[l] + k];
        }
#pragma unroll
        for (int c = 0; c < Columns; ++c)
            w[tid % 16][tid / 16 + Panel * c] = weight[weights[c] + k];
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 16; ++j) {
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
#pragma unroll
                for (int c = 0; c < Columns; ++c)
                    total[r][c] = __fma_rn(x[j][ii + 16 * r], w[j][jj + Panel * c], total[r][c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < Columns; ++c) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            if (rows[r] >= 0 && (!split || offset + jj + Panel * c < width))
                output[rows[r] * width * sites + cols[c]] = total[r][c] + bias[cols[c]];
        }
    }
}
} // namespace

at::Tensor spatial_linear(const at::Tensor& input, const at::Tensor& weight, const at::Tensor& bias,
                          bool silu) {
    TORCH_CHECK(input.is_cuda() && input.dim() == 2 && weight.dim() == 2 && bias.dim() == 1 &&
                    input.size(1) == weight.size(1) && weight.size(0) == bias.numel(),
                "expected CUDA matrices and a matching spatial bias");
    for (const auto* tensor : {&input, &weight, &bias}) {
        TORCH_CHECK(tensor->device() == input.device() && tensor->is_contiguous() &&
                        !tensor->is_neg() && !tensor->requires_grad() &&
                        tensor->scalar_type() == at::kDouble && tensor->numel() <= INT_MAX,
                    "expected contiguous FP64 inference tensors on one GPU");
    }
    const int64_t batch = input.size(0), features = input.size(1), width = bias.numel();
    TORCH_CHECK(features >= 32 && features <= 128 && width >= 64 && width <= 512 &&
                    batch * width <= INT_MAX,
                "unsupported spatial projection shape");
    c10::cuda::CUDAGuard guard(input.device());
    auto output = at::empty({batch, width}, input.options());
    if (!batch)
        return output;
    auto stream = at::cuda::getCurrentCUDAStream();
    const auto* x = input.const_data_ptr<double>();
    const auto* w = weight.const_data_ptr<double>();
    const auto* b = bias.const_data_ptr<double>();
    if (silu) {
        dense<32, 64, 8, true><<<dim3((batch + 31) / 32, (width + 63) / 64), threads, 0, stream>>>(
            x, w, b, output.data_ptr<double>(), batch, width, features);
    } else {
        dense<64, 32, 16, false><<<dim3((batch + 63) / 64, (width + 31) / 32), threads, 0, stream>>>(
            x, w, b, output.data_ptr<double>(), batch, width, features);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

at::Tensor occupied_projection(const at::Tensor& hidden, const at::Tensor& weight,
                               const at::Tensor& bias, const at::Tensor& occupation, int64_t order) {
    TORCH_CHECK(hidden.is_cuda() && hidden.dim() == 2 && weight.dim() == 2 && bias.dim() == 1 &&
                    occupation.dim() == 2 && hidden.size(0) == occupation.size(0) &&
                    hidden.size(1) == weight.size(1) && bias.numel() == weight.size(0),
                "expected CUDA matrices, matching projection bias and occupations");
    for (const auto* tensor : {&hidden, &weight, &bias, &occupation}) {
        TORCH_CHECK(tensor->device() == hidden.device() && tensor->is_contiguous() &&
                        tensor->numel() <= INT_MAX && !tensor->is_neg() && !tensor->requires_grad() &&
                        tensor->scalar_type() == (tensor == &occupation ? at::kLong : at::kDouble),
                    "expected contiguous FP64 inference tensors and int64 occupations on one GPU");
    }
    const int64_t batch = hidden.size(0), features = hidden.size(1), sites = occupation.size(1);
    TORCH_CHECK(sites > 0 && sites <= 65535 && features > 0 && features % 16 == 0 &&
                    bias.numel() % sites == 0 && batch * bias.numel() <= INT_MAX,
                "invalid site count, feature width or projection size");
    const int width = bias.numel() / sites;
    TORCH_CHECK(width >= 8 && width <= 64 && order > 0 && width % order == 0,
                "unsupported number of orbital columns per site");

    c10::cuda::CUDAGuard guard(hidden.device());
    auto output = at::zeros({batch, bias.numel()}, hidden.options());
    if (!batch)
        return output;
    auto ids = at::empty({sites, batch}, hidden.options().dtype(at::kInt));
    auto counts = at::zeros({sites}, ids.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    select_rows<<<dim3((batch + threads - 1) / threads, sites), threads, 0, stream>>>(
        occupation.const_data_ptr<int64_t>(), ids.data_ptr<int>(), counts.data_ptr<int>(), batch,
        sites);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    auto launch = [&](auto cols, auto panel) {
        constexpr int n = decltype(cols)::value, p = decltype(panel)::value, r = n == 1 ? 1 : 4;
        const dim3 grid((batch + 16 * r - 1) / (16 * r), sites, (width + p * n - 1) / (p * n));
        project<n, r, p><<<grid, 16 * p, 0, stream>>>(
            hidden.const_data_ptr<double>(), weight.const_data_ptr<double>(),
            bias.const_data_ptr<double>(), output.data_ptr<double>(), ids.const_data_ptr<int>(),
            counts.const_data_ptr<int>(), batch, features, sites, order, width);
    };
    const auto* props = at::cuda::getCurrentDeviceProperties();
    const auto one = std::integral_constant<int, 1>{};
    const auto eight = std::integral_constant<int, 8>{};
    if (width < 16 || width % 8 || (batch < 2048 && props->major == 8 && props->minor == 9)) {
        if (width == 9 || width == 10)
            launch(one, std::integral_constant<int, 10>{});
        else if (width == 11 || width == 12)
            launch(one, std::integral_constant<int, 12>{});
        else if (width == 13 || width == 14)
            launch(one, std::integral_constant<int, 14>{});
        else
            launch(one, eight);
    } else {
        switch (width / 8) {
        case 2: launch(std::integral_constant<int, 2>{}, eight); break;
        case 3: launch(std::integral_constant<int, 3>{}, eight); break;
        case 4: launch(std::integral_constant<int, 4>{}, eight); break;
        case 5: launch(std::integral_constant<int, 5>{}, eight); break;
        case 6: launch(std::integral_constant<int, 6>{}, eight); break;
        case 7: launch(std::integral_constant<int, 7>{}, eight); break;
        case 8: launch(eight, eight); break;
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
} // namespace nqs_torch
