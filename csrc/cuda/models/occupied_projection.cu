// FP64 output layer restricted to occupied spatial rows. No dense gather of hidden vectors.
#include "occupied_projection.h"

#include <ATen/Functions.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <climits>
#include <type_traits>

namespace nqs_torch {
namespace {
constexpr int threads = 128;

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

template <int Columns>
__global__ void project(const double* __restrict__ hidden, const double* __restrict__ weight,
                        const double* __restrict__ bias, double* __restrict__ output,
                        const int* ids, const int* counts, int batch, int features, int sites,
                        int order) {
    // One block owns 64 active rows for one site across all orbital sets.
    constexpr int width = 8 * Columns;
    const int site = blockIdx.y, start = blockIdx.x * 64;
    const int count = counts[site];
    if (start >= count)
        return;
    const int tid = threadIdx.x, ii = tid / 8, jj = tid % 8;
    const int* list = ids + site * batch + start;
    const bool tail = start + 64 > count;
    int rows[4], cols[Columns], input[8], weights[Columns];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int i = ii + 16 * r;
        rows[r] = tail && start + i >= count ? -1 : list[i];
    }
#pragma unroll
    for (int c = 0; c < Columns; ++c) {
        const int j = jj + 8 * c;
        cols[c] = (j / order * sites + site) * order + j % order;
        const int k = tid / 16 + 8 * c;
        weights[c] = ((k / order * sites + site) * order + k % order) * features + tid % 16;
    }
#pragma unroll
    for (int l = 0; l < 8; ++l) {
        const int i = tid / 16 + 8 * l;
        input[l] = (tail && start + i >= count ? 0 : list[i]) * features + tid % 16;
    }

    __shared__ double x[16][64 + 2], w[16][width + 2];
    double total[4][Columns] = {};
    for (int k = 0; k < features; k += 16) {
        __syncthreads();
#pragma unroll
        for (int l = 0; l < 8; ++l)
            x[tid % 16][tid / 16 + 8 * l] = hidden[input[l] + k];
#pragma unroll
        for (int c = 0; c < Columns; ++c)
            w[tid % 16][tid / 16 + 8 * c] = weight[weights[c] + k];
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 16; ++j) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
#pragma unroll
                for (int c = 0; c < Columns; ++c)
                    total[r][c] = __fma_rn(x[j][ii + 16 * r], w[j][jj + 8 * c], total[r][c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < Columns; ++c) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (rows[r] >= 0)
                output[rows[r] * width * sites + cols[c]] = total[r][c] + bias[cols[c]];
        }
    }
}
} // namespace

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
    TORCH_CHECK(width >= 16 && width <= 64 && width % 8 == 0 && order > 0 && width % order == 0,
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
    auto launch = [&](auto columns) {
        project<decltype(columns)::value><<<dim3((batch + 63) / 64, sites), threads, 0, stream>>>(
            hidden.const_data_ptr<double>(), weight.const_data_ptr<double>(),
            bias.const_data_ptr<double>(), output.data_ptr<double>(), ids.const_data_ptr<int>(),
            counts.const_data_ptr<int>(), batch, features, sites, order);
    };
    switch (width / 8) {
    case 2: launch(std::integral_constant<int, 2>{}); break;
    case 3: launch(std::integral_constant<int, 3>{}); break;
    case 4: launch(std::integral_constant<int, 4>{}); break;
    case 5: launch(std::integral_constant<int, 5>{}); break;
    case 6: launch(std::integral_constant<int, 6>{}); break;
    case 7: launch(std::integral_constant<int, 7>{}); break;
    case 8: launch(std::integral_constant<int, 8>{}); break;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
} // namespace nqs_torch
