// FP64 causal attention on a materialized tree, one warp per query and head.
#include <ATen/core/Tensor.h>
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <climits>
#include <cmath>
#include <cstdint>

#ifndef NQS_SIMT_NAMESPACE
#define NQS_SIMT_NAMESPACE nqs_torch_simt
#endif

namespace {
constexpr unsigned mask = 0xffffffff;

__global__ void attend(const double2* __restrict__ qkv, const int* __restrict__ links,
                       const int* __restrict__ positions, double2* out, int queries, int nodes,
                       int width, int length, int entries) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= queries)
        return;
    const int lane = threadIdx.x % 32, half = lane / 16, col = lane % 16;
    const int h = blockIdx.y * 16 + col, pos = positions[row];
    const bool valid = static_cast<unsigned>(pos) < entries;
    const int depth = valid ? pos % length : -1;
    const int parent = lane <= depth ? links[pos - depth + lane] : 0;
    if (!valid || __any_sync(mask, static_cast<unsigned>(parent) >= nodes)) {
        if (!half)
            out[row * width + h] = {NAN, NAN};
        return;
    }
    const int node = queries == nodes ? row : __shfl_sync(mask, parent, depth);
    double2 q = qkv[node * 3 * width + h];
    q.x *= 0x1.6a09e667f3bcdp-3; // 1 / sqrt(32)
    q.y *= 0x1.6a09e667f3bcdp-3;

    // Match the two adjacent FP64 coordinates per lane in the Triton reduction.
    double score = -INFINITY;
#pragma unroll
    for (int t = 0; t < 32; t += 2) {
        if (t <= depth) {
            const int id = __shfl_sync(mask, parent, t + half);
            const double2 k = qkv[(id * 3 + 1) * width + h];
            double dot = __fma_rn(q.x, k.x, __dmul_rn(q.y, k.y));
#pragma unroll
            for (int j = 8; j; j /= 2)
                dot += __shfl_xor_sync(mask, dot, j);
            if (col == t / 2 && t + half <= depth)
                score = dot;
        }
    }
    double peak = score;
#pragma unroll
    for (int j = 16; j; j /= 2)
        peak = fmax(peak, __shfl_xor_sync(mask, peak, j));
    const double prob = exp(score - peak);
    double sum = prob;
#pragma unroll
    for (int j = 1; j < 32; j *= 2)
        sum += __shfl_xor_sync(mask, sum, j);
    const double inv = __ddiv_rn(1., sum);
    double weight = __dmul_rn(prob, inv);
    weight = __fma_rn(__fma_rn(-weight, sum, prob), inv, weight);

    // Reduce even and odd positions independently, then combine the two halves.
    double2 accum[8] = {};
#pragma unroll
    for (int t = 0; t < 32; t += 4) {
        if (t <= depth) {
            const int a = __shfl_sync(mask, parent, t + half);
            const int b = __shfl_sync(mask, parent, t + half + 2);
            const double2 va = t + half <= depth ? qkv[(3 * a + 2) * width + h] : double2{};
            const double2 vb = t + half + 2 <= depth ? qkv[(3 * b + 2) * width + h] : double2{};
            const double wa = __shfl_sync(mask, weight, t / 2 + 16 * half);
            const double wb = __shfl_sync(mask, weight, t / 2 + 16 * half + 1);
            accum[t / 4] = {__fma_rn(wa, va.x, __dmul_rn(wb, vb.x)),
                            __fma_rn(wa, va.y, __dmul_rn(wb, vb.y))};
        }
    }
#pragma unroll
    for (int j = 1; j < 8; j *= 2) {
#pragma unroll
        for (int i = 0; i < 8; i += 2 * j) {
            accum[i].x += accum[i + j].x;
            accum[i].y += accum[i + j].y;
        }
    }
    double2 y = accum[0];
    y.x += __shfl_xor_sync(mask, y.x, 16);
    y.y += __shfl_xor_sync(mask, y.y, 16);
    if (!half)
        out[row * width + h] = y;
}

at::Tensor tree_attention(const at::Tensor& qkv, const at::Tensor& links,
                          const at::Tensor& positions) {
    TORCH_CHECK(qkv.is_cuda() && qkv.dim() == 5 && qkv.size(1) == 1 && qkv.size(2) == 3 &&
                    qkv.size(3) > 0 && qkv.size(3) <= 65535 && qkv.size(4) == 32 &&
                    qkv.scalar_type() == at::kDouble &&
                    reinterpret_cast<uintptr_t>(qkv.data_ptr()) % alignof(double2) == 0,
                "expected aligned CUDA FP64 [nodes, 1, 3, heads, 32]");
    TORCH_CHECK(links.dim() == 2 && links.size(1) > 0 && links.size(1) <= 32 &&
                    links.scalar_type() == at::kInt && positions.dim() == 1 &&
                    positions.numel() <= qkv.size(0) && positions.scalar_type() == at::kInt,
                "expected int32 paths and query positions");
    for (auto* x : {&qkv, &links, &positions})
        TORCH_CHECK(x->device() == qkv.device() && x->is_contiguous() && !x->requires_grad() &&
                        !x->is_neg() && x->numel() <= INT_MAX,
                    "expected contiguous materialized inference inputs on the same CUDA device");
    const c10::cuda::CUDAGuard guard(qkv.device());
    const int n = positions.numel(), heads = qkv.size(3);
    auto out = at::empty({n, heads, 1, 32}, qkv.options());
    if (n) {
        attend<<<dim3((n + 1) / 2, heads), 64, 0, c10::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const double2*>(qkv.data_ptr<double>()), links.data_ptr<int>(),
            positions.data_ptr<int>(), reinterpret_cast<double2*>(out.data_ptr<double>()),
            n, qkv.size(0), heads * 16, links.size(1), links.numel());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}
} // namespace

TORCH_LIBRARY_FRAGMENT(NQS_SIMT_NAMESPACE, ops) {
    ops.def("tree_attention(Tensor qkv, Tensor links, Tensor positions) -> Tensor");
}
TORCH_LIBRARY_IMPL(NQS_SIMT_NAMESPACE, CUDA, ops) {
    ops.impl("tree_attention", TORCH_FN(tree_attention));
}
