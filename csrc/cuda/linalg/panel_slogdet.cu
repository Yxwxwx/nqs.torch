#include "batched_lu.h"

#include <ATen/Functions.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cub/block/block_reduce.cuh>
#include <math_constants.h>

#include <cmath>
#include <limits>

namespace nqs_torch {
namespace {

// One block factors a column-major matrix. Only the panel width is specialized.
constexpr int rows = 128;

struct Pivot {
    double magnitude;
    int row;
};

struct BestPivot {
    __device__ Pivot operator()(Pivot a, Pivot b) const {
        return b.magnitude > a.magnitude || (b.magnitude == a.magnitude && b.row < a.row)
            ? b : a;
    }
};

template <int Panel>
__global__ void block_slogdet(double* matrix, double* output, int n) {
    const auto sample = static_cast<int64_t>(blockIdx.x);
    const int row = threadIdx.x;
    double* a = matrix + sample * n * n;
    using Reduce = cub::BlockReduce<Pivot, rows>;
    using Sum = cub::BlockReduce<double, rows>;
    __shared__ typename Reduce::TempStorage pivot_buffer;
    __shared__ typename Sum::TempStorage sum_buffer;
    __shared__ double panel[Panel][rows], upper[Panel][rows], diagonal[rows];
    __shared__ int pivots[Panel], parity, failed;
    __shared__ double reciprocal;
    __shared__ Pivot warp_best[rows / 32];
    __shared__ unsigned live[rows / 32];

    bool active = row < n;
    bool bad = false;
    if (active) {
        for (int c = 0; c < n; ++c)
            bad |= !isfinite(a[c * n + row]);
    }
    if (__syncthreads_or(bad)) {
        if (row == 0) {
            output[2 * sample] = CUDART_NAN;
            output[2 * sample + 1] = 0.0;
        }
        return;
    }

    const unsigned lanes = __ballot_sync(0xffffffffu, active);
    if ((row & 31) == 0)
        live[row / 32] = lanes;
    if (row == 0)
        parity = 0;
    __syncthreads();

    for (int start = 0; start < n; start += Panel) {
        const int width = min(Panel, n - start);
        #pragma unroll
        for (int col = 0; col < Panel; ++col)
            panel[col][row] = active && col < width ? a[(start + col) * n + row] : 0.0;
        __syncthreads();

        for (int k = 0; k < width; ++k) {
            const double value = panel[k][row];
            const double magnitude = !active ? -1.0 : (isfinite(value) ? fabs(value) : CUDART_INF);
            Pivot best{magnitude, row};
            // The wider panel benefits from warp-local pivot selection.
            if constexpr (Panel == 16) {
                double largest = magnitude;
                #pragma unroll
                for (int offset = 16; offset; offset >>= 1)
                    largest = fmax(largest, __shfl_xor_sync(0xffffffffu, largest, offset));
                const unsigned winners = __ballot_sync(0xffffffffu, magnitude == largest);
                if ((row & 31) == 0)
                    warp_best[row / 32] = Pivot{largest, row + __ffs(winners) - 1};
                __syncthreads();
                if (row == 0) {
                    best = warp_best[0];
                    #pragma unroll
                    for (int i = 1; i < rows / 32; ++i)
                        best = BestPivot{}(best, warp_best[i]);
                }
            } else {
                best = Reduce(pivot_buffer).Reduce(best, BestPivot{});
            }
            if (row == 0) {
                failed = best.magnitude == 0.0 ? 1 : (!isfinite(best.magnitude) ? 2 : 0);
                if (!failed) {
                    const int pivot = best.row;
                    pivots[k] = pivot;
                    const double d = panel[k][pivot];
                    diagonal[start + k] = d;
                    // One reciprocal per pivot, with exact division for extreme exponents.
                    reciprocal = fabs(d) >= 0x1p-970 && fabs(d) <= 0x1p970 ? __drcp_rn(d) : 0.0;
                    const int warp = pivot / 32;
                    const unsigned bit = 1u << (pivot & 31);
                    unsigned before = __popc(live[warp] & (bit - 1));
                    #pragma unroll
                    for (int w = 0; w < rows / 32; ++w) {
                        if (w < warp)
                            before += __popc(live[w]);
                    }
                    parity ^= (before & 1u) ^ signbit(d);
                    live[warp] ^= bit;
                }
            }
            __syncthreads();
            if (failed) {
                if (row == 0) {
                    output[2 * sample] = failed == 1 ? -CUDART_INF : CUDART_NAN;
                    output[2 * sample + 1] = 0.0;
                }
                return;
            }
            const int pivot = pivots[k];
            const double d = diagonal[start + k];
            active &= row != pivot;
            const double inverse = reciprocal;
            const double scale = active ? (inverse != 0.0 ? value * inverse : value / d) : 0.0;
            // Keep the multipliers on chip for the triangular solve and the update.
            panel[k][row] = scale;
            if (active) {
                for (int col = k + 1; col < width; ++col)
                    panel[col][row] = fma(-scale, panel[col][pivot], panel[col][row]);
            }
            __syncthreads();
        }

        if (start + width < n) {
            const int first = start + width;
            // Each thread solves a different trailing column for its pivot rows.
            if (row >= first && row < n) {
                double u[Panel];
                #pragma unroll
                for (int k = 0; k < Panel; ++k) {
                    const int pivot = pivots[k];
                    double value = a[row * n + pivot];
                    #pragma unroll
                    for (int j = 0; j < k; ++j)
                        value = fma(-panel[j][pivot], u[j], value);
                    u[k] = value;
                    upper[k][row] = value;
                }
            }
            __syncthreads();
            // Each active row takes its multipliers into registers across all columns.
            if (active) {
                double factors[Panel];
                #pragma unroll
                for (int k = 0; k < Panel; ++k)
                    factors[k] = panel[k][row];
                // Interleave four independent chains of FP64 updates.
                int col = first;
                for (; col + 3 < n; col += 4) {
                    double values[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        values[i] = a[(col + i) * n + row];
                    #pragma unroll
                    for (int k = 0; k < Panel; ++k) {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            values[i] = fma(-factors[k], upper[k][col + i], values[i]);
                    }
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        a[(col + i) * n + row] = values[i];
                }
                for (; col < n; ++col) {
                    double value = a[col * n + row];
                    #pragma unroll
                    for (int k = 0; k < Panel; ++k)
                        value = fma(-factors[k], upper[k][col], value);
                    a[col * n + row] = value;
                }
            }
            __syncthreads();
        }
    }

    const double logabs = Sum(sum_buffer).Sum(row < n ? log(fabs(diagonal[row])) : 0.0);
    if (row == 0) {
        output[2 * sample] = logabs;
        output[2 * sample + 1] = parity ? -1.0 : 1.0;
    }
}

} // namespace

at::Tensor panel_slogdet(const at::Tensor& matrix) {
    const int64_t width = matrix_order(matrix);
    TORCH_CHECK(matrix.scalar_type() == at::kDouble && width >= 65 && width <= rows,
                "panel_slogdet requires real FP64 matrices of order 65 through 128");
    const int64_t count = matrix.numel() / (width * width);
    TORCH_CHECK(count <= std::numeric_limits<int>::max(), "panel_slogdet batch is too large");
    const c10::cuda::CUDAGuard guard(matrix.device());
    auto shape = matrix.sizes().slice(0, matrix.dim() - 2).vec();
    shape.push_back(2);
    auto result = at::empty(shape, matrix.options());
    if (count == 0)
        return result;
    const auto stream = at::cuda::getCurrentCUDAStream();
    auto scratch = matrix.transpose(-2, -1).clone(at::MemoryFormat::Contiguous);
    auto* input = scratch.data_ptr<double>();
    auto* output = result.data_ptr<double>();
    if (width < 96)
        block_slogdet<8><<<count, rows, 0, stream>>>(input, output, width);
    else
        block_slogdet<16><<<count, rows, 0, stream>>>(input, output, width);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return result;
}

} // namespace nqs_torch
