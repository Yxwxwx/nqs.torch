#pragma once

#include <c10/util/complex.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <array>
#include <cstdint>
#include <utility>

namespace nqs_torch {
namespace {

template <int Width>
__device__ __forceinline__ int pivot_lane(unsigned sync, int offset, bool live, double value) {
#if __CUDA_ARCH__ == 890
    // Reduce the high word first. Only ties need the rest of the significand.
    unsigned hi = live ? (__double2hiint(value) & 0x7fffffffu) + 1u : 0;
    unsigned peak = __reduce_max_sync(sync, hi);
    unsigned best = __ballot_sync(sync, hi == peak) & sync;
    if (__popc(best) > 1) {
        unsigned lo = hi == peak ? unsigned(__double2loint(value)) : 0;
        unsigned low = __reduce_max_sync(sync, lo);
        best = __ballot_sync(sync, hi == peak && lo == low) & sync;
    }
    return __ffs(best) - 1 - offset;
#else
    double t = live ? fabs(value) : -1.;
    double z = t;
#pragma unroll
    for (int k = Width / 2; k > 0; k /= 2)
        z = fmax(z, __shfl_xor_sync(sync, z, k, Width));
    return max(0, __ffs((__ballot_sync(sync, z == t) & sync) >> offset) - 1);
#endif
}

// Keep one row per lane. Eliminate in place and count pivot inversions without moving rows.
using Complex = c10::complex<double>;
struct SpinTile {
    const double* orbitals;
    const int64_t* modes;
    const int64_t* source;
    double* logs;
    int64_t rows;
    int sets, sites, terms;
};

template <int N, bool Indexed = false>
__global__ void small_complex_lu(const Complex* input, Complex* output, int count, SpinTile tile) {
    constexpr int width = N <= 4 ? 4 : N <= 8 ? 8 : 16;
    int lane = threadIdx.x % width, offset = threadIdx.x - lane;
    int matrix = blockIdx.x * (32 / width) + threadIdx.x / width;
    if (matrix >= count)
        return;
    unsigned sync = ((1u << width) - 1u) << offset;
    double2 v[N];
    bool bad = false;
    int row = 0;
    int64_t orbital = 0;
    if constexpr (Indexed) {
        const int set = matrix / tile.terms;
        row = set / tile.sets;
        const int64_t source = tile.source[row];
        bad = source < 0 || source >= tile.rows;
        if (!bad)
            orbital = (source * tile.sets + set % tile.sets) * tile.sites;
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        Complex z{};
        if constexpr (Indexed) {
            const int64_t mode = tile.modes[int64_t(row) * N + i];
            bad |= mode < 0 || mode >= 2 * tile.sites;
            if (lane < N && !bad) {
                const double a = tile.orbitals[(orbital + mode / 2) * N + lane];
                z = input[(int64_t(matrix % tile.terms) * 2 + (mode & 1)) * N + lane] * a;
            }
        } else if (lane < N) {
            z = input[(int64_t(matrix) * N + i) * N + lane];
        }
        v[i] = {z.real(), z.imag()};
        bad |= !isfinite(v[i].x) || !isfinite(v[i].y);
    }
    unsigned active = (1u << N) - 1;
    int parity = 0;
    double2 diag = {1., 0.};
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const bool live = active & (1u << lane);
        double a = live ? v[i].x : 0., b = live ? v[i].y : 0.;
        bad |= !isfinite(a) || !isfinite(b);
        // Max-component pivoting bounds both parts without squaring large or tiny entries.
        const int p = pivot_lane<width>(sync, offset, live, fmax(fabs(a), fabs(b)));
        parity ^= __popc(active & ((1u << p) - 1));
        active ^= 1u << p;
        if (lane == p)
            diag = v[i];
        if (i == N - 1)
            break;
        double dx = __shfl_sync(sync, a, p, width), dy = __shfl_sync(sync, b, p, width);
        double scale = fmax(fabs(dx), fabs(dy));
        unsigned exponent = __double2hiint(scale) >> 20;
        // Scale extreme pivots before taking a squared norm and its reciprocal.
        if (exponent - (1023u - 460u) > 920u) {
            if (scale == 0.) {
                dx = 1.;
            } else {
                a /= scale;
                b /= scale;
                dx /= scale;
                dy /= scale;
            }
        }
        const double r = 1. / (dx * dx + dy * dy);
        dx *= r;
        dy *= r;
        const double fx = a * dx + b * dy, fy = b * dx - a * dy;
#pragma unroll
        for (int k = i + 1; k < N; ++k) {
            double u = __shfl_sync(sync, v[k].x, p, width);
            double w = __shfl_sync(sync, v[k].y, p, width);
            v[k].x = (v[k].x - fx * u) + fy * w;
            v[k].y = (v[k].y - fy * u) - fx * w;
        }
    }
    double s = fmax(fabs(diag.x), fabs(diag.y));
    bool zero = __any_sync(sync, s == 0.);
    double a = diag.x / s, b = diag.y / s;
    double norm2 = a * a + b * b;
    double logs = log(s) + .5 * log(norm2);
    double inv = rsqrt(norm2);
    a *= inv;
    b *= inv;
#pragma unroll
    for (int k = width / 2; k > 0; k /= 2) {
        logs += __shfl_down_sync(sync, logs, k, width);
        double u = __shfl_down_sync(sync, a, k, width);
        double w = __shfl_down_sync(sync, b, k, width);
        double real = a * u - b * w;
        b = b * u + a * w;
        a = real;
    }
    bool invalid = __any_sync(sync, bad);
    if (lane == 0) {
        double logabs = invalid ? CUDART_NAN : zero ? -CUDART_INF : logs;
        Complex phase = invalid || zero ? Complex{} : Complex(a, b) * (parity & 1 ? -1. : 1.);
        if constexpr (Indexed) {
            tile.logs[matrix] = logabs;
            output[matrix] = phase;
        } else {
            output[2 * matrix] = Complex(logabs, 0.);
            output[2 * matrix + 1] = phase;
        }
    }
}

template <int N>
void launch_complex(const Complex* a, Complex* out, int count, cudaStream_t stream) {
    constexpr int batch = N <= 4 ? 8 : N <= 8 ? 4 : 2;
    small_complex_lu<N><<<(count + batch - 1) / batch, 32, 0, stream>>>(a, out, count, SpinTile{});
}

template <std::size_t... I>
constexpr auto complex_launchers(std::index_sequence<I...>) {
    return std::array{&launch_complex<3 + I>...};
}
constexpr auto small_lu = complex_launchers(std::make_index_sequence<14>{});

} // namespace
} // namespace nqs_torch
