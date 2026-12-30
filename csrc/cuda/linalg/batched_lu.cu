// Batched partial-pivot LU and warp-cooperative signed log determinants.
#include "batched_lu.h"
#include "subwarp_lu.h"

#include <ATen/Functions.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <math_constants.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

namespace nqs_torch {
namespace {

template <int N, typename Input, typename Compute>
__global__ void warp_slogdet_kernel(const Input* matrices, Compute* logs, int count) {
    // Match the FP64 reciprocal and exponent guard used by the elimination below.
    static_assert(std::is_same_v<Compute, double>);
    constexpr unsigned full = 0xffffffffu;
    const int matrix = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (matrix >= count)
        return;
    const Input* a = matrices + static_cast<int64_t>(matrix) * N * N;
    // Unroll the columns so both rows stay in registers for the life of the warp.
    Compute lower[N], upper[N];
    bool bad = false;
#pragma unroll
    for (int j = 0; j < N; ++j) {
        lower[j] = static_cast<Compute>(a[j * N + lane]);
        upper[j] = lane + 32 < N ? static_cast<Compute>(a[j * N + lane + 32]) : Compute{};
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
    Compute diag_low = 1.0, diag_high = 1.0;
    int parity = 0;
#pragma unroll
    for (int k = 0; k < N; ++k) {
        const Compute low = active_low ? fabs(lower[k]) : -1.0;
        const Compute high = active_high ? fabs(upper[k]) : -1.0;
        const bool overflow = __any_sync(full, !isfinite(low) || !isfinite(high));
        Compute top = fmax(low, high);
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
        const Compute d = __shfl_sync(full, upper_wins ? upper[k] : lower[k], pivot);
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
        const Compute inv = normal ? __drcp_rn(d) : 0.0;
        const Compute lo_scale = normal ? lower[k] * inv : lower[k] / d;
        const Compute hi_scale = normal ? upper[k] * inv : upper[k] / d;
#pragma unroll
        for (int j = k + 1; j < N; ++j) {
            const Compute v = __shfl_sync(full, upper_wins ? upper[j] : lower[j], pivot);
            if (active_low)
                lower[j] = fma(-lo_scale, v, lower[j]);
            if (active_high)
                upper[j] = fma(-hi_scale, v, upper[j]);
        }
    }
    Compute total = log(fabs(diag_low)) + log(fabs(diag_high));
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

template <int N, typename Input, typename Compute>
void launch_warp_slogdet(const Input* a, Compute* out, int count, cudaStream_t stream) {
    warp_slogdet_kernel<N, Input, Compute><<<(count + 1) / 2, 64, 0, stream>>>(a, out, count);
}

template <typename Input, typename Compute, std::size_t... I>
constexpr auto warp_launchers(std::index_sequence<I...>) {
    return std::array{&launch_warp_slogdet<warp_min_order + I, Input, Compute>...};
}

// A compile-time order lets the compiler assign the matrix columns to registers.
constexpr auto warp_launch =
    warp_launchers<double, double>(std::make_index_sequence<warp_max_order - warp_min_order + 1>{});

template <typename Scalar> __device__ Scalar broadcast(Scalar value, int lane) {
    return {__shfl_sync(0xffffffffu, value.real(), lane),
            __shfl_sync(0xffffffffu, value.imag(), lane)};
}

template <typename Input, typename Scalar>
__global__ void complex_slogdet(const Input* input, Scalar* output, int order) {
    using Real = typename Scalar::value_type;
    // Two rows per lane when order exceeds 32. Dynamic shared memory avoids
    // instantiating complex LU at every order and spilling the full rows.
    extern __shared__ __align__(16) unsigned char storage[];
    auto* data = reinterpret_cast<Scalar*>(storage);
    constexpr unsigned full = 0xffffffffu;
    const int lane = threadIdx.x;
    const int second = lane + 32;
    const auto offset = static_cast<int64_t>(blockIdx.x) * order * order;
    bool bad = false;
    for (int at = lane; at < order * order; at += 32) {
        const Scalar value(input[offset + at]);
        data[at] = value;
        bad |= !isfinite(value.real()) || !isfinite(value.imag());
    }
    __syncwarp(full);
    if (__any_sync(full, bad)) {
        if (lane == 0) {
            output[2 * blockIdx.x] = Scalar(CUDART_NAN, 0.0);
            output[2 * blockIdx.x + 1] = Scalar{};
        }
        return;
    }

    uint64_t live = ~uint64_t(0) >> (64 - order);
    bool low_live = lane < order, high_live = second < order;
    Real logs = 0;
    Scalar phase(1.0, 0.0);
    int parity = 0;
    for (int k = 0; k < order; ++k) {
        const Scalar low = low_live ? data[k * order + lane] : Scalar{};
        const Scalar high = high_live ? data[k * order + second] : Scalar{};
        const Real low_abs = low_live ? hypot(low.real(), low.imag()) : Real{-1};
        const Real high_abs = high_live ? hypot(high.real(), high.imag()) : Real{-1};
        const bool overflow =
            __any_sync(full, !isfinite(low.real()) || !isfinite(low.imag()) ||
                                 !isfinite(high.real()) || !isfinite(high.imag()));
        Real top = fmax(low_abs, high_abs);
        for (int delta = 16; delta; delta >>= 1)
            top = fmax(top, __shfl_xor_sync(full, top, delta));
        if (top == 0.0 || overflow) {
            if (lane == 0) {
                output[2 * blockIdx.x] = Scalar(overflow ? CUDART_NAN : -CUDART_INF, 0.0);
                output[2 * blockIdx.x + 1] = Scalar{};
            }
            return;
        }
        const unsigned lo = __ballot_sync(full, low_live && low_abs == top);
        const unsigned hi = __ballot_sync(full, high_live && high_abs == top);
        const bool upper_wins = lo == 0;
        const int pivot_lane = __ffs(upper_wins ? hi : lo) - 1;
        const int pivot_row = pivot_lane + (upper_wins ? 32 : 0);
        const Scalar d = broadcast(upper_wins ? high : low, pivot_lane);
        const uint64_t winner = uint64_t(1) << pivot_row;
        parity ^= __popcll(live & (winner - 1)) & 1;
        live ^= winner;
        const Real scale = fmax(fabs(d.real()), fabs(d.imag()));
        const Scalar scaled(d.real() / scale, d.imag() / scale);
        const Real norm2 = scaled.real() * scaled.real() + scaled.imag() * scaled.imag();
        if (lane == pivot_lane) {
            low_live &= upper_wins;
            high_live &= !upper_wins;
            logs += log(scale) + Real{0.5} * log(norm2);
            const Real norm = sqrt(norm2);
            phase *= Scalar(scaled.real() / norm, scaled.imag() / norm);
        }
        const Scalar inverse(scaled.real() / norm2, -scaled.imag() / norm2);
        const Scalar lo_factor =
            low_live ? Scalar(low.real() / scale, low.imag() / scale) * inverse : Scalar{};
        const Scalar hi_factor =
            high_live ? Scalar(high.real() / scale, high.imag() / scale) * inverse : Scalar{};
        for (int j = k + 1; j < order; ++j) {
            const Scalar entry = lane == pivot_lane ? data[j * order + pivot_row] : Scalar{};
            const Scalar v = broadcast(entry, pivot_lane);
            if (low_live)
                data[j * order + lane] -= lo_factor * v;
            if (high_live)
                data[j * order + second] -= hi_factor * v;
        }
    }
    for (int delta = 16; delta; delta >>= 1) {
        logs += __shfl_down_sync(full, logs, delta);
        phase *= Scalar(__shfl_down_sync(full, phase.real(), delta),
                        __shfl_down_sync(full, phase.imag(), delta));
    }
    if (lane == 0) {
        output[2 * blockIdx.x] = Scalar(logs, 0.0);
        output[2 * blockIdx.x + 1] = parity ? -phase : phase;
    }
}

} // namespace

at::Tensor warp_slogdet(const at::Tensor& matrix) {
    const auto width = matrix_order(matrix);
    const bool complex = matrix.is_complex();
    TORCH_CHECK(width >= (complex ? 1 : warp_min_order) && width <= warp_max_order,
                "warp_slogdet requires matrix order 33 through 64 for float64 or 1 through 64 for "
                "complex128");
    const auto count = matrix.numel() / (width * width);
    TORCH_CHECK(count <= std::numeric_limits<int>::max() / 2, "warp_slogdet batch is too large");
    const c10::cuda::CUDAGuard guard(matrix.device());
    auto shape = matrix.sizes().slice(0, matrix.dim() - 2).vec();
    shape.push_back(2);
    auto result = at::empty(shape, matrix.options());
    if (count != 0) {
        const auto stream = at::cuda::getCurrentCUDAStream();
        if (complex) {
            using Scalar = c10::complex<double>;
            const auto* props = at::cuda::getCurrentDeviceProperties();
            if (width >= 3 && width <= 16 && props->major == 8 && props->minor == 9) {
                small_lu[width - 3](matrix.const_data_ptr<Scalar>(), result.data_ptr<Scalar>(),
                                    count, stream);
                C10_CUDA_KERNEL_LAUNCH_CHECK();
                return result;
            }
            const int bytes = width * width * sizeof(Scalar);
            if (bytes > 48 * 1024)
                // A fixed limit prevents concurrent launches from lowering one another's limit.
                C10_CUDA_CHECK(cudaFuncSetAttribute(
                    (complex_slogdet<Scalar, Scalar>), cudaFuncAttributeMaxDynamicSharedMemorySize,
                    warp_max_order * warp_max_order * sizeof(Scalar)));
            complex_slogdet<Scalar, Scalar><<<count, 32, bytes, stream>>>(
                matrix.const_data_ptr<Scalar>(), result.data_ptr<Scalar>(), width);
        } else {
            warp_launch[width - warp_min_order](matrix.const_data_ptr<double>(),
                                                result.data_ptr<double>(), count, stream);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return result;
}

namespace {
// A common pivot order keeps the half-warp and register kernels consistent across tile sizes.
struct PivotProduct {
    double hi = 1., lo = 0.;
    bool bounded = true;

    __device__ __forceinline__ void include(double d) {
        // Up to eleven factors in [2^-76, 2^77) keep the product well inside FP64 range.
        const unsigned exponent = (__double2hiint(d) >> 20) & 2047u;
        bounded &= exponent - (1023u - 76u) <= 152u;
        const double next = __dmul_rn(hi, d);
        lo = __fma_rn(lo, d, __fma_rn(hi, d, -next));
        hi = next;
    }
};

template <int N, bool Indexed>
__global__ void spin_polar(const double* __restrict__ a, const int64_t* s, const double* f,
                           double* sign, double* logs, int m, int terms, const int64_t* source,
                           int sets, int sites, int64_t rows) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int j = x / 16, lane = x % 16, offset = x % 32 - lane;
    unsigned sync = 0xffffu << offset;
    if (j >= m)
        return;
    int matrix = j / terms;
    int64_t row = Indexed ? matrix / sets : matrix;
    int64_t b = Indexed ? source[row] : row;
    bool invalid = Indexed && (b < 0 || b >= rows);
    // One half warp owns a matrix. For shared backbones, gather occupied
    // orbitals directly from the distinct spatial configurations.
    double v[N];
#pragma unroll
    for (int i = 0; i < N; i++) {
        int64_t mode = s[row * N + i];
        if constexpr (Indexed)
            invalid |= mode < 0 || mode >= 2 * sites;
        if (lane < N && !invalid) {
            int64_t index = Indexed ? (b * sets + matrix % sets) * sites + (mode >> 1) : b * N + i;
            v[i] = a[index * N + lane] * f[((int64_t(j) % terms) * 2 + (mode & 1)) * N + lane];
        } else {
            v[i] = 0.;
        }
    }
    unsigned active = (1u << N) - 1;
    int flip = 0;
    double diag = 1.;
#pragma unroll
    for (int i = 0; i < N; i++) {
        invalid |= (active & (1u << lane)) && !isfinite(v[i]);
        int p = pivot_lane<16>(sync, offset, active & (1u << lane), v[i]);
        // Count the still-live rows preceding the pivot instead of swapping data.
        flip ^= __popc(active & ((1u << p) - 1));
        double d = __shfl_sync(sync, v[i], p, 16);
        if (lane == p)
            diag = d;
        active ^= 1u << p;
        double ratio = d == 0 ? 0 : v[i] / d;
#pragma unroll
        for (int k = i + 1; k < N; k++)
            v[k] -= ratio * __shfl_sync(sync, v[k], p, 16);
    }
    flip ^= __popc((__ballot_sync(sync, diag < 0) >> offset) & 65535u);
    bool zero = __any_sync(sync, diag == 0);
    PivotProduct product;
#if __CUDA_ARCH__ == 890
    if constexpr (Indexed && N <= 11) {
#pragma unroll
        for (int k = 0; k < N; ++k)
            product.include(__shfl_sync(sync, diag, k, 16));
    } else
#endif
        product.bounded = false;
    double logd;
    if (product.bounded) {
        logd = log(fabs(product.hi + product.lo));
    } else {
        logd = log(fabs(diag));
#pragma unroll
        for (int k = 8; k > 0; k /= 2)
            logd += __shfl_xor_sync(sync, logd, k, 16);
    }
    if (__any_sync(sync, invalid))
        logd = CUDART_NAN;
    if (lane == 0) {
        sign[j] = zero ? 0. : 1. - 2. * (flip & 1);
        logs[j] = logd;
    }
}

// Stream one row at a time. For small orders the triangular multipliers
// fit in one thread, avoiding both a global gather and inter-lane shuffles.
template <int N>
__global__ void __launch_bounds__(128, (N <= 9 ? 4 : 3)) indexed_row_lu(
    const double* __restrict__ a, const int64_t* modes, const double* factors, double* sign,
    double* logs, int count, int terms, const int64_t* source, int sets, int sites, int64_t rows) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= count)
        return;
    const int matrix = j / terms, row = matrix / sets, set = matrix % sets, term = j % terms;
    const int64_t b = source[row];
    bool invalid = b < 0 || b >= rows;
    int mode_cache[N];
#pragma unroll
    for (int i = 0; i < N; i++) {
        const int64_t mode = modes[int64_t(row) * N + i];
        invalid |= mode < 0 || mode >= 2 * sites;
        mode_cache[i] = int(mode);
    }
    if (invalid) {
        sign[j] = 0.;
        logs[j] = CUDART_NAN;
        return;
    }
    bool negative = false, zero = false;
    // A one-hot pivot keeps nvcc from folding the unrolled select into a local-memory load.
    unsigned pivot[N];
    int order[N];
    double diag[N], ratio[N][N];
#pragma unroll
    for (int k = 0; k < N; k++) {
        order[k] = k;
        diag[k] = 1.;
    }
#pragma unroll
    for (int i = 0; i < N; i++) {
        const int mode = mode_cache[i];
        double v[N];
#pragma unroll
        for (int k = 0; k < N; k++) {
            v[k] = a[((b * sets + set) * sites + (mode >> 1)) * N + k] *
                   factors[(int64_t(term) * 2 + (mode & 1)) * N + k];
        }
        // Apply previous column interchanges before each elimination.
#pragma unroll
        for (int h = 0; h < i; h++) {
            double d = v[h];
#pragma unroll
            for (int k = h + 1; k < N; k++)
                if (pivot[h] & (1u << k))
                    d = v[k];
#pragma unroll
            for (int k = h + 1; k < N; k++)
                v[k] = (pivot[h] & (1u << k) ? v[h] : v[k]) - ratio[h][k] * d;
        }
        // Finite magnitudes have the same bit and numeric order. Free the scarce
        // FP64 comparison slots on Ada without discarding mantissa tie breakers.
#if __CUDA_ARCH__ == 890
        auto magnitude = [](double x) { return __double_as_longlong(fabs(x)); };
#else
        auto magnitude = [](double x) { return fabs(x); };
#endif
        auto peak = magnitude(0.);
#pragma unroll
        for (int k = i; k < N; k++) {
#if __CUDA_ARCH__ != 890
            invalid |= !isfinite(v[k]);
#endif
            peak = max(peak, magnitude(v[k]));
        }
        // Tie breaks and the log reduction follow the original column order.
        int original = N;
#pragma unroll
        for (int k = i; k < N; k++)
            original = min(original, magnitude(v[k]) == peak ? order[k] : N);
        int p = i;
        double d = v[i];
#pragma unroll
        for (int k = i + 1; k < N; k++) {
            if (order[k] == original) {
                d = v[k];
                p = k;
                order[k] = order[i];
            }
        }
#if __CUDA_ARCH__ == 890
        // Absolute bits put every infinity and NaN above the largest finite pivot.
        invalid |= peak >= 0x7ff0000000000000LL;
        negative ^= (__double2hiint(d) < 0) ^ (p != i);
        zero |= peak == 0;
        const double inverse = __drcp_rn(d);
#else
        negative ^= (d < 0) ^ (p != i);
        zero |= d == 0;
#endif
        pivot[i] = 1u << p;
#pragma unroll
        for (int k = 0; k < N; k++)
            if (k == original)
                diag[k] = d;
#pragma unroll
        for (int k = i + 1; k < N; k++) {
            const double x = k == p ? v[i] : v[k];
#if __CUDA_ARCH__ == 890
            // Pivoting gives |x| <= |d|. Keep the quotient and half-ulp test normal.
            if ((__double2hiint(x) & 0x7fffffff) >= ((1023 - 400) << 20) &&
                (__double2hiint(d) & 0x7fffffff) < ((1023 + 401) << 20)) {
                // The nearest quotient is q or one neighbor. Compare |x-q*d| with
                // |d| * ulp(q)/2 by shifting the exponent (see docs/precision.md).
                const double q = __dmul_rn(x, inverse);
                const double rem = __fma_rn(-q, d, x);
                const long long bits = __double_as_longlong(q);
                const long long limit = __double_as_longlong(fabs(d)) +
                                       ((bits & 0x7ff0000000000000LL) - (1076LL << 52));
                const int step = (__double2hiint(rem) ^ __double2hiint(x)) < 0 ? -1 : 1;
                const bool adjust = fabs(rem) > __longlong_as_double(limit);
                ratio[i][k] = __longlong_as_double(bits + (adjust ? step : 0));
                continue;
            }
#endif
            ratio[i][k] = d == 0 ? 0 : x / d;
        }
    }
#if __CUDA_ARCH__ == 890
    PivotProduct product;
#pragma unroll
    for (int k = 0; k < N; ++k)
        product.include(diag[k]);
    if (product.bounded) {
        diag[0] = log(fabs(product.hi + product.lo));
    } else
#endif
    {
#pragma unroll
        for (int k = 0; k < N; k++)
            diag[k] = log(fabs(diag[k]));
#pragma unroll
        for (int stride = 8; stride > 0; stride /= 2) {
#pragma unroll
            for (int k = 0; k < stride && k + stride < N; k++)
                diag[k] += diag[k + stride];
        }
    }
    sign[j] = zero ? 0. : (negative ? -1. : 1.);
    logs[j] = invalid ? CUDART_NAN : diag[0];
}

template <bool Indexed, bool ComplexFactors = false>
std::tuple<at::Tensor, at::Tensor> spin_impl(const at::Tensor& spatial, const at::Tensor& spins,
                                             const at::Tensor& factors, const at::Tensor& source) {
    TORCH_CHECK(spatial.is_cuda() && spatial.device() == spins.device() &&
                    spatial.device() == factors.device() && spatial.scalar_type() == at::kDouble &&
                    factors.scalar_type() == (ComplexFactors ? at::kComplexDouble : at::kDouble) &&
                    !factors.is_conj() && spins.scalar_type() == at::kLong,
                "expected CUDA FP64 spatial rows, matching spin factors and int64 spin bits");
    for (auto t : {&spatial, &spins, &factors})
        TORCH_CHECK(t->is_contiguous() && !t->requires_grad() && !t->is_neg(),
                    "spin_slogdet needs contiguous inference storage");
    TORCH_CHECK(spatial.dim() == (Indexed ? 4 : 3) && spins.dim() == 2 && factors.dim() == 3,
                "invalid spin tensor ranks");
    const auto b = spins.size(0), n = spins.size(1), terms = factors.size(0);
    const auto sets = Indexed ? spatial.size(1) : 1;
    const auto sites = spatial.size(-2);
    const int64_t* indices = nullptr;
    if constexpr (Indexed) {
        TORCH_CHECK(source.dim() == 1 && source.size(0) == b && source.is_contiguous() &&
                        source.device() == spatial.device() && source.scalar_type() == at::kLong &&
                        !source.is_neg() && sites > 0 && sites <= INT_MAX / 2,
                    "expected contiguous int64 sources and a nonempty spatial axis");
        indices = source.const_data_ptr<int64_t>();
    } else {
        TORCH_CHECK(spatial.size(0) == b && sites == n, "expected square spatial rows");
    }
    constexpr int minimum = Indexed && !ComplexFactors ? 2 : 8;
    TORCH_CHECK(n >= minimum && n <= 16 && spatial.size(-1) == n && factors.size(1) == 2 &&
                    factors.size(2) == n && terms > 0 && terms <= INT_MAX && sets > 0 &&
                    sets <= INT_MAX / terms && b <= (INT_MAX / 16) / terms / sets,
                "invalid spin factors, spatial columns or half-warp grid size");
    c10::cuda::CUDAGuard guard(spatial.device());
    auto signs = at::empty({b, sets * terms}, factors.options());
    auto logs = at::empty({b, sets * terms}, spatial.options());
    if (b) {
        const int matrices = b * sets * terms;
        auto launch = [&](auto order) {
            constexpr int N = decltype(order)::value;
            if constexpr (ComplexFactors) {
                constexpr int batch = N <= 8 ? 4 : 2;
                SpinTile tile{spatial.const_data_ptr<double>(), spins.const_data_ptr<int64_t>(),
                              indices, logs.data_ptr<double>(), spatial.size(0),
                              int(sets), int(sites), int(terms)};
                small_complex_lu<N, true>
                    <<<(matrices + batch - 1) / batch, 32, 0, at::cuda::getCurrentCUDAStream()>>>(
                        factors.const_data_ptr<Complex>(), signs.data_ptr<Complex>(), matrices, tile);
                return;
            }
            if constexpr (Indexed && N <= 11) {
                int threads = matrices >= 12288 ? 128 : (N < 8 ? 32 : 0);
                if (matrices >= 3072) {
                    // Distribute partial waves until each Ada SM has three full blocks.
                    const auto* props = at::cuda::getCurrentDeviceProperties();
                    if (props->major == 8 && props->minor == 9 &&
                        (!threads || matrices <= 3 * 128 * props->multiProcessorCount))
                        threads = 32;
                }
                if (threads) {
                    indexed_row_lu<N>
                        <<<(matrices + threads - 1) / threads, threads, 0,
                           at::cuda::getCurrentCUDAStream()>>>(
                            spatial.const_data_ptr<double>(), spins.const_data_ptr<int64_t>(),
                            factors.const_data_ptr<double>(), signs.data_ptr<double>(),
                            logs.data_ptr<double>(), matrices, terms, indices, sets, sites,
                            spatial.size(0));
                    return;
                }
            }
            spin_polar<N, Indexed>
                <<<(matrices + 7) / 8, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
                    spatial.const_data_ptr<double>(), spins.const_data_ptr<int64_t>(),
                    factors.const_data_ptr<double>(), signs.data_ptr<double>(),
                    logs.data_ptr<double>(), matrices, terms, indices, sets, sites,
                    spatial.size(0));
        };
        auto small = [&](auto order) {
            if constexpr (minimum == 2)
                launch(order);
        };
        switch (n) {
        case 2:
            small(std::integral_constant<int, 2>{});
            break;
        case 3:
            small(std::integral_constant<int, 3>{});
            break;
        case 4:
            small(std::integral_constant<int, 4>{});
            break;
        case 5:
            small(std::integral_constant<int, 5>{});
            break;
        case 6:
            small(std::integral_constant<int, 6>{});
            break;
        case 7:
            small(std::integral_constant<int, 7>{});
            break;
        case 8:
            launch(std::integral_constant<int, 8>{});
            break;
        case 9:
            launch(std::integral_constant<int, 9>{});
            break;
        case 10:
            launch(std::integral_constant<int, 10>{});
            break;
        case 11:
            launch(std::integral_constant<int, 11>{});
            break;
        case 12:
            launch(std::integral_constant<int, 12>{});
            break;
        case 13:
            launch(std::integral_constant<int, 13>{});
            break;
        case 14:
            launch(std::integral_constant<int, 14>{});
            break;
        case 15:
            launch(std::integral_constant<int, 15>{});
            break;
        case 16:
            launch(std::integral_constant<int, 16>{});
            break;
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {signs, logs};
}
} // namespace

std::tuple<at::Tensor, at::Tensor> spin_slogdet(const at::Tensor& spatial, const at::Tensor& spins,
                                                const at::Tensor& factors) {
    return spin_impl<false>(spatial, spins, factors, {});
}

std::tuple<at::Tensor, at::Tensor> indexed_spin_slogdet(const at::Tensor& spatial,
                                                        const at::Tensor& modes,
                                                        const at::Tensor& factors,
                                                        const at::Tensor& source) {
    return spin_impl<true>(spatial, modes, factors, source);
}

std::tuple<at::Tensor, at::Tensor> indexed_complex_slogdet(const at::Tensor& spatial,
                                                           const at::Tensor& modes,
                                                           const at::Tensor& factors,
                                                           const at::Tensor& source) {
    return spin_impl<true, true>(spatial, modes, factors, source);
}
} // namespace nqs_torch
