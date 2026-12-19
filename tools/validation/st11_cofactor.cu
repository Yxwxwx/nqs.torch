// Research-only, one 16-lane subgroup per real matrix.
// The logical pivot permutation also labels the rows of the final inverse.
// Exceptional matrices go to the existing rank-revealing adjugate routine.
extern "C" __global__ void st11_pull(const double* input, const double* weight, const double* scale,
                                      double* output, int* retry, int count, int n) {
    constexpr int W = 16;
    int lane = threadIdx.x % W;
    int id = (blockIdx.x * blockDim.x + threadIdx.x) / W;
    if (id >= count) return;
    unsigned mask = 0xffffu << (threadIdx.x & 16);
    unsigned shift = threadIdx.x & 16;
    long long base = (long long)id * n * n;
    double a[W], b[W];
    double peak = 0;
    bool invalid = false;
    #pragma unroll
    for (int j = 0; j < W; ++j) {
        double t = lane < n && j < n ? input[base+j*n+lane] : double(lane == j);
        a[j] = t;
        b[j] = double(lane == j);
        invalid |= !isfinite(t);
        peak = fmax(peak, fabs(t));
    }
    #pragma unroll
    for (int s = W/2; s; s >>= 1)
        peak = fmax(peak, __shfl_xor_sync(mask, peak, s, W));
    double amp = weight[id] * exp(-scale[id]);
    if (__any_sync(mask, invalid) || !(peak >= 1e-12 && peak <= 1e12) ||
        !isfinite(amp) || fabs(amp) < 1e-80 || fabs(amp) > 1e80) {
        if (!lane) retry[id] = 1;
        return;
    }
    unsigned remaining = 0xffffu;
    int label = -1;
    #pragma unroll
    for (int k = 0; k < W; ++k) {
        double x = a[k];
        double score = label < 0 ? fabs(x) : -1.;
        double largest = score;
        #pragma unroll
        for (int s = W/2; s; s >>= 1)
            largest = fmax(largest, __shfl_xor_sync(mask, largest, s, W));
        if (!(largest > 1e-8 * peak)) {
            if (!lane) retry[id] = 1;
            return;
        }
        int pivot = __ffs(__ballot_sync(mask, score == largest) >> shift) - 1;
        unsigned bit = 1u << pivot;
        double p = __shfl_sync(mask, x, pivot, W);
        amp *= (__popc((bit - 1) & remaining) & 1) ? -p : p;
        remaining ^= bit;
        bool here = lane == pivot;
        if (here) label = k;
        double reciprocal = 1. / p;
        double m = x * reciprocal;
        #pragma unroll
        for (int j = k+1; j < W; ++j) {
            double t = __shfl_sync(mask, a[j], pivot, W);
            a[j] = here ? t * reciprocal : fma(-m, t, a[j]);
        }
        #pragma unroll
        for (int j = 0; j < W; ++j) {
            double t = __shfl_sync(mask, b[j], pivot, W);
            b[j] = here ? t * reciprocal : fma(-m, t, b[j]);
        }
    }
    // The input was loaded transposed, so b now holds inverse-transpose.
    double maxabs = 0.;
    #pragma unroll
    for (int j=0; j<W; ++j) maxabs = fmax(maxabs, fabs(b[j]));
    if (__any_sync(mask, maxabs*peak > 1e8) || !(fabs(amp) > 1e-225 && fabs(amp) < 1e225)) {
        if (!lane) retry[id] = 1;
        return;
    }
    if (!lane) retry[id] = 0;
    if (label < n) {
        #pragma unroll
        for (int j=0; j<W; ++j)
            if (j<n) output[base+label*n+j] = amp * b[j];
    }
}
