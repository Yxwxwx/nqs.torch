// Exact deduplication and optional decoding of packed CUDA configurations.
#include "packed_unique.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <cstdint>
#include <cub/block/block_scan.cuh>
#include <cuda_runtime.h>
#include <tuple>
#include <type_traits>

namespace {
constexpr int threads = 256;
constexpr int64_t max_words = 1 << 18;
constexpr int64_t max_decode_words = 1 << 16;

__device__ uint32_t hash_word(uint32_t x) {
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}

__device__ uint64_t hash_word(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

template <class Word>
__device__ Word read_word(const Word* left, const Word* right, int center_count, int i) {
    return i < center_count ? left[i] : right[i - center_count];
}

template <class Word, class Unsigned>
__global__ void insert_words(const Word* left, const Word* right, int center_count, int size,
                             int mask, unsigned* slots, int* input_slot, int* slot_rank,
                             Word* unique, int* count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int slot = 0;
    bool owner = false;
    Word word = 0;
    if (i < size) {
        word = read_word(left, right, center_count, i);
        slot = hash_word(static_cast<Unsigned>(word)) & mask;
        for (;;) {
            // The table holds the source index plus one, so all word patterns are legal.
            const unsigned previous = atomicCAS(slots + slot, 0u, unsigned(i + 1));
            if (previous == 0u || read_word(left, right, center_count, previous - 1) == word) {
                owner = previous == 0u;
                break;
            }
            slot = (slot + 1) & mask;
        }
        input_slot[i] = slot;
    }

    using Scan = cub::BlockScan<int, threads>;
    __shared__ typename Scan::TempStorage temporary;
    __shared__ int base;
    int rank, owners;
    Scan(temporary).ExclusiveSum(int(owner), rank, owners);
    if (threadIdx.x == 0 && owners)
        base = atomicAdd(count, owners);
    __syncthreads();
    if (owner) {
        const int dst = base + rank;
        unique[dst] = word;
        slot_rank[slot] = dst;
    }
}

template <class Word, class Unsigned>
__global__ void finish(const int* input_slot, const int* slot_rank, int size, int64_t* inverse,
                       const Word* unique, int64_t* states, const int* used, int sites, int bits,
                       int inverse_blocks, int decode_blocks) {
    const int lane = threadIdx.x & 31;
    if (blockIdx.x < inverse_blocks) {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < size)
            inverse[i] = slot_rank[input_slot[i]];
    } else {
        // A warp decodes adjacent sites of one row with coalesced stores.
        const int group = (blockIdx.x - inverse_blocks) * (blockDim.x / 32) + threadIdx.x / 32;
        const int count = *used;
        for (int row = group; row < count; row += decode_blocks * (blockDim.x / 32)) {
            const auto word = static_cast<Unsigned>(unique[row]);
            for (int site = lane; site < sites; site += 32)
                states[row * sites + site] = (word >> (site * bits)) & ((1 << bits) - 1);
        }
    }
}

using Result = std::tuple<at::Tensor, at::Tensor>;

Result deduplicate(const at::Tensor& centers, const at::Tensor& neighbors, int64_t sites = 0,
                   int64_t bits = 0) {
    TORCH_CHECK(centers.is_cuda() && centers.dim() == 1, "expected a CUDA word vector");
    TORCH_CHECK(centers.scalar_type() == at::kInt || centers.scalar_type() == at::kLong,
                "packed words require int32 or int64");
    const bool decode = neighbors.defined();
    auto size = centers.numel();
    if (decode) {
        TORCH_CHECK(neighbors.device() == centers.device() && neighbors.dim() == 1 &&
                        neighbors.scalar_type() == centers.scalar_type(),
                    "center and neighbor word vectors must share device and dtype");
        TORCH_CHECK((bits == 1 || bits == 2) && sites > 0 &&
                        sites <= 8 * centers.element_size() / bits,
                    "site bits exceed packed word width");
        size += neighbors.numel();
    }
    TORCH_CHECK(size <= (decode ? max_decode_words : max_words), "packed table capacity exceeded");
    const c10::cuda::CUDAGuard guard(centers.device());
    const int n = static_cast<int>(size);
    const auto left = centers.resolve_neg().contiguous();
    const auto right = decode ? neighbors.resolve_neg().contiguous() : at::Tensor();
    auto unique = at::empty({n}, centers.options());
    auto inverse = at::empty({n}, centers.options().dtype(at::kLong));
    // Reserve bounded space before the actual unique count is available on the host.
    auto output = decode ? at::empty({n, sites}, inverse.options()) : unique;
    if (!n)
        return {output, inverse};

    // The next power of two keeps load at most one half and bounds both tables.
    int capacity = 2;
    while (capacity < 2 * n)
        capacity *= 2;
    const auto opts = centers.options().dtype(at::kInt);
    auto slots = at::zeros({capacity}, opts);
    auto ranking = at::empty({capacity}, opts);
    auto locations = at::empty({n}, opts);
    auto used = at::zeros({}, opts);
    const auto stream = c10::cuda::getCurrentCUDAStream(centers.device().index()).stream();
    const int blocks = (n + threads - 1) / threads;
    const int decode_blocks = decode ? std::min((n * 32 + threads - 1) / threads, 512) : 0;
    const auto run = [&](auto tag) {
        using Word = decltype(tag);
        using Unsigned = std::make_unsigned_t<Word>;
        const Word* right_data = decode ? right.const_data_ptr<Word>() : nullptr;
        insert_words<Word, Unsigned><<<blocks, threads, 0, stream>>>(
            left.const_data_ptr<Word>(), right_data, left.numel(), n, capacity - 1,
            reinterpret_cast<unsigned*>(slots.mutable_data_ptr<int>()),
            locations.mutable_data_ptr<int>(), ranking.mutable_data_ptr<int>(),
            unique.mutable_data_ptr<Word>(), used.mutable_data_ptr<int>());
        // One launch restores the inverse map and optionally decodes the unique rows.
        finish<Word, Unsigned><<<blocks + decode_blocks, threads, 0, stream>>>(
            locations.const_data_ptr<int>(), ranking.const_data_ptr<int>(), n,
            inverse.mutable_data_ptr<int64_t>(), unique.const_data_ptr<Word>(),
            decode ? output.mutable_data_ptr<int64_t>() : nullptr, used.const_data_ptr<int>(),
            sites, bits, blocks, decode_blocks);
    };
    if (centers.scalar_type() == at::kInt)
        run(int32_t{});
    else
        run(int64_t{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {output.narrow(0, 0, used.item<int>()), inverse};
}

} // namespace

namespace nqs_torch {
PackedUniqueResult unique_codes(const at::Tensor& input) { return deduplicate(input, {}); }

PackedUniqueResult packed_states(const at::Tensor& centers, const at::Tensor& neighbors,
                                 int64_t sites, int64_t bits) {
    return deduplicate(centers, neighbors, sites, bits);
}
} // namespace nqs_torch
