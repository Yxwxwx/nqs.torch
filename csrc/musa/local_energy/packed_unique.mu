// Exact hash deduplication of signed storage words on the caller's MUSA stream.
#include "packed_unique.h"

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <cub/block/block_scan.cuh>
#include <musa_runtime.h>
#include <torch_musa/csrc/core/MUSAException.h>
#include <torch_musa/csrc/core/MUSAStream.h>
#include <type_traits>

namespace nqs_torch::musa {
namespace {
constexpr int threads = 256;
template <class Word>
__device__ Word read(const Word* left, const Word* right, int first, unsigned i) {
    return i < static_cast<unsigned>(first) ? left[i] : right[i - first];
}
template <class Word>
__global__ void insert(const Word* left, const Word* right, int first, int n, unsigned mask,
                       unsigned* table, int* slot_of, int* rank_of, Word* unique, int* used) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned slot = 0;
    bool owner = false;
    Word word = 0;
    if (i < static_cast<unsigned>(n)) {
        word = read(left, right, first, i);
        using UInt = std::make_unsigned_t<Word>;
        const uint64_t bits = static_cast<UInt>(word);
        uint32_t h = static_cast<uint32_t>(bits ^ (bits >> 32));
        h = (h ^ (h >> 16)) * 0x7feb352du;
        h = (h ^ (h >> 15)) * 0x846ca68bu;
        slot = (h ^ (h >> 16)) & mask;
        for (;;) {
            // Store source index plus one so all integer bit patterns are usable keys.
            const unsigned old = atomicCAS(table + slot, 0u, i + 1);
            if (old == 0 || read(left, right, first, old - 1) == word) {
                owner = old == 0;
                break;
            }
            slot = (slot + 1) & mask;
        }
        slot_of[i] = slot;
    }
    using Scan = cub::BlockScan<int, threads>;
    __shared__ typename Scan::TempStorage scratch;
    __shared__ int base;
    int prefix, total;
    Scan(scratch).ExclusiveSum(int(owner), prefix, total);
    if (threadIdx.x == 0)
        base = atomicAdd(used, total);
    __syncthreads();
    if (owner) {
        rank_of[slot] = base + prefix;
        unique[base + prefix] = word;
    }
}
__global__ void inverse_map(const int* slots, const int* ranks, int n, int64_t* inverse) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        inverse[i] = ranks[slots[i]];
}
template <class Word>
__global__ void decode(const Word* unique, int sites, int bits, int n, int64_t* states) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        auto word = static_cast<std::make_unsigned_t<Word>>(unique[i / sites]);
        states[i] = (word >> ((i % sites) * bits)) & ((1u << bits) - 1);
    }
}
UniqueResult run(const at::Tensor& left, const at::Tensor& right, int64_t sites, int64_t bits) {
    TORCH_CHECK(left.device().type() == c10::DeviceType::PrivateUse1 && left.dim() == 1 &&
                    left.is_contiguous() &&
                    (left.scalar_type() == at::kInt || left.scalar_type() == at::kLong),
                "expected a contiguous MUSA int32 or int64 word vector");
    TORCH_CHECK(right.device() == left.device() && right.scalar_type() == left.scalar_type() &&
                    right.dim() == 1 && right.is_contiguous(),
                "neighbor words must match centers");
    const auto count = left.numel() + right.numel();
    TORCH_CHECK(count <= (sites ? (1 << 16) : (1 << 18)), "packed word workspace exceeded");
    const int n = static_cast<int>(count);
    c10::DeviceGuard guard(left.device());
    auto inverse = at::empty({n}, left.options().dtype(at::kLong));
    if (!n)
        return {sites ? inverse.reshape({0, sites}) : left.new_empty({0}), inverse};
    unsigned capacity = 1;
    while (capacity < 2u * static_cast<unsigned>(n))
        capacity *= 2;
    auto ints = left.options().dtype(at::kInt);
    auto table = at::zeros({capacity}, ints), used = at::zeros({}, ints);
    auto slots = at::empty({n}, ints), ranks = at::empty({capacity}, ints),
         unique = left.new_empty({n});
    auto stream = c10::musa::getCurrentMUSAStream();
    const int blocks = (n + threads - 1) / threads;
    auto launch = [&](auto* out) -> at::Tensor {
        using Word = std::remove_pointer_t<decltype(out)>;
        insert<<<blocks, threads, 0, stream>>>(
            left.data_ptr<Word>(), right.data_ptr<Word>(), left.numel(), n, capacity - 1,
            reinterpret_cast<unsigned*>(table.data_ptr<int>()), slots.data_ptr<int>(),
            ranks.data_ptr<int>(), out, used.data_ptr<int>());
        C10_MUSA_KERNEL_LAUNCH_CHECK();
        inverse_map<<<blocks, threads, 0, stream>>>(slots.data_ptr<int>(), ranks.data_ptr<int>(), n,
                                                    inverse.data_ptr<int64_t>());
        C10_MUSA_KERNEL_LAUNCH_CHECK();
        // The public variable-length result requires exactly one scalar extent.
        const int size = used.item<int>();
        if (!sites)
            return unique.narrow(0, 0, size);
        auto states = at::empty({size, sites}, inverse.options());
        const int elements = size * sites;
        decode<<<(elements + threads - 1) / threads, threads, 0, stream>>>(
            out, sites, bits, elements, states.data_ptr<int64_t>());
        C10_MUSA_KERNEL_LAUNCH_CHECK();
        return states;
    };
    auto out = left.scalar_type() == at::kInt ? launch(unique.data_ptr<int32_t>())
                                              : launch(unique.data_ptr<int64_t>());
    return {out, inverse};
}
} // namespace
UniqueResult unique_codes(const at::Tensor& codes) {
    return run(codes, codes.narrow(0, 0, 0), 0, 0);
}
UniqueResult packed_states(const at::Tensor& left, const at::Tensor& right, int64_t sites,
                           int64_t bits) {
    TORCH_CHECK((bits == 1 || bits == 2) && sites > 0 &&
                    sites <= static_cast<int64_t>(left.element_size() * 8) / bits,
                "one word must hold every site's local bits");
    return run(left, right, sites, bits);
}
} // namespace nqs_torch::musa
