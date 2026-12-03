#pragma once

#include <ATen/core/Tensor.h>
#include <cstdint>
#include <tuple>

namespace nqs_torch::musa {
using UniqueResult = std::tuple<at::Tensor, at::Tensor>;
UniqueResult unique_codes(const at::Tensor& codes);
UniqueResult packed_states(const at::Tensor& centers, const at::Tensor& neighbors, int64_t sites,
                           int64_t bits);
} // namespace nqs_torch::musa
