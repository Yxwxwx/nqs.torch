#pragma once

#include <ATen/core/Tensor.h>
#include <cstdint>
#include <tuple>

namespace nqs_torch {
using PackedUniqueResult = std::tuple<at::Tensor, at::Tensor>;
PackedUniqueResult unique_codes(const at::Tensor& input);
PackedUniqueResult packed_states(const at::Tensor& centers, const at::Tensor& neighbors,
                                 int64_t sites, int64_t bits);
}  // namespace nqs_torch
