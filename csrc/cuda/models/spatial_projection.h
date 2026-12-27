#pragma once

#include <ATen/core/Tensor.h>
#include <cstdint>

namespace nqs_torch {
at::Tensor spatial_linear(const at::Tensor& input, const at::Tensor& weight, const at::Tensor& bias,
                          bool silu);
at::Tensor occupied_projection(const at::Tensor& hidden, const at::Tensor& weight,
                               const at::Tensor& bias, const at::Tensor& occupation, int64_t order);
} // namespace nqs_torch
