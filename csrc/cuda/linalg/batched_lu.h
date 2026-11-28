#pragma once

#include <ATen/core/Tensor.h>
#include <tuple>

namespace nqs_torch {
std::tuple<at::Tensor, at::Tensor> batched_lu_(at::Tensor matrix);
// Result [..., 2] holds the FP64 log magnitude and sign.
at::Tensor warp_slogdet(const at::Tensor& matrix);
}
