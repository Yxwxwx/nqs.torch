#pragma once

#include <ATen/core/Tensor.h>
#include <tuple>

namespace nqs_torch::musa {
std::tuple<at::Tensor, at::Tensor, at::Tensor> batched_lu(const at::Tensor& matrix);
}
