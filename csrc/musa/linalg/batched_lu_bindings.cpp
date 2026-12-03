#include "batched_lu.h"
#include <torch/library.h>

TORCH_LIBRARY_FRAGMENT(nqs_torch_musa, ops) {
    ops.def("batched_lu(Tensor matrix) -> (Tensor, Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(nqs_torch_musa, PrivateUse1, ops) {
    ops.impl("batched_lu", TORCH_FN(nqs_torch::musa::batched_lu));
}
