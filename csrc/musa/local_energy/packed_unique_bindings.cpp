#include "packed_unique.h"
#include <torch/library.h>

TORCH_LIBRARY_FRAGMENT(nqs_torch_musa, ops) {
    ops.def("packed_unique(Tensor input) -> (Tensor, Tensor)");
    ops.def(
        "packed_states(Tensor centers, Tensor neighbors, int sites, int bits) -> (Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(nqs_torch_musa, PrivateUse1, ops) {
    ops.impl("packed_unique", TORCH_FN(nqs_torch::musa::unique_codes));
    ops.impl("packed_states", TORCH_FN(nqs_torch::musa::packed_states));
}
