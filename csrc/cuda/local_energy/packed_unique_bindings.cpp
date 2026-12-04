#include "packed_unique.h"

#include <torch/library.h>

#ifndef NQS_SIMT_NAMESPACE
#define NQS_SIMT_NAMESPACE nqs_torch_simt
#endif

TORCH_LIBRARY_FRAGMENT(NQS_SIMT_NAMESPACE, ops) {
    ops.def("packed_unique(Tensor input) -> (Tensor, Tensor)");
    ops.def(
        "packed_states(Tensor centers, Tensor neighbors, int sites, int bits) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(NQS_SIMT_NAMESPACE, CUDA, ops) {
    ops.impl("packed_unique", TORCH_FN(nqs_torch::unique_codes));
    ops.impl("packed_states", TORCH_FN(nqs_torch::packed_states));
}
