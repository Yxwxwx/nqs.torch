#include "occupied_projection.h"

#include <torch/library.h>

#ifndef NQS_SIMT_NAMESPACE
#define NQS_SIMT_NAMESPACE nqs_torch_simt
#endif

TORCH_LIBRARY_FRAGMENT(NQS_SIMT_NAMESPACE, ops) {
    ops.def("occupied_projection(Tensor hidden, Tensor weight, Tensor bias, Tensor occupation, "
            "int order) -> Tensor");
}

TORCH_LIBRARY_IMPL(NQS_SIMT_NAMESPACE, CUDA, ops) {
    ops.impl("occupied_projection", TORCH_FN(nqs_torch::occupied_projection));
}
