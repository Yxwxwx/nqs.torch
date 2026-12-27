#include "spatial_projection.h"

#include <torch/library.h>

#ifndef NQS_SIMT_NAMESPACE
#define NQS_SIMT_NAMESPACE nqs_torch_simt
#endif

TORCH_LIBRARY_FRAGMENT(NQS_SIMT_NAMESPACE, ops) {
    ops.def("spatial_linear(Tensor input, Tensor weight, Tensor bias, bool silu) -> Tensor");
    ops.def("occupied_projection(Tensor hidden, Tensor weight, Tensor bias, Tensor occupation, "
            "int order) -> Tensor");
}

TORCH_LIBRARY_IMPL(NQS_SIMT_NAMESPACE, CUDA, ops) {
    ops.impl("spatial_linear", TORCH_FN(nqs_torch::spatial_linear));
    ops.impl("occupied_projection", TORCH_FN(nqs_torch::occupied_projection));
}
