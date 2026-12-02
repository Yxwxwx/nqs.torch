#include "batched_lu.h"

#include <torch/library.h>

TORCH_LIBRARY_FRAGMENT(nqs_torch_simt, ops) {
    ops.def("batched_lu_(Tensor(a!) matrix) -> (Tensor, Tensor)");
    ops.def("cublas_lu(Tensor matrix) -> (Tensor, Tensor, Tensor)");
    ops.def("warp_slogdet(Tensor matrix) -> Tensor");
}

TORCH_LIBRARY_IMPL(nqs_torch_simt, CUDA, ops) {
    ops.impl("batched_lu_", TORCH_FN(nqs_torch::batched_lu_));
    ops.impl("cublas_lu", TORCH_FN(nqs_torch::cublas_lu));
    ops.impl("warp_slogdet", TORCH_FN(nqs_torch::warp_slogdet));
}
