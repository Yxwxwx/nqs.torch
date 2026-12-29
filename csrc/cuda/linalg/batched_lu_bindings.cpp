#include "batched_lu.h"

#include <torch/library.h>

#ifndef NQS_SIMT_NAMESPACE
#define NQS_SIMT_NAMESPACE nqs_torch_simt
#endif

TORCH_LIBRARY_FRAGMENT(NQS_SIMT_NAMESPACE, ops) {
    ops.def("batched_lu_(Tensor(a!) matrix) -> (Tensor, Tensor)");
    ops.def("cublas_lu(Tensor matrix) -> (Tensor, Tensor, Tensor)");
    ops.def("spin_slogdet(Tensor spatial, Tensor spins, Tensor factors) -> (Tensor, Tensor)");
    ops.def("indexed_spin_slogdet(Tensor spatial, Tensor modes, Tensor factors, Tensor source) "
            "-> (Tensor, Tensor)");
    ops.def("indexed_complex_slogdet(Tensor spatial, Tensor modes, Tensor factors, Tensor source) "
            "-> (Tensor, Tensor)");
    ops.def("warp_slogdet(Tensor matrix) -> Tensor");
    ops.def("panel_slogdet(Tensor matrix) -> Tensor");
}

TORCH_LIBRARY_IMPL(NQS_SIMT_NAMESPACE, CUDA, ops) {
    ops.impl("batched_lu_", TORCH_FN(nqs_torch::batched_lu_));
    ops.impl("cublas_lu", TORCH_FN(nqs_torch::cublas_lu));
    ops.impl("spin_slogdet", TORCH_FN(nqs_torch::spin_slogdet));
    ops.impl("indexed_spin_slogdet", TORCH_FN(nqs_torch::indexed_spin_slogdet));
    ops.impl("indexed_complex_slogdet", TORCH_FN(nqs_torch::indexed_complex_slogdet));
    ops.impl("warp_slogdet", TORCH_FN(nqs_torch::warp_slogdet));
    ops.impl("panel_slogdet", TORCH_FN(nqs_torch::panel_slogdet));
}
