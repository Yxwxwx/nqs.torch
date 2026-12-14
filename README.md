# nqs.torch

[简体中文](https://github.com/Yxwxwx/nqs.torch/blob/main/docs/zh/README.zh-CN.md) · [Documentation](https://github.com/Yxwxwx/nqs.torch/blob/main/docs/README.md) · [PyPI](https://pypi.org/project/nqs-torch/) · [License](https://github.com/Yxwxwx/nqs.torch/blob/main/LICENSE)

**nqs.torch** is a scientific PyTorch library for neural quantum states (NQS), sparse exact diagonalization (ED), ground- and excited-state variational Monte Carlo (VMC), and time-dependent variational dynamics (TDVP / tVMC) across lattice models and *ab initio* or relativistic quantum chemistry.

## Why nqs.torch

- **Flexible by composition.** Hilbert spaces, Abelian and double-group symmetries, Hamiltonians, wavefunctions, samplers, local-energy estimators, natural-gradient preconditioners, and time integrators are orthogonal building blocks. Any deterministic PyTorch `nn.Module` mapping `int64[batch, sites] -> logψ[batch]` works across ED validation, VMC, multi-state `ExcitedVMC`, and `TDVP` without framework subclassing; optional performance hooks can be attached externally via `nqs_torch.wavefunction` and `nqs_torch.hamiltonian`.
- **Effective at scale with strict numerical contracts.** Computations default to `float64` / `complex128` reference accuracy with automatic per-rank `MemoryPolicy` workspace planning. Built-in accelerators—bit-packed configuration deduplication, heat-bath direct and occupation-weighted semistochastic estimators, multi-GPU row-sharded or implicit-dual `MinSR`, opt-in region/role mixed precision with certified INT8 Tensor Core projections, CUDA Graph replay, and atomic HDF5 checkpoints—activate lazily by capability and hardware while preserving portable PyTorch reference paths.

```python
import torch
from nqs_torch.driver import VMC
from nqs_torch.models import SpinAdaptedNNBF
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import MetropolisSampler
from nqs_torch.vqs import MCState

model = SpinAdaptedNNBF(H.space, two_s=0, hidden_sizes=(128,))
state = MCState(MetropolisSampler(H.space, n_chains=64), model, n_samples=2048, seed=42)
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
VMC(H, state=state, optimizer=optimizer, preconditioner=MinSR(diag_shift=1e-2)).run(100)
```

Swap `model` for a `Transformer`, `MPSRNN`, `NeuralTensorNetwork`, or custom `nn.Module`—or pass the same `H` to `H.diagonalize(...)`, `ExcitedVMC`, or `TDVP`—without rewriting the surrounding stack.

## Requirements

- Python 3.12 and PyTorch `>=2.12,<3`
- A compatible NVIDIA driver for GPU execution; a CUDA Toolkit is required only when compiling the optional native CUDA extension from source

## Installation

```bash
pip install nqs-torch
```

For NVIDIA GPUs with a CUDA-enabled PyTorch build, enable Triton kernels with the `cuda` extra:

```bash
pip install 'nqs-torch[cuda]'
```

For **NVIDIA V100 (SM70) on Linux x86-64**, use `cu126` with the official PyTorch CUDA 12.6 index to pin the validated `torch==2.14.1+cu126` runtime:

```bash
pip install 'nqs-torch[cu126]' --extra-index-url https://download.pytorch.org/whl/cu126
```

Combine domain extras as needed, e.g. `pip install 'nqs-torch[cuda,pyscf,tensor-network]'`:

| Extra | Purpose |
| --- | --- |
| `cuda` | Triton kernels for NVIDIA GPU acceleration |
| `cu126` | Triton and validated PyTorch `2.14.1+cu126` for V100 (SM70) |
| `sm70`, `sm80`, `sm89` | Prebuilt native CUDA kernel wheels for V100, A100, and RTX 4090 D ([CUDA operators guide](https://github.com/Yxwxwx/nqs.torch/blob/main/docs/native_development.md)) |
| `pyscf` | Active-space molecular integral extraction from PySCF (RHF, UHF, GHF, DHF) |
| `tensor-network` | Tensor-network and hybrid wavefunctions via `quimb`, `cotengra`, and `symmray` |

From a repository checkout, install with `pip install .` (or `'.[pyscf,tensor-network]'`) and verify on CPU with `python examples/hubbard_2d.py`.

## Capabilities

### Wavefunction ansätze

All built-in and user-defined wavefunctions take `int64[batch, sites]` configurations and return $\log\psi(x)$ on the same device (real for positive states, or complex $\log|\psi(x)| + i\phi(x)$).

- **Neural-network backflow (`NNBF`, `SpinAdaptedNNBF`).** Configuration-dependent Slater determinants for fixed-electron sectors, supporting continuous phases, spin-restricted orbitals, multi-orbital-set expansions (`n_orbital_sets`), and exact Fourier, projected-CP, or real-interpolation Clebsch–Gordan spin eigenfunctions for fixed total spin $S$. ([SA-NNBF VMC](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/spin_adapted_vmc.py))
- **Autoregressive decoders (`Transformer`, `RNN`, `MPSRNN`, `Autoregressive`, `MLPPhase`).** Causal Born factorizations $|\psi(x)|^2 = \prod_i P(x_i \mid x_{<i})$ paired with local or full-configuration `MLPPhase` networks, dynamic-programming Abelian symmetry masking, MPS-seeded matrix recurrences (`MPSRNN`), and autocorrelation-free IID or counted-tree sampling. ([Autoregressive VMC](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/autoregressive_vmc.py))
- **Tensor networks and neural-corrected TN (`TensorNetworkWavefunction`, `ProductWavefunction`, `NeuralTensorNetwork`).** Differentiable `quimb` tensor networks, multiplicative TN × NN correlators, attention-driven configuration-dependent tensor corrections (`NeuralTensorNetwork`), fixed-sweep open-PEPS boundary contraction (`boundary_chi`), exact sector-projected MPS sampling, and `symmray` Abelian block-sparse networks. ([Hybrid TN + NN VMC](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/tensor_network_vmc.py))
- **Reference models and custom hooks (`Slater`, `MultiSlater`, `RBM`, `Jastrow`).** Standard variational ansätze with incremental neighbor reuse, plus external adapter dispatch via `nqs_torch.wavefunction`. ([Wavefunctions](https://github.com/Yxwxwx/nqs.torch/blob/main/docs/models.md) · [Custom VMC](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/custom_vmc.py))

### Hamiltonians, solvers, and dynamics

- **Lattice, molecular, and relativistic Hamiltonians.** Compile spin, fermionic, bosonic, and coupled lattice operators under arbitrary Abelian symmetry products (`U1`, `U1Fermi`, `Zk`, `ZkFermi`, `AbelianPG`, `LZ`, `JZ`), or build Slater–Condon Hamiltonians directly from RHF, UHF, GHF, and no-pair DHF integrals (with spinors and `AbelianDoubleGroup` support). ([Hubbard](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/hubbard_2d.py) · [RHF/UHF/GHF/DHF](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/qc_hamiltonian.py))
- **Sparse exact diagonalization.** Solve low-lying eigenpairs via SciPy ARPACK on CPU or restarted block Rayleigh–Ritz on single and multiple GPUs across assembled CSR, matrix-free, and direct binary representations with independent residual verification. ([Molecular ED](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/molecular_ed.py))
- **Batched local energy.** Evaluate $E_{\mathrm{loc}}(x)$ and multi-column operator actions via `exact`, `semistochastic`, or heat-bath `direct` importance-sampled estimators with bit-packed deduplication and streamed memory windows. ([Local energy](https://github.com/Yxwxwx/nqs.torch/blob/main/docs/local_energy.md))
- **Ground-state VMC, memory planning, and mixed precision.** Combine customizable Metropolis or autoregressive samplers, `SR` / `MinSR` / `MatrixFreeSR` natural gradients (including `phase_scale` and `AdamW` / `BoundedSGD`), per-rank `MemoryPolicy` budgets, multi-GPU sharded/implicit-dual CG, opt-in mixed precision with `float64` refinement, structured logging, and atomic HDF5 checkpoints. ([Memory budgets](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/memory_budget_vmc.py) · [Mixed precision](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/mixed_precision_vmc.py) · [Custom sampler](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/custom_sampler.py))
- **Excited states and multi-state VMC.** Target low-lying spectra via sequential `OverlapPenalty` / `SubspaceProjectorPenalty` against storage-isolated frozen states or joint Natural Excited States (`NES`) with guided and Born tuple samplers, node-safe cofactor actions, transactional steps, and block-jackknife Ritz / transition estimation (`estimate_subspace`, `estimate_nes_matrix`). ([SA-NNBF with NES](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/nes_sa_nnbf.py))
- **Real- and imaginary-time TDVP / tVMC.** Integrate projective McLachlan dynamics under static, smooth $H(t)$, or piecewise-quenched Hamiltonians via `FullSumState` (adaptive RK23/RK45 + FSAL) or `MCState` (`ResampleEachStage`, `ReweightWithinStep`), with `Spectral` / `SVD` / `MinSR` / `MatrixFree` tangent solvers, frozen subspaces, and isolated diagnostic RNG streams. ([TDVP](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/tdvp.py) · [tVMC](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/tvmc.py))

## Documentation

Explore runnable tutorials and topic guides in [docs/README.md](https://github.com/Yxwxwx/nqs.torch/blob/main/docs/README.md) (English) and [docs/zh/README.md](https://github.com/Yxwxwx/nqs.torch/blob/main/docs/zh/README.md) (简体中文).
