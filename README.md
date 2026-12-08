# nqs.torch

[简体中文](https://github.com/Yxwxwx/nqs.torch/blob/main/docs/zh/README.zh-CN.md) · [Documentation](https://github.com/Yxwxwx/nqs.torch/blob/main/docs/README.md) · [License](https://github.com/Yxwxwx/nqs.torch/blob/main/LICENSE)

**nqs.torch** is a PyTorch library for neural quantum states (NQS), sparse exact diagonalization (ED), variational Monte Carlo (VMC), and time-dependent variational dynamics (TDVP / tVMC) across lattice models and *ab initio* quantum chemistry.

Hamiltonians, symmetry sectors, wavefunctions, samplers, local-energy estimators, natural-gradient preconditioners, and time integrators are designed as independent, composable components. The same compiled Hamiltonian feeds exact diagonalization, batched local-energy evaluation, VMC training, and real- or imaginary-time TDVP, and any PyTorch `nn.Module` returning $\log\psi(x)$ plugs directly into the stack.

## Requirements

- Python 3.12 and PyTorch `>=2.12,<3`
- A compatible NVIDIA driver for GPU execution; a CUDA Toolkit is required only if you compile the optional native CUDA extension

## Installation

Install the base package from PyPI.

```bash
pip install nqs-torch
```

[PyPI](https://pypi.org/project/nqs-torch/) · [中文文档](https://github.com/Yxwxwx/nqs.torch/blob/main/docs/zh/README.md) · [Custom PyTorch wavefunction example](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/custom_vmc.py)

For NVIDIA GPUs with a compatible CUDA-enabled PyTorch build, install the `cuda` extra.

```bash
pip install 'nqs-torch[cuda]'
```

For **V100 on Linux x86-64**, select the `cu126` extra and the official PyTorch CUDA 12.6 index. This pins the validated PyTorch build, `2.14.1+cu126`.

```bash
pip install 'nqs-torch[cu126]' --extra-index-url https://download.pytorch.org/whl/cu126
```

Choose any additional extras with pip, for example `pip install 'nqs-torch[pyscf,tensor-network]'`.

| Extra | Purpose |
| --- | --- |
| `cuda` | Triton kernels for NVIDIA GPU acceleration |
| `cu126` | Triton and PyTorch `2.14.1+cu126` for V100 |
| `sm70`, `sm80`, `sm89` | Prebuilt native CUDA kernel wheels for V100, A100, and RTX 4090 D |
| `pyscf` | Active-space molecular integral extraction from PySCF |
| `tensor-network` | Tensor-network wavefunctions via `quimb`, `cotengra`, and `symmray` |

From a repository checkout, use `pip install .` or replace `nqs-torch` with `.` in the extra commands. Run `python examples/hubbard_2d.py` from the checkout to verify the setup on CPU.

For optional native CUDA operators (packed configuration hashing and batched `slogdet` kernels), see the [CUDA operators guide](https://github.com/Yxwxwx/nqs.torch/blob/main/docs/native_development.md).

## Capabilities

### Wavefunction ansätze

All built-in and custom models share a single PyTorch contract: given an `int64[batch, sites]` configuration tensor, return $\log\psi(x)$ (real for positive amplitudes, or complex $\log|\psi(x)| + i\phi(x)$).

- **Neural-network backflow (`NNBF`, `SpinAdaptedNNBF`).** Configuration-dependent Slater determinants for fixed-electron spaces, with optional continuous phase, spin-restricted orbitals, and exact or compact spin-adapted expansions for fixed total spin $S$. ([Molecular VMC](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/molecular_vmc.py) · [Spin-adapted VMC](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/spin_adapted_vmc.py))
- **Autoregressive networks (`Transformer`, `Autoregressive`).** Causal factorizations of $|\psi(x)|^2$ with optional phase networks, exact Abelian symmetry masking, and direct IID or counted-tree sampling from the Born distribution. ([Autoregressive VMC](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/autoregressive_vmc.py))
- **Tensor networks and hybrid TN + NN (`TensorNetworkWavefunction`, `ProductWavefunction`).** Wrap `quimb` tensor networks as differentiable PyTorch modules, pair them with neural correlators (frozen or jointly trained), sample open-boundary MPS directly in a symmetry sector, and contract Abelian block-sparse `symmray` networks. ([Hybrid TN + NN VMC](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/tensor_network_vmc.py) · [block2 MPS import](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/block2_tensor_network_vmc.py))
- **Reference ansätze (`Slater`, `MultiSlater`, `RBM`, `Jastrow`).** Standard variational building blocks with optional neighbor-update reuse. ([Built-in wavefunctions](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/builtin_wavefunctions.py))

### Hamiltonians, exact diagonalization, VMC, and TDVP

- **Custom lattice Hamiltonians.** Define arbitrary local Hilbert spaces, local operator matrices, and ordered fermionic/bosonic/spin operator strings under arbitrary products of Abelian symmetry groups (`U1`, `U1Fermi`, `Zk`, `ZkFermi`, `AbelianPG`, `LZ`, `JZ`), or plug in custom packed-row providers. ([Heisenberg](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/heisenberg.py) · [Hubbard–Holstein](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/electron_boson.py) · [Custom row adapter](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/custom_hamiltonian_rows.py))
- **Molecular and relativistic Hamiltonians.** Construct Slater–Condon Hamiltonians directly from numerical integrals (or via PySCF) for RHF, UHF, GHF, and no-pair DHF references, supporting complex spinors, Abelian point and double groups, and conserved $L_z$ or $J_z$. ([Molecular ED](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/molecular_ed.py) · [Relativistic local energy](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/relativistic_local_energy.py))
- **Sparse exact diagonalization.** Compute low-lying eigenpairs via SciPy ARPACK on CPU or restarted block Rayleigh–Ritz on GPUs, choosing between assembled CSR, matrix-free operators, and row-sharded multi-GPU solves. ([Multi-GPU ED](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/distributed_ed.py))
- **Batched local energy.** Evaluate $E_{\mathrm{loc}}(x)$ with `exact`, `semistochastic`, or `direct` importance-sampled estimators, with automatic packed-state deduplication and bounded memory streaming. ([Semistochastic & direct local energy](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/semistochastic_local_energy.py))
- **Composable VMC, memory budgets, and precision control.** Combine Metropolis or autoregressive samplers, local-energy estimators, ordinary PyTorch optimizers, and natural-gradient preconditioners (`SR`, `MinSR`, `MatrixFreeSR`), with per-rank `MemoryPolicy` planning, row-sharded and implicit-dual multi-GPU `MinSR`, opt-in mixed-precision training with `float64` refinement, and atomic HDF5 checkpoints. ([Custom VMC](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/custom_vmc.py) · [Memory-budget VMC](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/memory_budget_vmc.py) · [Mixed-precision VMC](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/mixed_precision_vmc.py))
- **Excited states and multi-state VMC.** Compute multiple low-lying states with sequential `OverlapPenalty` / `SubspaceProjectorPenalty` or joint Natural Excited States (`NES`) across physical `NNBF`/`SpinAdaptedNNBF` (including multi-orbital-set `n_orbital_sets`), autoregressive `Transformer`, hybrid TN + NN, and ordinary `nn.Module` wavefunctions, with node-safe multi-column actions, guided/tuple samplers, independent Ritz and transition estimation, and versioned checkpoints. ([Excited states](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/excited_states.py) · [Molecular excited states](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/molecular_excited_states.py))
- **Real- and imaginary-time TDVP / tVMC.** Evolve any `nn.Module` wavefunction under static, smooth time-dependent, or piecewise-quenched Hamiltonians via deterministic `FullSumState` (with adaptive RK23/RK45 + FSAL) or stochastic `MCState` (with `ResampleEachStage` or `ReweightWithinStep`), supporting spectral/SVD/MinSR/MatrixFree tangent solvers, frozen parameter subspaces, and transactional HDF5 checkpoints. ([1D Ising TDVP](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/tdvp_netket_ising.py) · [Hofstadter tVMC](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/tvmc_laqx_hofstadter.py))

## Documentation

Browse the full set of topic guides in [docs/README.md](https://github.com/Yxwxwx/nqs.torch/blob/main/docs/README.md) (English) or [docs/zh/README.md](https://github.com/Yxwxwx/nqs.torch/blob/main/docs/zh/README.md) (简体中文).
