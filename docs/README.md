# Documentation

[简体中文](zh/README.md) · [Installation](../README.md#installation)

In `nqs.torch`, Hamiltonians, wavefunctions, samplers, estimators, optimizers, and integrators are decoupled by design. A compiled `Hamiltonian` exposes bra rows $H_{xy} = \langle x|H|y\rangle$ to exact diagonalization, batched local-energy evaluation, and dynamics; `VMC` and `TDVP` then wire a variational state (`MCState` or `FullSumState`), an estimator, and a solver or optimizer into ground-state optimization or time evolution.

Each guide explains the physics and API contract first, then notes which runtime optimizations apply automatically and which require explicit configuration. All example commands assume you are running from the repository root after installation.

## Guides

### Hamiltonians and symmetry

| Topic | Guide |
| --- | --- |
| Spin, fermion, boson, and coupled lattice models | [Custom Hamiltonians](hamiltonian.md) |
| RHF, UHF, GHF, and DHF molecular Hamiltonians and PySCF extraction | [Molecular Hamiltonians](molecular_local_energy.md) |
| Axial angular momentum ($L_z$, $J_z$) and Abelian double groups | [Axial angular momentum and Abelian double groups](symmetry.md) |

### Solvers and estimators

| Topic | Guide |
| --- | --- |
| Low-lying eigenpairs on CPU, GPU, or multiple GPUs | [Sparse exact diagonalization](exact.md) |
| Exact, semistochastic, and direct local-energy estimators | [Batch local energy](local_energy.md) |
| Metropolis proposals, independent Born draws, chain motion and effective sample size | [Samplers](sampler.md) |
| Sampling, SR / MinSR / MatrixFreeSR, multi-GPU runs, and checkpoints | [Variational Monte Carlo](vmc.md) |
| Sequential overlap penalty, NES multi-state VMC, Ritz analysis, and spin diagnostics | [Excited states and multi-state VMC](excited_states.md) |
| Real- and imaginary-time FullSum TDVP, Monte Carlo tVMC, and checkpoints | [Time-dependent variational principle (TDVP / tVMC)](tdvp.md) |
| Per-rank workspace limits and row-sharded / implicit-dual MinSR | [Memory budgets](memory.md) |
| Console, runtime and JSONL output, HDF5 checkpoints | [Training logs and restart](logging.md) |

### Wavefunction ansätze

| Topic | Guide |
| --- | --- |
| Built-in ansätze, spin-adapted NNBF, and custom performance hooks | [Wavefunction models and extension points](models.md) |
| Value precision, derivative replay, and reference restart | [Wavefunction compute precision](precision.md) |
| Autoregressive Transformers, symmetry masking, and counted-tree sampling | [Autoregressive wavefunctions](autoregressive.md) |
| `quimb` tensor networks, hybrid TN + NN, and exact MPS sampling | [Tensor-network and hybrid wavefunctions](tensor_network.md) |

### Native GPU operators

| Topic | Guide |
| --- | --- |
| Building, loading, and developing optional CUDA C++ kernels | [Optional CUDA operators](native_development.md) |
