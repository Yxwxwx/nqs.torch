# Documentation

[简体中文](zh/README.md) · [Installation](../README.md#installation)

Start with a script below, then open the matching guide for API details and performance options.

## Runnable examples

All scripts default to CPU. From the repository root, run `python examples/hubbard_2d.py` or substitute a script below. To run all 13, install `pip install '.[pyscf,tensor-network]'` first.

| Task | Scripts | Installation extra |
| --- | --- | --- |
| Custom lattice and molecular ED with symmetry | [hubbard_2d.py](../examples/hubbard_2d.py) · [molecular_ed.py](../examples/molecular_ed.py) | — |
| RHF, UHF, GHF and DHF integrals | [qc_hamiltonian.py](../examples/qc_hamiltonian.py) | `pyscf` |
| SA-NNBF ground and excited states | [spin_adapted_vmc.py](../examples/spin_adapted_vmc.py) · [nes_sa_nnbf.py](../examples/nes_sa_nnbf.py) | `pyscf` |
| Autoregressive ground state | [autoregressive_vmc.py](../examples/autoregressive_vmc.py) | `tensor-network` for `--model mps-rnn` only |
| TN + NN ground state | [tensor_network_vmc.py](../examples/tensor_network_vmc.py) | `tensor-network` |
| Real-time dynamics by full summation and sampling | [tdvp.py](../examples/tdvp.py) · [tvmc.py](../examples/tvmc.py) | — |
| Custom sampler and ansatz | [custom_sampler.py](../examples/custom_sampler.py) · [custom_vmc.py](../examples/custom_vmc.py) | — |
| Memory budget and mixed precision | [memory_budget_vmc.py](../examples/memory_budget_vmc.py) · [mixed_precision_vmc.py](../examples/mixed_precision_vmc.py) | — |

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
| Sampling, MinSR + AdamW, multi-GPU runs and checkpoints | [Variational Monte Carlo](vmc.md) |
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
