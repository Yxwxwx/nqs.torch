# Documentation

[简体中文](zh/README.md) · [Installation](../README.md#installation)

`nqs.torch` is organized around decoupled layers that compose without boilerplate:

1. **Physics & sector (`HamiltonianDriver`, `Space`)** — compile a lattice, molecular, or relativistic `Hamiltonian` under exact Abelian or double-group symmetries; the same bra-row operator serves ED, VMC, multi-state VMC, and TDVP.
2. **Ansatz (`torch.nn.Module`)** — map `int64[B, L] -> logψ[B]` with built-in backflow, autoregressive, tensor-network, or user-defined PyTorch models, optionally accelerated via `nqs_torch.wavefunction`.
3. **Variational state & sampling (`FullSumState`, `MCState`, `MultiState`)** — pair exact enumeration, Metropolis, or independent autoregressive/MPS samplers with per-rank `MemoryPolicy` planning and `PrecisionPolicy` rules.
4. **Drivers, diagnostics, & restart (`VMC`, `ExcitedVMC`, `TDVP`)** — combine `SR` / `MinSR` / `MatrixFreeSR` natural gradients, standard PyTorch optimizers, RK integrators, structured `nqs_torch.logging`, and atomic HDF5 `checkpoint` files.

## Runnable examples

All 17 scripts in `examples/` are self-contained and default to CPU. Run `python examples/hubbard_2d.py` from the repository root, or install `pip install '.[pyscf,tensor-network]'` to unlock chemistry and tensor-network examples.

| Task | Scripts | Optional extra |
| --- | --- | --- |
| Custom lattice & molecular ED with symmetry | [hubbard_2d.py](../examples/hubbard_2d.py) · [molecular_ed.py](../examples/molecular_ed.py) | — |
| RHF, UHF, GHF, and DHF molecular integrals | [qc_hamiltonian.py](../examples/qc_hamiltonian.py) | `pyscf` |
| Spin-adapted NNBF ground and excited states | [spin_adapted_vmc.py](../examples/spin_adapted_vmc.py) · [nes_sa_nnbf.py](../examples/nes_sa_nnbf.py) | `pyscf` |
| Autoregressive ground state (`Transformer`, `RNN`, `MPSRNN`) | [autoregressive_vmc.py](../examples/autoregressive_vmc.py) | `tensor-network` (`--model mps-rnn` only) |
| Hybrid TN + NN ground state | [tensor_network_vmc.py](../examples/tensor_network_vmc.py) | `tensor-network` |
| Real-time dynamics via FullSum TDVP and Monte Carlo tVMC | [tdvp.py](../examples/tdvp.py) · [tvmc.py](../examples/tvmc.py) | — |
| Custom Metropolis proposal rule and custom PyTorch ansatz | [custom_sampler.py](../examples/custom_sampler.py) · [custom_vmc.py](../examples/custom_vmc.py) | — |
| Explicit memory budgets and two-stage mixed precision | [memory_budget_vmc.py](../examples/memory_budget_vmc.py) · [mixed_precision_vmc.py](../examples/mixed_precision_vmc.py) | — |
| Finite-group symmetry projection & opt-in post-VMC refinement | [symmetry_projected.py](../examples/symmetry_projected.py) · [symmetry_projected_qc.py](../examples/symmetry_projected_qc.py) · [one_step_lanczos.py](../examples/one_step_lanczos.py) · [model_space_refinement.py](../examples/model_space_refinement.py) | — |

## Topic guides

### Hamiltonians and symmetry

| Topic | Guide |
| --- | --- |
| Spin, fermion, boson, and coupled lattice operators | [Custom Hamiltonians](hamiltonian.md) |
| RHF, UHF, GHF, and DHF Slater–Condon Hamiltonians and PySCF extraction | [Molecular Hamiltonians](molecular_local_energy.md) |
| Axial angular momentum ($L_z$, $J_z$), spinors, and Abelian double groups | [Axial angular momentum and Abelian double groups](symmetry.md) |

### Solvers, estimators, and runtime control

| Topic | Guide |
| --- | --- |
| Low-lying eigenpairs on CPU, single GPU, or multiple GPUs | [Sparse exact diagonalization](exact.md) |
| `exact`, `semistochastic`, and heat-bath `direct` local-energy estimators | [Batch local energy](local_energy.md) |
| Sector-aware Metropolis proposals, Born draws, and chain diagnostics | [Samplers](sampler.md) |
| Ground-state VMC, `MinSR` + `AdamW`, multi-GPU scaling, and checkpoints | [Variational Monte Carlo](vmc.md) |
| Overlap deflation, joint `NES`, guided/Born tuples, and Ritz statistics | [Excited states and multi-state VMC](excited_states.md) |
| Real- and imaginary-time FullSum TDVP, Monte Carlo tVMC, and quenches | [Time-dependent variational principle (TDVP / tVMC)](tdvp.md) |
| Per-rank workspace planning and row-sharded / implicit-dual `MinSR` | [Memory budgets](memory.md) |
| Console, in-memory, and JSONL logging plus atomic HDF5 restart | [Training logs and restart](logging.md) |

### Wavefunctions and numerical precision

| Topic | Guide |
| --- | --- |
| Built-in ansätze, `SpinAdaptedNNBF`, and `nqs_torch.wavefunction` adapters | [Wavefunction models and extension points](models.md) |
| Finite-group 1D symmetry projection (`SymmetryProjected`, recommended for lattice & QC symmetry sectors) | [Finite-group symmetry projection](symmetry_projected.md) |
| Opt-in single-state one-step Lanczos post-processing (`OneStepLanczos`) | [One-step Lanczos post-processing](one_step_lanczos.md) |
| Opt-in model-space Rayleigh–Ritz readout (`ModelSpaceRefinement`) | [Model-space refinement](model_space_refinement.md) |
| Region/role mixed precision, certified INT8 projection, and CUDA Graphs | [Wavefunction compute precision](precision.md) |
| `Transformer`, `RNN`, `MPSRNN`, `MLPPhase`, and counted-tree sampling | [Autoregressive wavefunctions](autoregressive.md) |
| `TensorNetworkWavefunction`, `NeuralTensorNetwork`, PEPS `boundary_chi`, and MPS sampling | [Tensor-network and hybrid wavefunctions](tensor_network.md) |

### Native GPU operators

| Topic | Guide |
| --- | --- |
| Prebuilt SM70/SM80/SM89 wheels, source builds, and batched LU / hashing kernels | [Optional CUDA operators](native_development.md) |
