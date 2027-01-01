# Documentation

[简体中文](zh/README.md) · [Installation](../README.md#installation)

`nqs.torch` is organized around four orthogonal layers that compose cleanly without framework boilerplate:

1. **Hamiltonians & symmetries (`HamiltonianDriver`, `Space`, `Q`)** — compile lattice, *ab initio* molecular, or relativistic spinor Hamiltonians under exact Abelian or double-group symmetries; one bra-row operator serves ED, VMC, multi-state `ExcitedVMC`, post-VMC readout, and `TDVP`.
2. **Wavefunctions (`torch.nn.Module`, `SymmetryProjected`)** — map `int64[B, L] -> logψ[B]` with spin-adapted backflow, autoregressive, tensor-network, symmetry-projected, or custom PyTorch models, plus external acceleration hooks via `nqs_torch.wavefunction`.
3. **Variational states & sampling (`FullSumState`, `MCState`, `MultiState`)** — pair exact enumeration, sector-preserving Metropolis / parallel tempering, or independent Born samplers with per-rank `MemoryPolicy` budgets and `PrecisionPolicy` controls.
4. **Drivers, solvers, & restart (`VMC`, `ExcitedVMC`, `TDVP`)** — combine `SR` / `MinSR` / `MatrixFreeSR` / `AdamSR` / `MARCH` natural gradients, RK time integrators, opt-in `OneStepLanczos` / `ModelSpaceRefinement` readout, structured `nqs_torch.logging`, and atomic HDF5 checkpoints.

## Runnable examples

All 24 standalone scripts in `examples/` run out of the box on CPU (and automatically use CUDA or `torchrun` multi-worker execution where supported). Run `python examples/hubbard_2d.py` from the repository root, or install `pip install '.[pyscf,tensor-network]'` for PySCF and `quimb` integrations.

| Scientific task | Standalone scripts | Optional extra |
| --- | --- | --- |
| Lattice & array-only molecular exact diagonalization | [hubbard_2d.py](../examples/hubbard_2d.py) · [molecular_ed.py](../examples/molecular_ed.py) | — |
| RHF, UHF, GHF, and relativistic DHF Hamiltonians from PySCF | [qc_hamiltonian.py](../examples/qc_hamiltonian.py) | `pyscf` |
| Spin-adapted `SpinAdaptedNNBF` ground-state VMC | [spin_adapted_vmc.py](../examples/spin_adapted_vmc.py) | `pyscf` |
| Multi-state excited VMC (`NES`, root-weighted `NES`, marginal Born `NES`, `JointPenalty`) | [nes_sa_nnbf.py](../examples/nes_sa_nnbf.py) · [weighted_nes.py](../examples/weighted_nes.py) · [marginal_nes.py](../examples/marginal_nes.py) · [nes_ablation.py](../examples/nes_ablation.py) · [joint_penalty.py](../examples/joint_penalty.py) | `pyscf` (`nes_sa_nnbf`, `weighted_nes`, or `--input FCIDUMP`) |
| Odd-electron Kramers doublets and marginal NES | [kramers_marginal_nes.py](../examples/kramers_marginal_nes.py) | `pyscf` for `--h2s` only |
| Finite-group symmetry projection (lattice momentum, `AbelianPG` & spin-flip) | [symmetry_projected.py](../examples/symmetry_projected.py) · [symmetry_projected_qc.py](../examples/symmetry_projected_qc.py) | — |
| Opt-in post-VMC refinement (`OneStepLanczos`, `ModelSpaceRefinement`) | [one_step_lanczos.py](../examples/one_step_lanczos.py) · [model_space_refinement.py](../examples/model_space_refinement.py) | — |
| Autoregressive ground-state VMC (`Transformer`, `RNN`, `MPSRNN`) | [autoregressive_vmc.py](../examples/autoregressive_vmc.py) | `tensor-network` (`--model mps-rnn` only) |
| Strictly spin-adapted `SpinAdaptedTransformer`, molecular Transformer, & AR Marginal NES / `DirectAR` | [spin_adapted_transformer.py](../examples/spin_adapted_transformer.py) · [molecular_transformer.py](../examples/molecular_transformer.py) · [ar_marginal_nes.py](../examples/ar_marginal_nes.py) | — |
| Hybrid `quimb` MPS × neural correlator VMC | [tensor_network_vmc.py](../examples/tensor_network_vmc.py) | `tensor-network` |
| Real-time quench dynamics (FullSum `TDVP` & Monte Carlo `tVMC`) | [tdvp.py](../examples/tdvp.py) · [tvmc.py](../examples/tvmc.py) | — |
| Custom PyTorch ansatz, custom Metropolis rule, & packed `@prepare_rows` | [custom_vmc.py](../examples/custom_vmc.py) · [custom_sampler.py](../examples/custom_sampler.py) · [custom_rows.py](../examples/custom_rows.py) | — |
| Explicit per-rank memory budgets & two-stage FP32 → FP64 refinement | [memory_budget_vmc.py](../examples/memory_budget_vmc.py) · [mixed_precision_vmc.py](../examples/mixed_precision_vmc.py) | — |

## Topic guides

### 1. Hamiltonians and symmetries

| Topic | Guide |
| --- | --- |
| Spin, fermion, boson, and coupled lattice operators via `HamiltonianDriver` | [Custom Hamiltonians](hamiltonian.md) |
| RHF, UHF, GHF, and DHF Slater–Condon Hamiltonians and PySCF extraction | [Molecular Hamiltonians](molecular_local_energy.md) |
| Axial angular momentum ($L_z$, $J_z$), spinors, and `AbelianDoubleGroup` | [Axial angular momentum and Abelian double groups](symmetry.md) |

### 2. Wavefunctions and symmetry projection

| Topic | Guide |
| --- | --- |
| Built-in ansätze, `SpinAdaptedNNBF` (`spin_quadrature`), `SpinAdaptedTransformer`, & `nqs_torch.wavefunction` | [Wavefunction models and extension points](models.md) |
| Finite-group 1D symmetry projection (`SymmetryProjected`, recommended for lattice & QC sectors) | [Finite-group symmetry projection](symmetry_projected.md) |
| `SpinAdaptedTransformer`, `Transformer`, `RNN`, `MPSRNN`, `AutoregressiveMixture`, & tree sampling | [Autoregressive wavefunctions](autoregressive.md) |
| `TensorNetworkWavefunction`, `NeuralTensorNetwork`, PEPS `boundary_chi`, and MPS sampling | [Tensor-network and hybrid wavefunctions](tensor_network.md) |

### 3. Solvers, VMC, excited states, dynamics, and post-processing

| Topic | Guide |
| --- | --- |
| Low-lying eigenpairs and finite-support observables on CPU, single GPU, or multi-GPU | [Sparse exact diagonalization](exact.md) |
| `exact`, `semistochastic`, `systematic`, and heat-bath `direct` local-energy estimators | [Batch local energy](local_energy.md) |
| Sector-aware Metropolis proposals, `ParallelTempering`, Born draws, and chain diagnostics | [Samplers](sampler.md) |
| Ground-state `VMC`, `SR` / `MinSR` / `MatrixFreeSR`, `AdamSR` / `MARCH` / `DIIS`, and CI-VMC | [Variational Monte Carlo](vmc.md) |
| Practical excited states: **Marginal NES**, `AutoregressiveBorn`, `DirectAR`, `OverlapPenalty`, & `JointPenalty` | [Excited states and multi-state VMC](excited_states.md) |
| KA-NNBF, paired volume sampling and pooled Ritz measurements | [Kramers doublets](kramers.md) |
| Independent scientific auditing (`vmc.audit`), block-jackknife CIs, gaps, & root tracking | [Independent scientific auditing](audit.md) |
| Opt-in single-state one-step Lanczos post-processing (`OneStepLanczos`) | [One-step Lanczos post-processing](one_step_lanczos.md) |
| Opt-in model-space Rayleigh–Ritz readout (`ModelSpaceRefinement`) | [Model-space refinement](model_space_refinement.md) |
| Real- and imaginary-time FullSum `TDVP`, Monte Carlo `tVMC`, and quenches | [Time-dependent variational principle (TDVP / tVMC)](tdvp.md) |

### 4. Runtime control, precision, checkpoints, and native kernels

| Topic | Guide |
| --- | --- |
| Per-rank workspace planning and row-sharded / implicit-dual `MinSR` | [Memory budgets](memory.md) |
| Region/role mixed precision, certified INT8 projection, and CUDA Graphs | [Wavefunction compute precision](precision.md) |
| Console, in-memory, and JSONL logging, plateau checks, and atomic HDF5 restart | [Training logs and restart](logging.md) |
| Prebuilt SM70/SM80/SM89 wheels, source builds, and batched LU / hashing kernels | [Optional CUDA operators](native_development.md) |
