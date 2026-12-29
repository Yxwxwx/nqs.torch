# nqs.torch

[简体中文](https://github.com/Yxwxwx/nqs.torch/blob/main/docs/zh/README.zh-CN.md) · [Documentation](https://github.com/Yxwxwx/nqs.torch/blob/main/docs/README.md) · [PyPI](https://pypi.org/project/nqs-torch/) · [License](https://github.com/Yxwxwx/nqs.torch/blob/main/LICENSE)

**nqs.torch** is a PyTorch library for neural quantum states (NQS), sparse exact diagonalization (ED), ground- and excited-state variational Monte Carlo (VMC), and time-dependent variational dynamics (TDVP / tVMC) across lattice models and *ab initio* or relativistic quantum chemistry.

## Why nqs.torch

- **Symmetry-first Hamiltonian compilation.** Following `block2`'s driver design, `HamiltonianDriver` compiles custom spin/fermion/boson lattices and RHF, UHF, GHF, or relativistic no-pair DHF molecular integrals under exact Abelian (`U1`, `U1Fermi`, `Zk`, `AbelianPG`, `LZ`, `JZ`) and `AbelianDoubleGroup` symmetries. One `Hamiltonian` supplies bra rows to ED, VMC, multi-state `ExcitedVMC`, and `TDVP`.
- **Drop-in PyTorch composition.** Hilbert spaces, Hamiltonians, wavefunctions, samplers, local-energy estimators, natural-gradient solvers, and time integrators are orthogonal building blocks. Any deterministic `torch.nn.Module` mapping `int64[batch, sites] -> logψ[batch]` works without framework subclassing; optional neighbor/trajectory caches attach externally via `nqs_torch.wavefunction` and `nqs_torch.hamiltonian`.
- **Reference accuracy with automatic hardware scaling.** Calculations default to `float64` / `complex128` with per-rank `MemoryPolicy` workspace planning. Bit-packed configuration deduplication, heat-bath `direct` and `semistochastic` local energies, multi-GPU sharded `MinSR`, opt-in mixed precision, and CUDA Graph replay activate lazily by capability while preserving portable PyTorch reference paths.

## Quick start

### 1. *Ab initio* quantum chemistry (spin-adapted ground-state VMC)

Extract active-space integrals from PySCF (or pass NumPy/FCIDUMP arrays directly), enforce exact $SU(2)$ singlet symmetry ($S = 0$) with `SpinAdaptedNNBF`, and optimize with `MinSR` + `AdamW`:

```python
import torch
from pyscf import gto, scf

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import VMC
from nqs_torch.models import SpinAdaptedNNBF
from nqs_torch.optimizer import MinSR
from nqs_torch.pyscf import get_rhf_integrals
from nqs_torch.sampler import MetropolisSampler
from nqs_torch.vqs import MCState

mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="6-31g", verbose=0)
mf = scf.RHF(mol).run()
ncas, n_elec, ms2, ecore, h1e, g2e, orb_sym = get_rhf_integrals(mf, g2e_symm=8)

driver = HamiltonianDriver()
driver.set_symmetry_groups("U1Fermi", "U1")
driver.initialize_system(ncas, target=driver.Q(n_elec, ms2))
H = driver.get_qc_hamiltonian(h1e=h1e, g2e=g2e, ecore=ecore)

model = SpinAdaptedNNBF(H.space, two_s=0, hidden_sizes=(64,))
state = MCState(MetropolisSampler(H.space, n_chains=64), model, n_samples=1024, seed=42)
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
VMC(H, state=state, optimizer=optimizer, preconditioner=MinSR(diag_shift=1e-2)).run(100)

print("VMC:", state.expect(H).real.item(), "ED:", H.diagonalize(k=1).eigenvalues.item())
```

### 2. Custom lattice Hamiltonian with any PyTorch `nn.Module`

Compile local operators with `expr_builder()` (no extra dependencies) and optimize a plain PyTorch module—or pass the same `H` to `H.diagonalize(...)`, `ExcitedVMC`, or `TDVP`:

```python
import numpy as np
import torch
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import VMC
from nqs_torch.sampler import MetropolisSampler
from nqs_torch.vqs import MCState

L = 6
driver = HamiltonianDriver()
driver.set_symmetry_groups()
driver.initialize_system(L)
ops = {"": np.eye(2), "X": np.array([[0.0, 1.0], [1.0, 0.0]]), "Z": np.diag([1.0, -1.0])}
driver.ghamil = driver.get_custom_hamiltonian([[(driver.Q(), 2)]] * L, [ops] * L)
bonds = [j for i in range(L) for j in (i, (i + 1) % L)]
H = driver.get_hamiltonian(
    driver.expr_builder().add_term("ZZ", bonds, -0.5).add_term("X", range(L), -1.0).finalize()
)


class Wavefunction(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(L, 32), nn.SiLU(), nn.Linear(32, 1)).double()

    def forward(self, x):
        return self.net(2.0 * x.double() - 1.0).squeeze(-1)


model = Wavefunction()
state = MCState(MetropolisSampler(H.space, n_chains=16), model, n_samples=256, seed=42)
vmc = VMC(H, state=state, optimizer=torch.optim.Adam(model.parameters(), lr=0.01))
vmc.run(10)
print(state.expect(H).real.item())
```

See the complete runnable scripts in [`examples/`](https://github.com/Yxwxwx/nqs.torch/blob/main/docs/README.md#runnable-examples).

## Requirements

- Python 3.12 and PyTorch `>=2.12,<3`
- A compatible NVIDIA driver for GPU execution; a CUDA Toolkit is required only when compiling the optional native CUDA extension from source

## Installation

```bash
pip install nqs-torch
```

Enable Triton GPU kernels with `cuda`, or pin the validated V100 (SM70) runtime (`torch==2.14.1+cu126`) on Linux x86-64 with `cu126`:

```bash
pip install 'nqs-torch[cuda]'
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

### Wavefunctions & symmetry projection

All wavefunctions consume `int64[batch, sites]` configurations and return $\log\psi(x)$ (`float64` for positive states or `complex128` $\log|\psi(x)| + i\phi(x)$).

- **Spin-adapted & unrestricted neural backflow (`SpinAdaptedNNBF`, `NNBF`).** Configuration-dependent Slater determinants with multi-orbital-set expansions (`n_orbital_sets`), electron/hole duality, and exact Fourier, Gauss–Jacobi `spin_quadrature`, Gauss–Legendre `singlet_quadrature`, `real_interpolation`, or `projected_cp` Clebsch–Gordan spin eigenfunctions. ([SA-NNBF VMC](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/spin_adapted_vmc.py))
- **Finite-group 1D symmetry projection (`SymmetryProjected`).** Recommended wrapper projecting any single-state model onto 1D unitary irreps of lattice translations/point groups, molecular orbital phases (`AbelianPG`), and $S_z = 0$ spin-flip parity with a single-forward pure-diagonal fast path. ([Lattice projection](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/symmetry_projected.py) · [QC projection](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/symmetry_projected_qc.py))
- **Autoregressive decoders (`Transformer`, `RNN`, `MPSRNN`, `Autoregressive`, `AutoregressiveMixture`, `MLPPhase`).** Causal Born factorizations with dynamic-programming Abelian symmetry masking, MPS-seeded recurrences, posterior mixtures, and autocorrelation-free IID or counted-tree sampling. ([Autoregressive VMC](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/autoregressive_vmc.py))
- **Tensor networks & hybrids (`TensorNetworkWavefunction`, `ProductWavefunction`, `NeuralTensorNetwork`).** Differentiable `quimb` MPS/PEPS, multiplicative TN × NN correlators, attention-corrected tensors, open-PEPS `boundary_chi` contraction, exact sector-projected MPS sampling, and `symmray` block-sparse networks. ([Hybrid TN + NN VMC](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/tensor_network_vmc.py))
- **Reference ansätze & zero-subclassing hooks (`Slater`, `MultiSlater`, `RBM`, `Jastrow`).** Built-in reference states plus external adapter dispatch via `nqs_torch.wavefunction`. ([Wavefunctions guide](https://github.com/Yxwxwx/nqs.torch/blob/main/docs/models.md) · [Custom VMC](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/custom_vmc.py))

### Hamiltonians, solvers, excited states, & dynamics

- **Lattice, molecular, and relativistic Hamiltonians.** Compile custom multi-site operator strings or Slater–Condon Hamiltonians from RHF, UHF, GHF, and no-pair DHF integrals, or plug in external packed row providers via `@prepare_rows`. ([Hubbard](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/hubbard_2d.py) · [RHF/UHF/GHF/DHF](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/qc_hamiltonian.py) · [Custom rows](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/custom_rows.py))
- **Sparse exact diagonalization & batched local energy.** Solve low-lying eigenpairs on CPU (SciPy ARPACK) or single/multi-GPU (restarted block Rayleigh–Ritz) and evaluate $E_{\mathrm{loc}}(x)$ via `exact`, `semistochastic`, `systematic`, or heat-bath `direct` estimators. ([Molecular ED](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/molecular_ed.py) · [Local energy](https://github.com/Yxwxwx/nqs.torch/blob/main/docs/local_energy.md))
- **Ground-state VMC, natural gradients, & runtime control.** Combine customizable Metropolis, parallel-tempering, or autoregressive samplers with `SR`, `MinSR`, `MatrixFreeSR`, coupled `AdamSR` / `MARCH`, and `DIIS`, backed by `MemoryPolicy` budgets, opt-in mixed precision, and atomic HDF5 checkpoints. ([Memory budgets](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/memory_budget_vmc.py) · [Mixed precision](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/mixed_precision_vmc.py) · [Custom sampler](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/custom_sampler.py))
- **Excited states (`NES`, `OverlapPenalty`, `JointPenalty`) & post-VMC readout.** Compute low-lying spectra via sequential deflation, equal-weight / root-weighted / marginal-Born Natural Excited States (`NES`), or `JointPenalty`, with block-jackknife `estimate_subspace` diagnostics and opt-in frozen-state `OneStepLanczos` and `ModelSpaceRefinement` (`MSR`) post-processing. ([NES](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/nes_sa_nnbf.py) · [Weighted NES](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/weighted_nes.py) · [Marginal NES](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/marginal_nes.py) · [Joint penalty](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/joint_penalty.py) · [Lanczos](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/one_step_lanczos.py) · [MSR](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/model_space_refinement.py))
- **Real- and imaginary-time TDVP / tVMC.** Integrate projective McLachlan dynamics under static, smooth $H(t)$, or quenched Hamiltonians on `FullSumState` (adaptive RK23/RK45) or `MCState` (`ResampleEachStage`, `ReweightWithinStep`) with isolated measurement RNG streams. ([TDVP](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/tdvp.py) · [tVMC](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/tvmc.py))

## Documentation

Explore tutorials, example recipes, and topic guides in [docs/README.md](https://github.com/Yxwxwx/nqs.torch/blob/main/docs/README.md) (English) and [docs/zh/README.md](https://github.com/Yxwxwx/nqs.torch/blob/main/docs/zh/README.md) (简体中文).
