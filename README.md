# nqs.torch

[简体中文](https://github.com/Yxwxwx/nqs.torch/blob/main/docs/zh/README.zh-CN.md) · [Documentation](https://github.com/Yxwxwx/nqs.torch/blob/main/docs/README.md) · [PyPI](https://pypi.org/project/nqs-torch/) · [License](https://github.com/Yxwxwx/nqs.torch/blob/main/LICENSE)

**nqs.torch** is a scientific PyTorch framework for **spin-adapted neural quantum states (NQS)**, **high-performance excited-state VMC**, sparse exact diagonalization (ED), and time-dependent variational dynamics (TDVP / tVMC) across lattice models and *ab initio* or relativistic quantum chemistry.

## Why nqs.torch

- **Two strictly spin-adapted neural quantum state routes.** Combine exact $SU(2)$ total-spin conservation with either backflow determinants (`SpinAdaptedNNBF`, featuring exact analytic singlet-embedding Gauss–Jacobi **`spin_quadrature`** for high-spin sectors without auxiliary orbitals) or causal autoregressive sampling (**`SpinAdaptedTransformer`**).
- **Practical excited-state VMC led by Marginal NES.** Optimize multiple low-lying roots jointly via **`NES(born_estimator="marginal")`** across both `SpinAdaptedNNBF` and autoregressive decoders (`AutoregressiveBorn` rejection / independence-MH sampling, `DirectAR`, and `coalesce_rows`), alongside `OverlapPenalty` and `JointPenalty`.
- **Independent scientific auditing (`vmc.audit(...)`).** Certify trained `VMC` and `ExcitedVMC` states in one call on fresh physical samples—returning Ritz energies, all excitation gaps, $\langle S^2\rangle$, block-jackknife Bonferroni confidence intervals, root tracking, and chain-mixing diagnostics.
- **Symmetry-first `block2`-style compilation & drop-in PyTorch composition.** Compile lattices and RHF/UHF/GHF/DHF integrals (`nqs_torch.pyscf`) under exact Abelian and double-group symmetries; any deterministic `torch.nn.Module` (`int64[batch, sites] -> logψ[batch]`) plugs into ED, VMC, `ExcitedVMC`, and `TDVP` without subclassing.
- **FP64 reference accuracy with measured GPU acceleration.** Default `float64` / `complex128` precision with dynamic `MemoryPolicy` workspace planning, bit-packed deduplication, Triton cofactors, CUDA subwarp complex LU, and prefix-tree attention—delivering **1.26–1.29×** on SA-NNBF VMC / Marginal NES, **1.84–1.89×** on SA-Transformer Marginal NES, and **3.59–3.88×** on complex Fourier SA-NNBF on 2× RTX 4090 D (FP64, Fe₂S₂).

## Quick start

### 1. *Ab initio* quantum chemistry (spin-adapted ground-state VMC + audit)

Extract active-space integrals via the public `nqs_torch.pyscf` interface (or pass NumPy/FCIDUMP arrays directly), enforce exact $SU(2)$ symmetry with `SpinAdaptedNNBF`, optimize with `MinSR` + `AdamW`, and certify on fresh physical samples with `vmc.audit(...)`:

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

model = SpinAdaptedNNBF(H.space, two_s=0, hidden_sizes=(64,), decomposition="spin_quadrature")
state = MCState(MetropolisSampler(H.space, n_chains=64), model, n_samples=1024, seed=42)
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
vmc = VMC(H, state=state, optimizer=optimizer, preconditioner=MinSR(diag_shift=1e-2))
vmc.run(100)

report = vmc.audit(n_samples=4096, seed=99, measure_spin=True)
print(
    "Audit E:",
    report.values[0],
    "±",
    report.half_widths[0],
    "ED:",
    H.diagonalize(k=1).eigenvalues.item(),
)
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

See all 24 complete runnable scripts in [`examples/`](https://github.com/Yxwxwx/nqs.torch/blob/main/docs/README.md#runnable-examples).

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

- **Spin-adapted & unrestricted neural backflow (`SpinAdaptedNNBF`, `NNBF`).** Configuration-dependent Slater determinants with `n_orbital_sets`, electron/hole duality, and exact analytic Gauss–Jacobi **`spin_quadrature`** (high-spin & singlet sectors with up to 2× fewer spin terms than real interpolation and no auxiliary orbitals), `"fourier"`, `"singlet_quadrature"`, `"real_interpolation"`, or `"projected_cp"`. ([SA-NNBF VMC](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/spin_adapted_vmc.py) · [Models guide](https://github.com/Yxwxwx/nqs.torch/blob/main/docs/models.md#real-spin-quadrature))
- **Spin-adapted & causal autoregressive decoders (`SpinAdaptedTransformer`, `Transformer`, `RNN`, `MPSRNN`, `AutoregressiveMixture`, `MLPPhase`).** Exact $SU(2)$ coherent Clebsch–Gordan autoregressive sampling (`SpinAdaptedTransformer`), four-state molecular Transformers with suffix symmetry masking, MPS-seeded recurrences, posterior mixtures, and IID / counted-tree sampling. ([Spin-adapted Transformer](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/spin_adapted_transformer.py) · [Molecular Transformer](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/molecular_transformer.py) · [Autoregressive VMC](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/autoregressive_vmc.py))
- **Finite-group 1D symmetry projection (`SymmetryProjected`).** Recommended wrapper projecting any single-state model onto 1D unitary irreps of lattice permutations, molecular orbital phases (`AbelianPG`), and $S_z = 0$ spin-flip parity with a single-forward pure-diagonal fast path. ([Lattice projection](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/symmetry_projected.py) · [QC projection](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/symmetry_projected_qc.py))
- **Tensor networks, hybrids, & custom hooks (`TensorNetworkWavefunction`, `ProductWavefunction`, `NeuralTensorNetwork`, `Slater`, `RBM`, `Jastrow`).** Differentiable `quimb` MPS/PEPS, open-PEPS `boundary_chi`, exact sector-projected MPS sampling, `symmray` block-sparse networks, and zero-subclassing `nqs_torch.wavefunction` adapters. ([Hybrid TN + NN VMC](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/tensor_network_vmc.py) · [Custom VMC](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/custom_vmc.py))

### Hamiltonians, excited states, auditing, & dynamics

- **Lattice, molecular, and relativistic Hamiltonians.** Compile custom multi-site operator strings or Slater–Condon Hamiltonians from RHF, UHF, GHF, and no-pair DHF integrals (`nqs_torch.pyscf`), or plug in external packed row providers via `@prepare_rows`. ([Hubbard](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/hubbard_2d.py) · [RHF/UHF/GHF/DHF](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/qc_hamiltonian.py) · [Custom rows](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/custom_rows.py))
- **Sparse exact diagonalization & batched local energy.** Solve low-lying eigenpairs on CPU (SciPy ARPACK) or single/multi-GPU (restarted block Rayleigh–Ritz) and evaluate $E_{\mathrm{loc}}(x)$ via `exact`, `semistochastic`, `systematic`, or heat-bath `direct` estimators. ([Molecular ED](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/molecular_ed.py) · [Local energy](https://github.com/Yxwxwx/nqs.torch/blob/main/docs/local_energy.md))
- **Excited states led by Marginal NES (`NES`, `DirectAR`, `OverlapPenalty`, `JointPenalty`).** Practical multi-state optimization via **Marginal NES** (`NES(born_estimator="marginal")`, supporting `SpinAdaptedNNBF` and `SpinAdaptedTransformer` with `AutoregressiveBorn` rejection / independence-MH sampling, `DirectAR`, `coalesce_rows`, and weighted roots), plus sequential deflation, `JointPenalty`, and opt-in `OneStepLanczos` / `ModelSpaceRefinement` readout. ([Marginal NES](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/marginal_nes.py) · [AR Marginal NES & DirectAR](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/ar_marginal_nes.py) · [Weighted NES](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/weighted_nes.py) · [NES](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/nes_sa_nnbf.py) · [Joint penalty](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/joint_penalty.py))
- **Independent scientific auditing (`vmc.audit`, `audit_subspace`).** Frozen-parameter Ritz spectra, excitation gaps, $\langle S^2\rangle$, block-jackknife covariance and joint Bonferroni intervals, root tracking (`reference_states`), mixing diagnostics, and optional raw observation retention. ([Independent auditing guide](https://github.com/Yxwxwx/nqs.torch/blob/main/docs/audit.md))
- **Ground-state VMC, TDVP / tVMC, & runtime control.** Combine Metropolis, `ParallelTempering`, or autoregressive samplers with `SR` / `MinSR` / `MatrixFreeSR` / `AdamSR` / `MARCH` / `DIIS`, projective McLachlan `TDVP` / `tVMC`, `MemoryPolicy`, `PrecisionPolicy`, `runtime_info()`, and transactional HDF5 checkpoints. ([Memory budgets](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/memory_budget_vmc.py) · [Mixed precision](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/mixed_precision_vmc.py) · [TDVP](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/tdvp.py) · [tVMC](https://github.com/Yxwxwx/nqs.torch/blob/main/examples/tvmc.py))

## Documentation

Explore tutorials, all 24 runnable examples, and topic guides in [docs/README.md](https://github.com/Yxwxwx/nqs.torch/blob/main/docs/README.md) (English) and [docs/zh/README.md](https://github.com/Yxwxwx/nqs.torch/blob/main/docs/zh/README.md) (简体中文).
