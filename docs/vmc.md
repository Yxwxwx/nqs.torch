# Variational Monte Carlo

[简体中文](zh/vmc.md) · [Documentation](README.md)

`VMC` optimizes [backflow](models.md), [symmetry-projected](symmetry_projected.md), [autoregressive](autoregressive.md), [tensor-network / hybrid](tensor_network.md), and custom PyTorch wavefunctions by composing a `Hamiltonian`, a variational state (`MCState` or `FullSumState`), a `LocalEnergyEstimator`, an optional natural-gradient preconditioner (`SR`, `MinSR`, `MatrixFreeSR`, or coupled `AdamSR` / `MARCH`), and any PyTorch optimizer.

## Quick start (`MinSR` + `AdamW`)

```python
import numpy as np
import torch
from nqs_torch import HamiltonianDriver
from nqs_torch.driver import VMC
from nqs_torch.models import SpinAdaptedNNBF
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import MetropolisSampler
from nqs_torch.vqs import MCState

# 2-orbital H₂ STO-3G (0.74 Å) active space from arrays (or extract from PySCF)
h1e = np.diag([-1.2533097866459775, -0.4750688487721778])
g2e = np.array(
    [0.6747559268144483, 0.0, 0.181210462015197, 0.6637114013508135, 0.0, 0.6976515044904626]
)
driver = HamiltonianDriver()
driver.set_symmetry_groups("U1Fermi", "U1")
driver.initialize_system(2, target=driver.Q(2, 0))
H = driver.get_qc_hamiltonian(h1e=h1e, g2e=g2e, ecore=0.7151043390810812)

model = SpinAdaptedNNBF(H.space, two_s=0, hidden_sizes=(32,))
state = MCState(MetropolisSampler(H.space, n_chains=32), model, n_samples=512, seed=42)
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
vmc = VMC(H, state=state, optimizer=optimizer, preconditioner=MinSR(diag_shift=1e-2))
vmc.run(n_steps=20)
```

At each iteration, `MinSR` solves for the sample-space natural-gradient direction and writes it into parameter `.grad` fields so `AdamW` (or `SGD` / `BoundedSGD`) applies momentum, adaptive scaling, or step clipping seamlessly. Omit `preconditioner` for first-order variational gradients, or see [Born NES](excited_states.md#born-nes-with-minsr-and-adamw) for the multi-state counterpart.

`LocalEnergyEstimator()` defaults to [exact local energy](local_energy.md); for long weak tails, pass `LocalEnergyEstimator(method="semistochastic", threshold=1e-3, n_draws=256)` or `method="direct"`. Outside the driver loop, `state.expect(H)` estimates $\langle H\rangle$ and `state.expect_and_grad(H)` evaluates the real-parameter variational force:

$$\nabla_\theta E = 2\,\mathrm{Re}\,\mathbb{E}\!\left[\bigl(E_{\mathrm{loc}}(x) - \langle E_{\mathrm{loc}}\rangle\bigr)^*\,\nabla_\theta \log\psi_\theta(x)\right].$$

## State lifecycle and selected-determinant subspaces

### `MCState` batch caching and views

Using `state = MCState(sampler, model, n_samples=4096, n_discard_per_chain=16, seed=42)`:

- **Lazy zero-copy views.** Accessing `state.samples` triggers a draw on demand, returning `[n_chains, steps_per_chain, L]` in `(chain, time, site)` order for complete Metropolis sweeps or flat `[B, L]` rows for independent samplers. `state.sample_batch` exposes the underlying `SampleBatch` (`configurations`, `weights`, `counts`, `chain_ids`, `time_ids`, and cached `log_psi`).
- **Automatic invalidation.** `estimate`, `expect`, `expect_and_grad`, and [`sampling_statistics`](sampler.md) reuse the current batch. Parameter/buffer updates, `n_samples` changes, `state.sample()`, and each `VMC` step draw a fresh batch automatically; `state.reset(chains=True)` restarts Markov chains as well.
- **Repeated observations (`counts` vs `weights`).** `SampleBatch(x, counts=c)` treats multiplicities as independent draws (taking separate weak-tail draws in stochastic `local_energy`), whereas `SampleBatch(unique_x, weights=c.double())` shares one evaluation per unique row.

### `FullSumState` and selected-determinant CI supervision

For small sectors, `FullSumState(H.space, model)` sums all basis configurations deterministically. For larger spaces with a known selected-CI determinant support `rows` (`int64[D, L]`, replicated identically across ranks), restrict evaluation to that subspace via `FullSumState(H.space, model, configurations=rows, max_row_entries=bound)` (`bound` caps total off-diagonal connections per bra before subspace projection).

To warm-start a wavefunction against real or complex CI coefficients `coeffs` on `rows` (including phase and movable nodes), minimize $1 - |\langle\psi_{\mathrm{CI}}|\psi_\theta\rangle|^2 / (\|\psi_{\mathrm{CI}}\|^2\|\psi_\theta\|^2)$ via `loss, grads = state.infidelity_and_grad(coeffs)` before switching to an unrestricted `MCState` for VMC.

## Natural-gradient preconditioners and coupled optimizers

| Solver / optimizer | System solved | When to use |
| --- | --- | --- |
| `SR` | $P \times P$ parameter-space QGT (dense Cholesky or design-only `solver="lsmr"`, optional `layer_groups`) | Moderate parameter counts ($P \lesssim N_s$) |
| `MinSR` | $N_s \times N_s$ sample-space Gram (`"replicated"` Cholesky, `"refine32"`, multi-GPU `"sharded"` CG, or zero-Gram implicit dual CG) | Overparameterized neural ansätze ($P \gg N_s$) |
| `MatrixFreeSR` | Parameter-space CG via chunked JVP/VJP products (plus amortized Rademacher trace probes via `.propose_damping(...)`) | Large $P$ and large $N_s$ without dense $B \times P$ or $P \times P$ storage |
| `AdamSR` / `MARCH` | Coupled two-solve momentum + preconditioned residual natural-gradient optimizers | Single-state real MC training where one instance acts as both `optimizer` and `preconditioner` |
| `BoundedSGD` / `DIIS` / `RayleighMatrices` | Global L2 displacement cap; post-step parameter extrapolation; dense small-model RGN / Linear Method (`[ψ, ∂ψ]`) | Step-norm control, late-stage plateau acceleration, or compact variational manifolds |

- **Damping, `phase_scale`, and residual checks.** `SR`, `MinSR`, and `MatrixFreeSR` support `damping_mode="absolute"` (default $\lambda = \text{diag\_shift}$) and `"relative"` ($\lambda = \text{diag\_shift}\,\mathrm{tr}(X^\top X)/N$), [split amplitude/phase target rates (`phase_scale`)](autoregressive.md#stabilizing-early-sign-and-amplitude-training), and explicit `memory_budget_bytes` caps. Eligible `NNBF` / `SpinAdaptedNNBF` layers assemble distributed `MinSR` Grams from factored activations and sensitivities without materializing per-sample parameter Jacobians, and optional `MinSR(solver="refine32")` accelerates large replicated real solves via FP32 Cholesky iterative refinement verified against strict FP64 residuals (falling back automatically to FP64 on any rank rejection).
- **Coupled `AdamSR` and `MARCH` (real single-state MC).** Pass the **same** instance to both `optimizer=` and `preconditioner=`:

```python
from nqs_torch.optimizer import MARCH, AdamSR, MinSR

adam_sr = AdamSR(
    model.parameters(),
    lr=0.02,
    vanilla=MinSR(1e-3),
    correction=MinSR(0.1, damping_mode="relative"),
    max_norm=1.0,
)
vmc = VMC(H, state=state, optimizer=adam_sr, preconditioner=adam_sr)

# Or single-state MARCH with trust-region rate min(lr, norm_constraint / ||d||^2):
march = MARCH(model.parameters(), lr=0.05, solver=MinSR(1e-2), norm_constraint=0.1)
vmc_march = VMC(H, state=state, optimizer=march, preconditioner=march)
```

- **Post-step `DIIS` and small-model `RayleighMatrices`.** Construct `mixer = DIIS(flat_params, history=5, beta=0.01)` from `nqs_torch.optimizer` to extrapolate replicated real parameter vectors after committed updates, or build `p = RayleighMatrices.from_actions(B, HB, parallel=parallel)` on `B = [psi, dpsi]` to take dense `p.rgn()` or `p.linear_method()` steps on small real models.

## Hybrid CI–VMC and stochastic PT2 diagnostics

- **Joint CI + neural Ritz gradient (`ci_vmc_gradient`).** Given a [`SparseBasis`](model_space_refinement.md) of reference CI columns and Born samples from a full-support neural state, `nqs_torch.estimator.ci_vmc_gradient(H, model, samples, ci, parallel=parallel)` returns the lowest generalized Ritz energy and parameter gradients of the combined `[CI, ψ_θ]` subspace.
- **Unbiased second-order perturbative estimate (`stochastic_pt2`).** `nqs_torch.estimator.stochastic_pt2(local_energy, diagonal, weights, replica=second_eloc, reference=e0, project=True, parallel=parallel)` estimates the real Epstein–Nesbet / second-order energy correction using conditionally independent local-energy replicas on the same configurations and an independent reference energy `e0`.

## Multi-GPU execution and atomic HDF5 checkpoints

Launch one process per GPU, initialize `torch.distributed`, and pass a shared `SampleParallel(group)` to `MCState` (`MCState.n_samples` sets the **global** sample count across ranks; `MetropolisSampler.n_chains` sets the **per-rank** chain count).

Call `save_checkpoint(vmc, "state.chk", fingerprint=key)` and `load_checkpoint(vmc, "state.chk", fingerprint=key)` from `nqs_torch.checkpoint` across all ranks to persist and restore parameters, optimizer moments, iteration counters, walker chains, and per-rank RNG streams atomically (use `load_model_state(path)` to import weights alone). See [Training logs and restart](logging.md) and opt-in post-VMC readout via [`OneStepLanczos`](one_step_lanczos.md) and [`ModelSpaceRefinement`](model_space_refinement.md).

---

Related: [SA-NNBF VMC](../examples/spin_adapted_vmc.py) · [Custom VMC](../examples/custom_vmc.py) · [Autoregressive VMC](../examples/autoregressive_vmc.py) · [Memory budgets](memory.md) · [Wavefunction compute precision](precision.md) · [One-step Lanczos](one_step_lanczos.md) · [Model-space refinement](model_space_refinement.md)
