# Variational Monte Carlo

[简体中文](zh/vmc.md) · [Documentation](README.md)

`VMC` optimizes [backflow](models.md), [autoregressive](autoregressive.md), [tensor-network / hybrid](tensor_network.md), and custom PyTorch wavefunctions by composing a `Hamiltonian`, a variational state (`MCState` or `FullSumState`), a `LocalEnergyEstimator`, an optional natural-gradient preconditioner (`SR`, `MinSR`, or `MatrixFreeSR`), and any standard PyTorch optimizer.

## MinSR with AdamW

Start from the Hamiltonian `H` and `model` in [examples/spin_adapted_vmc.py](../examples/spin_adapted_vmc.py):

```python
import torch
from nqs_torch.driver import VMC
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import MetropolisSampler
from nqs_torch.vqs import MCState

sampler = MetropolisSampler(H.space, n_chains=32)
state = MCState(sampler, model, n_samples=512, seed=42)
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
vmc = VMC(H, state=state, optimizer=optimizer, preconditioner=MinSR(diag_shift=1e-2))
vmc.run(n_steps=20)
```

At each iteration, `MinSR` solves for the sample-space natural-gradient direction and assigns it to parameter `.grad` fields so `AdamW` (or `SGD` / `BoundedSGD`) applies momentum, adaptive scaling, or step clipping seamlessly. Omit `preconditioner` for first-order variational gradients, or see [Born NES](excited_states.md#born-nes-with-minsr-and-adamw) for the multi-state counterpart.

`LocalEnergyEstimator()` defaults to [exact local energy](local_energy.md); for Hamiltonians with long weak tails, pass `LocalEnergyEstimator(method="direct", threshold=0.01, n_draws=100)`. Outside the driver loop, `state.expect(H)` estimates $\langle H\rangle$ and `state.expect_and_grad(H)` evaluates the real-parameter variational force for real or complex wavefunctions:

$$\nabla_\theta E = 2\,\mathrm{Re}\,\mathbb{E}\!\left[\bigl(E_{\mathrm{loc}}(x) - \langle E_{\mathrm{loc}}\rangle\bigr)^*\,\nabla_\theta \log\psi_\theta(x)\right].$$

For small symmetry sectors, `FullSumState(H.space, model)` sums all basis configurations deterministically (omit `estimator` and `preconditioner` when pairing `FullSumState` with ground-state `VMC`).

## Inspecting batches and state lifecycle

Using `state = MCState(sampler, model, n_samples=4096, n_discard_per_chain=16)` (see [examples/custom_sampler.py](../examples/custom_sampler.py); legacy `(model, sampler)` positional order is also accepted, and keyword arguments are recommended whenever a custom sampler is itself callable):

- **Lazy zero-copy views.** Accessing `state.samples` triggers a draw on demand. With 16 chains and 4,096 samples on one rank, `state.samples` returns a zero-copy `[16, 256, L]` view in `(chain, time, site)` order; partial final sweeps or independent samplers return flat `[B, L]` rows. `state.sample_batch` exposes the underlying `SampleBatch` (`configurations`, `weights`, `counts`, `chain_ids`, `time_ids`, and cached `log_psi`; counted-tree AR batches store unique rows with integer `counts`).
- **Shared batch cache and invalidation.** `estimate`, `expect`, `expect_and_grad`, and [sampling diagnostics](sampler.md) reuse the current batch (stochastic local-energy tails still draw fresh weak events). Calling `state.sample()` forces a new batch, as does every `VMC` step. `state.reset()` drops the cached batch while keeping persistent chains; `state.reset(chains=True)` restarts chains as well. Standard PyTorch parameter/buffer mutations or `n_samples` changes invalidate the batch automatically—call `state.reset()` manually only if you mutate untracked Python closures, hooks, or external rule state (custom samplers can expose an immutable `sampling_key` property).
- **Distributed consistency.** `state.n_samples_per_rank` reports local draws prior to count compression. In multi-rank runs, read batches in the same order across all ranks so group redraws stay synchronized.

## Samplers and natural-gradient preconditioners

### Sampling strategies

See [Samplers](sampler.md) for initial chain placement, proposal construction, lattice bond rules, and `sampling_statistics` diagnostics:

- **Persistent Markov chains (`MetropolisSampler`).** Chains carry across parameter updates, refreshing $\log\psi$ at current weights before proposing moves (`n_discard` governs cold burn-in; `n_rethermalize` discards extra sweeps per update, defaulting to `0`; `n_discard_per_chain` overrides per-draw discard on `MCState`). Pass an ordered tuple `rule=(local, local, jump)` for sequential per-move Hastings tests (`sweep_size=3`), or `CompositeRule` for random per-attempt selection.
- **Repeated observations (`counts` vs `weights`).** `SampleBatch(x, counts=c)` treats multiplicities as independent observations (drawing separate weak-tail samples in stochastic `local_energy`), whereas `SampleBatch(unique_x, weights=c.double())` shares one local-energy draw per distinct row while preserving unweighted chain ordering for autocorrelation analysis.
- **Independent Born draws (`AutoregressiveSampler`).** Causal decoders and chain-ordered dense open-boundary MPS draw uncorrelated configurations directly from $|\psi(x)|^2$, sharing log-derivative evaluations across repeated centers via globally normalized multiplicity weights.

### Natural-gradient preconditioners (`SR`, `MinSR`, `MatrixFreeSR`)

For explicit single-state MC loops, call `fixed, pending = solver.propose_damping(model, estimate, step=committed, state=cache, parallel=parallel)` on a relative `MatrixFreeSR`. Start with `cache=None`. Use `fixed.direction` on the same batch and persist `pending` only after the optimizer succeeds. The default eight Rademacher probes refresh every ten committed updates and use geometric smoothing. Reset the cache when changing the model or sampling measure. The ordinary relative solve still computes the exact trace.

| Preconditioner | Linear system solved | Target regime |
| --- | --- | --- |
| `SR` | Dense $P \times P$ parameter-space quantum geometric tensor | Moderate parameter counts ($P \lesssim N_s$) |
| `MinSR` | Sample-space $N_s \times N_s$ Gram system (replicated Cholesky, multi-GPU row-sharded CG, or zero-Gram implicit dual CG) | Overparameterized networks ($P \gg N_s$) |
| `MatrixFreeSR` | Parameter-space conjugate gradients via chunked JVP/VJP products | Large $P$ and large $N_s$ without dense $B \times P$ or $P \times P$ matrices |

The default `damping_mode="absolute"` keeps the original diagonal shift. With `damping_mode="relative"`, all three solvers use $\lambda=\text{diag_shift}\,\mathrm{tr}(X^T X)/N$ for the weighted design $X$. $N$ counts global input samples after any coalescing, before splitting complex rows or expanding a multi-state residual. Matrix-free solves compute the exact trace one coordinate at a time, which adds one metric product per parameter. This mode is expensive for large models.

To solve independent blocks, use e.g. `SR(layer_groups=((0, 2), (1,)), damping_mode="relative")`. Indices enumerate trainable tensors in model order, skipping frozen tensors. Include each exactly once. Each block has its own trace and uses parameter space for at most $N$ coordinates and sample space otherwise. The latter requires a Euclidean target. The residual is the maximum over blocks. This approximation discards cross-block correlations and generally changes the update.

All three solvers accept `phase_scale` for [split amplitude/phase target rates](autoregressive.md#stabilizing-early-sign-and-amplitude-training) and workspace caps (`memory_budget_bytes`, or `linearization_budget_bytes` on `MatrixFreeSR`), reporting primal `step.solver_residual` (and `solver_dual_residual` for CG `MinSR`). Eligible `NNBF` and `SpinAdaptedNNBF` layers factor log derivatives into layer activations and backpropagated sensitivities so distributed `MinSR` assembles global cross-rank Gram matrices without materializing per-sample parameter gradients, while `MatrixFreeSR` reuses Slater adjoints across CG iterations. `VMC` validates update finiteness before and after `optimizer.step()`, raising immediately if parameters become nonfinite (restore the last persisted checkpoint to continue).

Choose `SR(solver="lsmr", tolerance=1e-8, max_steps=100)` to solve directly on the weighted design with linear iteration storage, also within each requested group. The design is materialized but the Gram matrix is omitted. The target must be available and satisfy $X^T y=g$. Convergence is verified against the true normal-equation residual. The lower-level `nqs_torch.optimizer.solver.lsmr` accepts operators and an optional `initial_guess`. Its penalty stays centered on zero during a warm start. A failed solve raises before any update.

For real, replicated MinSR with absolute damping on RTX 4090 D, the solver can reduce the Cholesky dimension when the centered derivative Gram has enough repeated rows. It solves for each group sum and restores differences in the individual right-hand sides through the diagonal shift. The residual is measured on the full system. If any rank rejects the result, all ranks retry the original solve. Deterministic mode retains the full factorization.

To opt into iterative refinement, set `MinSR(solver="refine32")` with the default `gram_storage="replicated"` and `preconditioner="auto"`. On Ada SM89 with 3,072–22,528 fully replicated real equations, each worker can build a disposable FP32 Cholesky factor. The solve accumulates corrections and measures the relative residual of the shifted system in FP64. It accepts at most `min(max_steps, 8)` corrections and requires a residual at most `min(2e-13, 0.01 * tolerance)`. A failed factorization, stalled residual or declined solve on any rank triggers an FP64 solve on every rank. The usual parameter-space check still applies. The solver retains the full FP64 fallback budget. Other sizes, root-only solves, deterministic execution and protected initial updates keep the FP64 path. The default solver remains `"cholesky"`.

### Single-state AdamSR

Use one instance in both roles with a sampled state, real log derivatives and real local energies. Its single parameter group must follow model order.

```python
from nqs_torch.optimizer import AdamSR, MinSR

adam = AdamSR(
    state.model.parameters(),
    lr=0.02,
    vanilla=MinSR(1e-3),
    correction=MinSR(0.1, damping_mode="relative"),
    rhs_scale=2.0,
    max_norm=1.0,
)
vmc = VMC(H, state=state, optimizer=adam, preconditioner=adam)
vmc.step()
```

The first solve fits $y=\text{rhs_scale}\sqrt{w}(E_L-\bar E)$ to the weighted, centered design $X$. Use `rhs_scale=1.0` for a covariance target or the default `2.0` for the energy gradient. Moments use the full first direction. After bias correction, $D_{ii}=1/(\hat v_i^{1/4}+\epsilon)$ and the second solve fits $y-X\hat m$ using $XD$. Only $\hat m+Dz$ is clipped to `max_norm`, before multiplying by `lr`. The optional limit schedule divides the bound by $1+\max(t-\mathrm{norm\_delay},0)/\mathrm{norm\_decay\_steps}$ starting at $t=1$.

Each stage accepts `SR` or `MinSR` with an explicit byte budget. For grouped AdamSR use `SR` with identical `layer_groups` in both stages. The design matrix is materialized. Checkpoints retain committed moments and step count. Calling `zero_grad()` or restoring a checkpoint discards any pending proposal. Each `step()` requires a fresh successful solve.

## Multi-GPU execution and atomic HDF5 checkpoints

Launch one process per GPU, initialize a `torch.distributed` group, and pass the shared `SampleParallel(group)` instance to both `MCState` and `MetropolisSampler` with identical initial model weights on all ranks:

- `MCState.n_samples` sets the **global** sample count summed across ranks; `MetropolisSampler.n_chains` sets the **per-rank** chain count.
- Each rank maintains independent sampler and estimator RNG streams while reducing energy statistics, centered residuals, and gradients with globally normalized weights.

Call `save_checkpoint(vmc, path, fingerprint=key)` across all ranks to gather model parameters, optimizer state, iteration count, and per-rank chains and RNG states onto rank 0 and publish a single checksummed HDF5 `.chk` file via atomic rename. Reconstruct the matching `H`, model, sampler, optimizer, and `VMC` driver and call `load_checkpoint(vmc, path, fingerprint=key)` to resume (use `load_model_state(path)` when importing weights alone):

```bash
pip install 'nqs-torch[pyscf]'
python tools/molecular_vmc.py --prepare-input n2-rhf.npz
python tools/molecular_vmc.py --input n2-rhf.npz --steps 20 --checkpoint n2.chk --checkpoint-every 5
python tools/molecular_vmc.py --input n2-rhf.npz --steps 20 --checkpoint n2.chk --checkpoint-every 5 --resume
```

See [Training logs and restart](logging.md) for `vmc.run(..., log=..., log_every=k)` and JSONL / console reporting.

---

Related: [SA-NNBF VMC](../examples/spin_adapted_vmc.py) · [Custom VMC](../examples/custom_vmc.py) · [Autoregressive VMC](../examples/autoregressive_vmc.py) · [Memory budgets](memory.md) · [Wavefunction compute precision](precision.md) · [TDVP / tVMC](tdvp.md)

### Selected determinants and CI supervision

Use `state = FullSumState(space, model, configurations=rows, max_row_entries=bound)` for a finite determinant list. Replicate the same ordered, distinct rows on every rank. The bound covers **all** off-diagonal entries per bra before restriction. The row provider must honor it during generation. The state recomputes amplitudes, gathers the ket coefficients and drops edges outside the list. Energies and variances refer to the projected operator. Omit both arguments to enumerate the entire sector.

For a CI vector in the same order, `loss, grads = state.infidelity_and_grad(coefficients)` minimizes one minus normalized squared overlap, including phase and movable nodes. Supply gradients in trainable parameter order to a PyTorch optimizer. Use a fresh full-sector or sampled state for subsequent unrestricted VMC. Include the ordered support in the checkpoint fingerprint.

### MARCH

Use the same `nqs_torch.optimizer.MARCH(model.parameters())` instance as optimizer and preconditioner for real single-state MC. Its default target is the centered energy. A regularized correction uses the previous momentum and an inverse fourth-root column scale. The new variance tracks squared changes in direction. The update rate is the smaller of the learning rate and `norm_constraint / direction.norm()**2`. Configure damping on the supplied SR solver. A successful update commits both moments.

### DIIS

Call `optimizer.DIIS(flat_parameters, history=5, beta=0.01)` once to create a mixer.
After each committed optimizer step and before clearing gradients, call
`mixed = mixer(updated_flat_parameters, -lr * flat_gradient)` and copy the
result back in the same parameter order under `torch.no_grad()`. Use identical
replicated real vectors on all ranks. Save its `state_dict()` alongside the optimizer.
Warmup, singular solves and coefficients above 100 leave the current vector unchanged.

### Rayleigh directions

For a real FP64 state form the column matrix `B = [psi, dpsi]` and its
columnwise Hamiltonian action `HB`. Pass local rows to
`p = optimizer.RayleighMatrices.from_actions(B, HB, parallel=parallel)`.
For Born samples multiply both matrices rowwise by `sqrt(weight) / psi`
after applying H. Exact rows retain derivatives at nodes. Subtract
`p.rgn()` or `p.linear_method()` times the learning rate from the parameters.
These are dense small-model solvers. Budget for the input actions and
quadratic solver workspace separately from the projection.

### CI mixing and perturbative estimates

`estimator.ci_vmc_gradient(H, model, samples, ci, parallel=parallel)` returns
the Ritz result and parameter gradients of its lowest root. Supply a
`SparseBasis` of CI columns and Born samples from a full-support neural
column. It queries exact rows in chunks. Missing CI support or a dependent
column can make the empirical Gram matrix singular. Off the exact measure
the residual estimates a population gradient.

`estimator.stochastic_pt2(local_energy, diagonal, weights, replica=second,
reference=e0, project=True, parallel=parallel)` returns the real second-order
correction, its slope at fixed samples and the projected correction.
For stochastic actions use independent draws on the same configurations.
Use an independent reference to avoid bias from estimating it on the same batch.
