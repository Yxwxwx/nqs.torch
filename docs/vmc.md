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

| Preconditioner | Linear system solved | Target regime |
| --- | --- | --- |
| `SR` | Dense $P \times P$ parameter-space quantum geometric tensor | Moderate parameter counts ($P \lesssim N_s$) |
| `MinSR` | Sample-space $N_s \times N_s$ Gram system (replicated Cholesky, multi-GPU row-sharded CG, or zero-Gram implicit dual CG) | Overparameterized networks ($P \gg N_s$) |
| `MatrixFreeSR` | Parameter-space conjugate gradients via chunked JVP/VJP products | Large $P$ and large $N_s$ without dense $B \times P$ or $P \times P$ matrices |

All three solvers accept `phase_scale` for [split amplitude/phase target rates](autoregressive.md#stabilizing-early-sign-and-amplitude-training) and workspace caps (`memory_budget_bytes`, or `linearization_budget_bytes` on `MatrixFreeSR`), reporting primal `step.solver_residual` (and `solver_dual_residual` for CG `MinSR`). Eligible `NNBF` and `SpinAdaptedNNBF` layers factor log derivatives into layer activations and backpropagated sensitivities so distributed `MinSR` assembles global cross-rank Gram matrices without materializing per-sample parameter gradients, while `MatrixFreeSR` reuses Slater adjoints across CG iterations. `VMC` validates update finiteness before and after `optimizer.step()`, raising immediately if parameters become nonfinite (restore the last persisted checkpoint to continue).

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
