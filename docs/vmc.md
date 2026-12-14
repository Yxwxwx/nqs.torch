# Variational Monte Carlo

[简体中文](zh/vmc.md) · [Documentation](README.md)

`VMC` composes a Hamiltonian, a variational state (`MCState` or `FullSumState`), a local-energy estimator, a standard PyTorch optimizer, and an optional natural-gradient preconditioner. The exact same driver trains [NNBF](models.md), [autoregressive Transformers](autoregressive.md), [hybrid TN + NN models](tensor_network.md), and custom PyTorch ansätze.

```python
import torch
from nqs_torch.driver import VMC
from nqs_torch.estimator import LocalEnergyEstimator
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import MetropolisSampler
from nqs_torch.vqs import MCState

sampler = MetropolisSampler(H.space, n_chains=32)
state = MCState(model, sampler, n_samples=512, seed=42)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
vmc = VMC(
    H,
    state=state,
    estimator=LocalEnergyEstimator(),
    optimizer=optimizer,
    preconditioner=MinSR(),
)
vmc.run(n_steps=20)
```

`LocalEnergyEstimator()` defaults to [exact local energy](local_energy.md). For Hamiltonians with long weak tails, pass `LocalEnergyEstimator(method="direct", threshold=0.01, n_draws=100)`. Directly calling `state.expect(H)` estimates $\langle H\rangle$, and `state.expect_and_grad(H)` computes the variational gradient for real trainable parameters and real or complex wavefunctions:

$$\nabla_\theta E = 2\,\mathrm{Re}\,\mathbb{E}\!\left[\bigl(E_{\mathrm{loc}}(x) - \langle E_{\mathrm{loc}}\rangle\bigr)^*\,\nabla_\theta \log\psi_\theta(x)\right].$$

In small symmetry sectors, `FullSumState(H.space, model)` evaluates the exact Rayleigh quotient and gradient over the entire sector, providing a noise-free numerical check.

## Inspect one draw

The [Slater example](../examples/slater_sampling.py) places five fermions on 16 sites. With a sampler and a model, use `state = MCState(sampler, model, n_samples=4096, n_discard_per_chain=16)`. The original `MCState(model, sampler, ...)` also works. Use keywords if a custom sampler is itself callable. An explicit `n_discard_per_chain` discards that many sweeps on every Metropolis draw without changing the original sampler. Omit it to keep separate initial and subsequent warmups.

- Reading `state.samples` draws lazily. On one rank with 16 chains, 4,096 observations give a zero-copy view of shape `[16, 256, 16]` in chain, time, site order. `state.samples[0, 0]` is the first retained configuration of chain zero.
- `state.sample_batch` retains flat `configurations`, weights and any chain IDs, time IDs and counts. For a partial final sweep or independent sampling, `samples` returns the flat rows directly. AR tree sampling stores only distinct rows. Include their `counts` when averaging or use `state.expect(H)`.
- `estimate`, `expect`, `expect_and_grad` and [sampling diagnostics](sampler.md) share the current batch. Stochastic local energies are evaluated separately. Call `state.sample()` to draw again. Each VMC update takes a fresh batch. Checkpoints restore chains and RNG streams and omit the temporary batch.
- `state.reset()` drops the batch while preserving chains. Use `state.reset(chains=True)` to restart chains too. Changing the sample count or updating parameters or buffers through ordinary PyTorch operations invalidates the batch. Treat samples as read-only. Reset manually after changing closures, hooks, custom rules or inference tensors without version counters. A custom sampler can expose a `sampling_key` property returning an immutable identifier for its current settings.
- `state.n_samples_per_rank` counts local draws before compression. With a process group, access batches in the same order on every rank. One stale rank triggers a group redraw. Fetch the view on all ranks before printing on rank zero.

## Samplers and natural-gradient preconditioners

### Sampling

See [Samplers](sampler.md) for molecular excitations, initial configurations, lattice hops and chain diagnostics.

- **Markov-chain sampling (`MetropolisSampler`).** Chains persist across parameter updates, with their log amplitudes refreshed at the current parameters before proposing moves. Choose a proposal rule that is ergodic on both the target symmetry sector and the wavefunction's support. For fixed-electron spaces, `UniformExcitationRule` samples uniformly over singles, doubles and a null move. Use `include_doubles=False` to restrict moves to singles and the null move.
- **Ordered moves.** Pass `rule=(local, local, jump)` to `MetropolisSampler` to make two local proposals followed by a jump. Each move gets its own Hastings decision. The sampler retains one observation per chain after all three moves and infers `sweep_size=3`. Use a single `CompositeRule` to choose a proposal at random on each attempt. Record the order and any frozen table hashes in the checkpoint fingerprint.
- **Persistent chains.** Set `n_discard` for the first call and `n_rethermalize` for each subsequent call. With `sweep_size=2, n_rethermalize=2`, each continuing chain makes four discarded proposals before the first two-proposal sampling sweep. The default `n_rethermalize=0` preserves the original RNG sequence. Check mixing from different starts at frozen parameters. A large sample count alone cannot establish equilibrium.
- **Repeated configurations.** `SampleBatch(x, counts=c)` represents independent observations. With stochastic local energy each occurrence receives a fresh draw. To share one estimate per distinct row, pass `SampleBatch(x, weights=c.double())` for unique rows. These choices have different variances. Keep the raw chain order for autocorrelation analysis.
- **Independent sampling (`AutoregressiveSampler`).** Autoregressive networks and dense open-boundary MPS can draw independent configurations directly from $|\psi(x)|^2$. `MCState` combines sample multiplicities and weights into a single global normalization. Repeated centers share log derivatives, while stochastic local-energy estimators still draw independent weak-tail estimates per occurrence. For Metropolis chains, statistical error bars preserve chain ordering to account for autocorrelation.

### Preconditioning (SR, MinSR, and MatrixFreeSR)

Omit `preconditioner` to apply plain energy gradients with any PyTorch optimizer (such as `Adam` or `SGD`). For natural-gradient optimization (stochastic reconfiguration):

| Preconditioner | Linear system | Best suited for |
| --- | --- | --- |
| `SR` | Dense $P \times P$ quantum geometric tensor in parameter space | Moderate parameter counts ($P \lesssim N_s$) |
| `MinSR` | Sample-space $N_s \times N_s$ Gram matrix (replicated, row-sharded CG, or implicit dual CG under tight budgets) | Overparameterized networks ($P \gg N_s$) |
| `MatrixFreeSR` | Conjugate-gradient solve via chunked JVP/VJP products | Large $P$ and large $N_s$, avoiding dense $B \times P$ or $P \times P$ buffers |

Configure `memory_budget_bytes` (or `linearization_budget_bytes` for `MatrixFreeSR`) to bound workspace and inspect `step.solver_residual` in step diagnostics.

For eligible `NNBF` layers, log derivatives automatically factor into layer activations and backpropagated sensitivities. Distributed `MinSR` builds the global sample-space Gram matrix directly from these factors—retaining cross-rank terms—and reuses them for both the energy force and parameter update direction. `MatrixFreeSR` similarly reuses Slater adjoints across CG iterations, and `FullSumState` reuses bounded CSR rows and LU data in small sectors.

VMC checks the update direction and its conversion to the parameter dtype at every precision. If the optimizer produces nonfinite parameters, VMC raises before advancing the counter. The optimizer has already run, so restore the last valid checkpoint before continuing.

## Multi-GPU execution and checkpointing

To scale sample generation and evaluation across GPUs, launch one process per GPU, initialize a PyTorch process group, and pass the same `SampleParallel` object to both `MCState` and `MetropolisSampler`. Initialize the model with identical parameters on every rank.

- `MCState.n_samples` specifies the **global** sample count across all ranks.
- `MetropolisSampler.n_chains` specifies the chain count **per rank**.
- Each rank owns independent sampler and estimator RNG streams; energy statistics, centered residuals, and gradients are reduced with globally normalized weights.

### Atomic HDF5 checkpoints

Call `save_checkpoint(vmc, path, fingerprint=key)` on every rank with the same shared file path. Rank 0 gathers model weights, optimizer state, iteration count, and each rank's sampler chains and RNG states, then publishes a single HDF5 `.chk` file via atomic rename.

To resume, rebuild the identical Hamiltonian, model, sampler, optimizer, and `VMC` driver, then call `load_checkpoint(vmc, path, fingerprint=key)`. Choose a stable `fingerprint` representing the Hamiltonian and training configuration; exact continuation requires the same world size and device type. When you only need trained weights for inference or transfer learning, call `load_model_state(path)`.

```bash
pip install 'nqs-torch[pyscf]'
python examples/molecular_vmc.py --prepare-input n2-rhf.npz
python examples/molecular_vmc.py --input n2-rhf.npz \
  --steps 20 --checkpoint n2.chk --checkpoint-every 5
python examples/molecular_vmc.py --input n2-rhf.npz \
  --steps 20 --checkpoint n2.chk --checkpoint-every 5 --resume
```

[Training logs and HDF5 restart](logging.md) covers `vmc.run(..., log=..., log_every=k)`, distributed reporting and checkpoint I/O.

---

Examples and related guides: [Multi-GPU molecular VMC](../examples/hydrogen_chain_vmc.py) · [Custom VMC](../examples/custom_vmc.py) · [Autoregressive VMC](../examples/autoregressive_vmc.py) · [Memory budgets and sharded MinSR](memory.md) · [Wavefunction compute precision](precision.md) · [TDVP / tVMC](tdvp.md)
