# Tensor-network and hybrid wavefunctions

[简体中文](zh/tensor_network.md) · [Documentation](README.md)

`TensorNetworkWavefunction` wraps a `quimb` tensor network as a differentiable PyTorch module, storing its trainable coordinates in PyTorch tensors. Paired with a neural correlator through `ProductWavefunction`, it defines a hybrid ansatz $\psi(x) = \psi_{\mathrm{TN}}(x)\,\psi_{\mathrm{NN}}(x)$ that plugs into the exact same `MCState`, `local_energy`, and `VMC` workflow as `NNBF` and `Transformer`.

```bash
pip install 'nqs-torch[tensor-network]'
python examples/tensor_network_vmc.py
```

```python
from nqs_torch.models import ProductWavefunction, TensorNetworkWavefunction

tn = TensorNetworkWavefunction(H.space, mps, site_inds=mps.site_inds, trainable=False)
model = ProductWavefunction(tn, correlator)
```

Here `mps` is a `quimb` `TensorNetwork` and `correlator` is any PyTorch wavefunction module. List every open physical index exactly once in `site_inds`, ordered to match `H.space` with matching local dimensions. Setting `trainable=False` freezes the tensor network so the optimizer updates only the neural correlator; set `trainable=True` to optimize both jointly. `ProductWavefunction` sums the factors' log amplitudes, preserving overall scale and phase. Whenever the correlator alters the Born weights $|\psi(x)|^2$, sample the hybrid state with `MetropolisSampler`.

## Configuration-dependent tensors

[Du, Chen and Chan](https://arxiv.org/abs/2506.08329) learn a correction to every tensor before contraction. In `NeuralTensorNetwork`, a four-head attention layer sees the entire configuration. Independent site MLPs produce the additive corrections, with equal-sized outputs batched together. A local change can affect every tensor, so use Metropolis sampling and recompute the corrected network for each neighbor.

```python
from nqs_torch.models import NeuralTensorNetwork

model = NeuralTensorNetwork(H.space, peps, site_inds=peps.site_inds, site_basis=site_basis)
log_psi = model(x)
```

For dense tensors omit `site_basis`. To replace the neural network, supply `correction=module`. Its `forward(x)` returns a tuple of same-device `float64[B, size]` tensors in quimb pack order. Complex base networks also accept `complex128`. Each size in `model.tensor_sizes` counts stored entries, concatenated by sorted block key for symmray. Declare additional workspace per row with `module.row_bytes`.

The [4 × 2 Hubbard example](../examples/neural_tensor_network.py) starts from a quimb simple update and trains the fermionic PEPS and neural correction together. Run `python examples/neural_tensor_network.py --device cuda --steps 500 --samples 32768 --seed 41`. Both training and the fresh endpoint estimate use Markov chains. Neither enumerates the sector.

```python
from nqs_torch.sampler import MetropolisSampler
from nqs_torch.sampler.rules import FermionExchangeRule

sweep = tuple(FermionExchangeRule(int(i), int(j)) for i, j in bonds)
sampler = MetropolisSampler(H.space, rule=sweep, n_chains=512, n_discard=20)
```

For local IDs `up + 2 * down`, each bond proposes a single spin hop, a full exchange or a self loop. The symmetric proposal preserves both spin populations. A connected bond graph is essential. One sweep performs a separate Metropolis test per bond. Check mixing with independent chains, longer burn-in and block estimates. Increase `n_rethermalize` if the target moves appreciably between updates.

If chains remain sensitive to their starting configurations, compare them again at frozen weights with `sampling_power=1.0`. This samples from $|\psi|$ and attaches Born importance weights to the batch. Keep the weights in the estimator and check $N_{\rm eff}=(\sum_i w_i)^2/\sum_i w_i^2$ along with chain motion. Broader sampling can reduce weight efficiency. Only use spin-preserving exchanges alone when both populations are fixed and the moves connect the allowed configurations.

## Choosing a PEPS boundary rank

Exact contraction is the default. For an open rectangular PEPS, pass `boundary_chi=8` to either model to absorb one row at a time along the long axis. This follows the fixed-sweep approach of [Du et al.](https://arxiv.org/abs/2608.27861). The same approximate amplitude defines all sampling ratios, local energies and derivatives. Supported layouts have one tensor per site and a single bond per nearest-neighbor edge. Sparse tensors must be even fermionic tensors without dummy modes.

```python
model = NeuralTensorNetwork(
    H.space, peps, site_inds=peps.site_inds, site_basis=site_basis, boundary_chi=8
)
discarded = model.boundary_error(x)  # [B], maximum over row absorptions
```

The diagnostic is the largest relative **squared boundary norm** discarded in one row. Cancellations can amplify small losses. Compare amplitudes and local energies on identical configurations with frozen parameters at increasing ranks, including exact contraction when feasible. Rebuild from the same PEPS and copy the neural correction for a fresh comparison. For trained models copy all named parameters. Strict restart also checks the rank and sweep. The projector supports first derivatives at separated cuts. Increase the rank if a truncation splits a numerically degenerate positive spectrum. Higher derivatives of the projector are unsupported.

Global attention groups equal local IDs by multiplicity before restoring site order. This preserves all site-specific heads. Batched contractions release intermediates after their last use during inference. Set `LocalEnergyEstimator(chunk_size=4096)` separately from a smaller derivative batch such as `MCState(..., chunk_size=128)`. For real signed networks with fixed phase derivatives, single-rank replicated Cholesky MinSR stores one real design matrix. Complex or custom corrections keep the general derivative path.

## Supported tensor-network layouts

| Layout | Evaluation and sampling |
| --- | --- |
| Dense open-boundary MPS | Exact amplitudes and gradients, with optional exact IID or counted-tree autoregressive sampling. |
| Dense trees, small PEPS, and periodic MPS | Exact contraction within `memory_budget_bytes` via `cotengra`. Sample with `MetropolisSampler`. |
| `symmray` block-sparse `Z2`, `U1` or `U1 × U1` | Exact symmetry-block selection for explicit complete target sectors. Sample with `MetropolisSampler`. For fermionic blocks, supply `site_basis[site][local_id] = (external_id, sign)`. |

[examples/block2_tensor_network_vmc.py](../examples/block2_tensor_network_vmc.py) demonstrates importing a `C1` SZ MPS from `block2` (which requires a separate `block2` installation), aligning basis ordering and fermionic signs, verifying amplitudes and energy against the original MPS, and training a hybrid TN + NN model. The fallback `symmray` sparse path performs configuration-dependent block selection, which may transfer block labels to the host while keeping numerical contractions on the model device.

## Sampling an open-boundary MPS

When a dense open-boundary MPS has its `site_inds` in chain order, you can pass the `TensorNetworkWavefunction` directly to `AutoregressiveSampler(H.space, method="tree", validate=True)`. Before drawing samples, the sampler builds charge-resolved right environments using untruncated LQ factorizations and reuses them across the entire draw to evaluate exact conditional Born probabilities projected onto the requested Abelian sector. Each subsequent sampling call rebuilds the environments at the updated parameters.

Call `log_born_normalizer(model, space=H.space, device=device)` to inspect $\log Z = \log \sum_{x \in \mathcal{S}} |\psi(x)|^2$ for the target sector. The model itself continues to return its unnormalized amplitudes and phases, while the sampler normalizes the conditionals. See [examples/tensor_network_autoregressive.py](../examples/tensor_network_autoregressive.py).

## Contraction reuse, gradients, and checkpoints

- **Fermionic networks.** `Z2` uses the combined parity of all Fermi charges. For even tensors with one physical leg each and no dummy modes, the planner can precompute graded permutation signs and execute the cotengra path as batched matrix products. If dense virtual slices exceed the workspace or the layout is unsupported, the model uses symmray block contractions.
- **General graphs.** `cotengra` determines a fixed exact contraction path once; evaluation chunks batches to stay within `memory_budget_bytes`, accounting for retained intermediates whenever autograd is enabled.
- **Open-chain fast paths.** For eligible dense open-boundary MPS, batched physical-index selection avoids copying full virtual-bond matrices per configuration. During compact exact local-energy evaluation, the model reuses single-layer left and right environments built at the center configuration so each connected neighbor contracts only the sites between its first and last changed index.
- **Complex coordinates and nodes.** Complex tensor entries are stored as separate real `float64` parameters. Call `model.amplitude(x, log_scale=s)` to obtain $e^{-s}\psi(x)$ with well-defined derivatives across amplitude nodes.
- **Checkpointing.** Before restoring an HDF5 checkpoint, reconstruct the tensor network with the exact same graph topology, `site_inds` order, `site_basis`, and parameter-sharing structure.

---

Related: [Dense graph examples](../examples/tensor_network_graphs.py) · [Batch local energy](local_energy.md) · [VMC and checkpoints](vmc.md)
