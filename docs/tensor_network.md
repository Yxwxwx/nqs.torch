# Tensor-network and hybrid wavefunctions

[简体中文](zh/tensor_network.md) · [Documentation](README.md)

`TensorNetworkWavefunction` wraps a `quimb` tensor network as a differentiable PyTorch module with registered PyTorch parameters. Composed with a neural correlator via `ProductWavefunction`, or upgraded to configuration-dependent tensor entries via `NeuralTensorNetwork`, it plugs into the exact same `MCState`, `local_energy`, `VMC`, `ExcitedVMC`, and `TDVP` workflows as `NNBF` and `Transformer`.

```bash
pip install 'nqs-torch[tensor-network]'
python examples/tensor_network_vmc.py
```

```python
import quimb.tensor as qtn
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import Jastrow, ProductWavefunction, TensorNetworkWavefunction

L = 6
space = Space([[Q(), Q()]] * L)
mps = qtn.MPS_rand_state(L, bond_dim=4, dtype="float64", seed=7)
tn = TensorNetworkWavefunction(space, mps, site_inds=mps.site_inds, trainable=False)
model = ProductWavefunction(tn, Jastrow(space))
```

`site_inds` must list every open physical index once in `space` site order with matching local dimensions. Set `trainable=False` to freeze the tensor network and optimize only the neural correlator, or `trainable=True` to train both jointly. `ProductWavefunction` sums component log amplitudes ($\psi(x) = \psi_{\mathrm{TN}}(x)\,\psi_{\mathrm{NN}}(x)$), preserving exact scale and phase; whenever the correlator alters $|\psi(x)|^2$, sample with `MetropolisSampler`.

## Configuration-dependent tensors (`NeuralTensorNetwork`)

Following [Du, Chen, and Chan](https://arxiv.org/abs/2506.08329), `NeuralTensorNetwork` learns an additive, configuration-dependent correction to every tensor prior to contraction. By default, a four-head global attention block reads the entire configuration and dispatches batched site MLPs to emit per-tensor corrections:

```python
from nqs_torch.models import NeuralTensorNetwork

model = NeuralTensorNetwork(H.space, peps, site_inds=peps.site_inds, site_basis=site_basis)
log_psi = model(x)
```

- **Custom correction networks.** Omit `site_basis` for dense networks. Pass `correction=module` to supply your own network mapping `x` to a tuple of same-device `float64[B, size]` tensors (or `complex128` on complex base networks) in `quimb` pack order, matching `model.tensor_sizes` (concatenated by sorted block key for `symmray`). Declare any extra per-row scratch memory via `module.row_bytes`.
- **Sampling and mixing.** Because a single-site change can update all tensors, sample with `MetropolisSampler` and recompute the corrected network per neighbor. On canonical four-state sites (`up + 2 * down`), an ordered bond sweep of `FermionExchangeRule` moves preserves $(N_\alpha, N_\beta)$ across a connected lattice graph:

```python
from nqs_torch.sampler import MetropolisSampler
from nqs_torch.sampler.rules import FermionExchangeRule

sweep = tuple(FermionExchangeRule(int(i), int(j)) for i, j in bonds)
sampler = MetropolisSampler(H.space, rule=sweep, n_chains=512, n_discard=20)
```

Verify ergodicity across independent chain starts; if trajectories depend on initial states, cross-check at frozen parameters with tempered `sampling_power=1.0` ($|\psi|$ sampling with automatic Born importance reweighting) while monitoring both chain motion and weight ESS.

## Open-PEPS boundary contraction (`boundary_chi`)

Exact contraction is the default. For open-boundary rectangular PEPS (one tensor per site, single nearest-neighbor bonds; even fermionic tensors without dummy modes in block-sparse mode), pass `boundary_chi` to either `TensorNetworkWavefunction` or `NeuralTensorNetwork` to contract row-by-row along the long axis with fixed sweep order ([Du et al.](https://arxiv.org/abs/2608.27861)):

```python
model = NeuralTensorNetwork(
    H.space, peps, site_inds=peps.site_inds, site_basis=site_basis, boundary_chi=8
)
discarded = model.boundary_error(x)  # [B], maximum relative squared boundary norm lost per row
```

The same approximate amplitude governs sampling ratios, local energies, and first derivatives (first-order projector derivatives require resolved singular-value gaps across truncation cuts; higher derivatives are unsupported). Benchmark `boundary_error(x)`, amplitudes, and local energies at increasing `boundary_chi` on frozen configurations.

## Supported network layouts

| Layout | Evaluation and sampling |
| --- | --- |
| Dense open-boundary MPS | Exact amplitudes and gradients; supports both `MetropolisSampler` and exact IID / counted-tree `AutoregressiveSampler`. |
| Dense trees, small PEPS, and periodic MPS | Exact contraction bounded by `memory_budget_bytes` via `cotengra`; sample with `MetropolisSampler`. |
| `symmray` block-sparse `Z2`, `U1`, or `U1 × U1` | Exact symmetry-block contraction in explicit target sectors; sample with `MetropolisSampler`. For fermionic blocks, pass `site_basis[site][local_id] = (external_id, sign)`. |

For irregular `symmray` blocks, `model(x)` accepts a batch of physical configurations. You can also map over configurations, for example `torch.vmap(lambda row: model(row[None])[0])(x)`, and compose this with `torch.func.jacrev` over real parameters. The adapter exposes all mapped rows to the sparse contraction and gathers the result in the original order. Repeated rows keep their own scale and gradient. The memory budget includes the mapped dimensions. Use `vmap(..., chunk_size=...)` to bound the rows in one call. Block selection still runs in Python and can synchronize a CUDA device.

When importing a `C1` $S_z$ MPS from `block2`, align orbital ordering and fermionic phase conventions and verify amplitudes and energies against the source MPS before training.

## Sampling an open-boundary MPS

When a dense open-boundary MPS lists `site_inds` in chain order, `TensorNetworkWavefunction` works directly with `AutoregressiveSampler(H.space, method="tree", validate=True)`. Prior to each sampling batch, the sampler constructs charge-resolved right environments via untruncated LQ factorizations and reuses them across all draws to evaluate exact conditional Born probabilities globally projected onto the target Abelian sector. Inspect $\log Z = \log \sum_{x \in \mathcal{S}} |\psi(x)|^2$ via `log_born_normalizer(model, space=H.space, device=device)`.

## Contraction reuse, node safety, and checkpoints

- **Batched fermionic & general contractions.** On even `Z2` / `U1` fermionic networks with one physical leg per tensor and no dummy modes, graded permutation signs are precomputed once so `cotengra` paths execute as batched matrix products. General graphs plan a fixed `cotengra` path once and chunk batches within `memory_budget_bytes`.
- **Open-chain neighbor reuse.** Dense open-boundary MPS evaluations slice physical legs without copying full virtual-bond matrices per row, reusing left/right center environments during compact exact `local_energy` calls.
- **Complex coordinates, nodes, and HDF5 restart.** Complex tensor entries are stored as paired real `float64` parameters, and `model.amplitude(x, log_scale=s)` provides node-safe $e^{-s}\psi(x)$ derivatives. Before calling `load_checkpoint`, reconstruct the identical graph topology, `site_inds`, `site_basis`, `boundary_chi`, and parameter-sharing layout.

---

Related: [Hybrid TN × NN VMC](../examples/tensor_network_vmc.py) · [Batch local energy](local_energy.md) · [Variational Monte Carlo](vmc.md)
