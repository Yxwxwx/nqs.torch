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

## Supported tensor-network layouts

| Layout | Evaluation and sampling |
| --- | --- |
| Dense open-boundary MPS | Exact amplitudes and gradients, with optional exact IID or counted-tree autoregressive sampling. |
| Dense trees, small PEPS, and periodic MPS | Exact contraction within `memory_budget_bytes` via `cotengra`. Sample with `MetropolisSampler`. |
| `symmray` block-sparse `U1` or `U1 × U1` | Exact symmetry-block selection for explicit complete target sectors. Sample with `MetropolisSampler`. For fermionic blocks, supply `site_basis[site][local_id] = (external_id, sign)`. |

[examples/block2_tensor_network_vmc.py](../examples/block2_tensor_network_vmc.py) demonstrates importing a `C1` SZ MPS from `block2` (which requires a separate `block2` installation), aligning basis ordering and fermionic signs, verifying amplitudes and energy against the original MPS, and training a hybrid TN + NN model. Note that the `symmray` sparse path performs configuration-dependent block selection, which may transfer block labels to the host while keeping numerical contractions on the model device.

## Sampling an open-boundary MPS

When a dense open-boundary MPS has its `site_inds` in chain order, you can pass the `TensorNetworkWavefunction` directly to `AutoregressiveSampler(H.space, method="tree", validate=True)`. Before drawing samples, the sampler builds charge-resolved right environments using untruncated LQ factorizations and reuses them across the entire draw to evaluate exact conditional Born probabilities projected onto the requested Abelian sector. Each subsequent sampling call rebuilds the environments at the updated parameters.

Call `log_born_normalizer(model, space=H.space, device=device)` to inspect $\log Z = \log \sum_{x \in \mathcal{S}} |\psi(x)|^2$ for the target sector. The model itself continues to return its unnormalized amplitudes and phases, while the sampler normalizes the conditionals. See [examples/tensor_network_autoregressive.py](../examples/tensor_network_autoregressive.py).

## Contraction reuse, gradients, and checkpoints

- **General graphs.** `cotengra` determines a fixed exact contraction path once; evaluation chunks batches to stay within `memory_budget_bytes`, accounting for retained intermediates whenever autograd is enabled.
- **Open-chain fast paths.** For eligible dense open-boundary MPS, batched physical-index selection avoids copying full virtual-bond matrices per configuration. During compact exact local-energy evaluation, the model reuses single-layer left and right environments built at the center configuration so each connected neighbor contracts only the sites between its first and last changed index.
- **Complex coordinates and nodes.** Complex tensor entries are stored as separate real `float64` parameters. Call `model.amplitude(x, log_scale=s)` to obtain $e^{-s}\psi(x)$ with well-defined derivatives across amplitude nodes.
- **Checkpointing.** Before restoring an HDF5 checkpoint, reconstruct the tensor network with the exact same graph topology, `site_inds` order, `site_basis`, and parameter-sharing structure.

---

Related: [Dense graph examples](../examples/tensor_network_graphs.py) · [Batch local energy](local_energy.md) · [VMC and checkpoints](vmc.md)
