# Autoregressive wavefunctions

[简体中文](zh/autoregressive.md) · [Documentation](README.md)

`Transformer`, `RNN`, and `MPSRNN` factorize the Born probability distribution into a product of causal conditionals,

$$|\psi(x)|^2 = \prod_{i=1}^L P(x_i \mid x_{<i}), \qquad \log\psi(x) = \frac{1}{2}\sum_{i=1}^L \log P(x_i \mid x_{<i}) + i\phi(x),$$

paired with an optional learned phase $\phi(x)$. `AutoregressiveSampler` draws strictly independent configurations from $|\psi(x)|^2$—eliminating Markov-chain autocorrelation and burn-in—while local energy and parameter gradients evaluate the full complex wavefunction.

```bash
python examples/autoregressive_vmc.py --model transformer
python examples/autoregressive_vmc.py --model rnn
python examples/autoregressive_vmc.py --model mps-rnn  # requires nqs-torch[tensor-network]
```

```python
import numpy as np
import torch
from nqs_torch import HamiltonianDriver
from nqs_torch.driver import VMC
from nqs_torch.models import Transformer
from nqs_torch.sampler import AutoregressiveSampler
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

model = Transformer(H.space, d_model=32, n_heads=4, n_layers=2)
sampler = AutoregressiveSampler(H.space, method="tree", validate=True)
state = MCState(sampler, model, n_samples=2048, seed=42)
VMC(H, state=state, optimizer=torch.optim.Adam(model.parameters(), lr=1e-3)).run(n_steps=10)
```

## Choosing a decoder and phase architecture

Swap any decoder below while keeping the exact same `AutoregressiveSampler` and `VMC` driver:

- **Causal Transformer + global phase (`Transformer`, `MLPPhase`).** On sign-frustrated molecular or fermionic Hamiltonians where a 1-body additive phase cannot represent multi-site sign structure, pair the causal decoder with `MLPPhase`: `Transformer(H.space, phase_model=MLPPhase(H.space.dims, hidden_sizes=(32,)))` ([QiankunNet](https://www.nature.com/articles/s41467-025-63219-2)). Eligible `float64` RTX 4090 D decoders use contiguous KV storage and fused LayerNorm during incremental inference.
- **Recurrent GRU (`RNN`).** `RNN(H.space, hidden_size=64)` shares a GRU across Born logits and local site phases ([Hibat-Allah et al.](https://arxiv.org/abs/2002.02973)); pass `phase_model=module` for a global phase or `complex_phase=False` for positive states.
- **MPS-initialized matrix recurrence (`MPSRNN`).** `MPSRNN(H.space, mps, edges=[(0, 3)])` right-canonicalizes an open-boundary `quimb` MPS seed and adds zero-initialized long-range forward edges ([Wu et al.](https://arxiv.org/abs/2507.19276)). An in-sector MPS reproduces exact normalized MPS amplitudes and phases; for global sector projection of an unadapted MPS, see [exact MPS sampling](tensor_network.md#sampling-an-open-boundary-mps).
- **Posterior mixtures of normalized decoders (`AutoregressiveMixture`).** `AutoregressiveMixture(H.space, [decoder_a, decoder_b], weights=(3, 1))` forms a positive wavefunction whose Born density is the normalized convex combination $0.75\,P_a + 0.25\,P_b$ (discarding component phases and updating prefix posterior weights dynamically across both `"iid"` and `"tree"` sampling).

### Four-state spatial orbitals

The [molecular Transformer example](../examples/molecular_transformer.py) encodes empty, alpha, beta and double occupation as 0, 1, 2 and 3. A start token and right shift ensure each prediction sees only its prefix. Before normalization, a suffix reachability table masks choices that cannot satisfy particle number, spin projection and any selected point group. Total spin can vary.

Following the [published architecture](https://arxiv.org/abs/2609.02929), this fixed-molecule example uses a four-head pre-norm decoder, GELU feed-forward layers of width four times the embedding size and no dropout. A separate `MLPPhase(H.space.dims, hidden_sizes=(32,) * 4, activation="relu")` acts on complete one-hot configurations. This independent implementation uses no cross-molecule pretraining.

### Sampling determinants at fixed total spin

The [SpinAdaptedTransformer example](../examples/spin_adapted_transformer.py) uses interleaved spatial orbitals at fixed particle number and $2M$. Set `two_s=2*S` and use a Hamiltonian that conserves total spin. The ternary decoder draws spatial occupations $a$ subject to an exact suffix constraint, including any selected point group. After the last token, the network outputs normalized complex coefficients $c$ in a sequentially coupled spin basis. The conditional probability of spin string $\sigma$ is $|(C c)_\sigma|^2$. Even one-dimensional blocks retain a phase. An extra arbitrary spin-dependent phase can break spin purity.

For sharply separated spatial supports, `spatial_prior=ε` mixes the learned spatial probability with a fixed distribution that chooses uniformly among legal next occupations at each prefix. The default is zero. The mixture changes the normalized wavefunction itself. Both sampling and row evaluation use its square root, with the same coherent conditional spin state. It can improve overlap at the cost of assigning mass to unlikely configurations. It cannot guarantee an identifiable empirical marginal estimator.

When many rows share an occupation, complex MinSR can differentiate its spin coefficients once and reconstruct the scaled determinant Jacobian by a fixed real linear map. For each occupation the number of differentiated values is the smaller of its row count and its spin dimension. The projection keeps cross terms between all physical rows. This optimization leaves sampling, the Hamiltonian action and the number of trainable parameters unchanged.

`AutoregressiveSampler` returns physical determinants and their log probabilities `2 * batch.log_psi.real`, with multiplicities in tree mode. The model implements `sample_physical_rows` and keeps sitewise spatial probabilities internal. Use `model.amplitude(x)` for raw derivatives at nodes. With `execution="auto"`, compatible batches share identical spatial strings. Use `execution="torch"` for rowwise comparison. Construction fails explicitly if the complete coupled basis exceeds `memory_budget_bytes`. The model uses electrons even at high filling, so callers need no particle-hole conversion or extra sign.

For eligible FP64 inference batches, the Transformer shares prefixes across spatial occupations. A prefix with one legal successor contributes zero log probability. The last block skips that query but retains the key and value for later tokens. Every complete string still produces its own spin coefficients.

On Ada GPUs (SM 8.9), the prefix tree can use spare inference workspace for dense FP64 projections. It splits inputs into signed bytes for integer matrix products and recomputes ill-scaled or cancellation-sensitive outputs in FP64. Custom linear layers still run their own forward methods. Ineligible shapes and tight budgets use PyTorch.

## Stabilizing early sign and amplitude training

When a configuration carries an inaccurate sign, driving its amplitude toward zero can temporarily lower the variational energy; once prefix conditionals collapse, Born sampling rarely revisits that configuration ([Ou et al.](https://arxiv.org/abs/2510.02051); [Jreissaty et al.](https://arxiv.org/abs/2509.12365)). Three built-in tools prevent sign-collapse bottlenecks:

- **Split amplitude/phase target velocity (`phase_scale`).** Single-state `SR`, `MinSR`, and `MatrixFreeSR` accept `phase_scale=s` (default `1.0`), scaling the imaginary part of centered local energies to $2(u + i s v)$ while preserving the exact QGT.
- **Physical warm-start (`MPSRNN`, `autoregressive_loss`).** `MPSRNN(space, mps, init_noise=0.01)` perturbs exact zeros in a truncated DMRG seed, while `nqs_torch.objective.autoregressive_loss(model, x, c)` supervises distinct basis rows `x` against real or complex CI coefficients `c` (Born KL divergence plus teacher-weighted wrapped phase error).
- **Amplitude step warm-up.** Ramp the SGD learning rate up while scaling `phase_scale` inversely so phases align before large amplitude shifts occur:

```python
from nqs_torch.optimizer import MinSR

steps, warmup_steps = 500, 100
vmc = VMC(H, state=state, optimizer=torch.optim.SGD(model.parameters(), lr=0.05))
for step in range(steps):
    ramp = 0.25 + 0.75 * min(step / warmup_steps, 1.0)
    vmc.optimizer.param_groups[0]["lr"] = 0.05 * ramp
    vmc.preconditioner = MinSR(diag_shift=1e-3, phase_scale=2 / ramp)
    vmc.step(diagnostics=False)
```

### Direct finite-sample phase differentiation

For deterministic fixed-support models under a Hermitian Hamiltonian with exact `connections`, `direct_energy_gradient` differentiates phase differences $\phi(y) - \phi(x)$ directly along connected edges at fixed Born samples while retaining the standard log-magnitude covariance ([direct phase differentiation](https://arxiv.org/abs/2606.13912)):

```python
from nqs_torch.estimator import direct_energy_gradient
from nqs_torch.gradient import trainable_parameters

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
optimizer.zero_grad(set_to_none=True)
energy, grads = direct_energy_gradient(H, model, state.sample(), parallel=state.parallel)
for p, g in zip(trainable_parameters(model), grads, strict=True):
    p.grad = g
optimizer.step()
state.reset()
```

## Sampling modes, exact symmetry masking, and custom decoders

| `AutoregressiveSampler` option | Behavior |
| --- | --- |
| `method="iid"` | Draws `n_samples` independent trajectories and returns one row per draw in draw order. |
| `method="tree"` | Propagates sample counts down the prefix tree via conditional multinomial draws, returning each distinct leaf once with integer `counts` to avoid redundant forward passes on concentrated states. |
| `chunk_size`, `memory_budget_bytes` | Bound concurrent prefix batches, KV decode caches, and sampler workspace. |
| `validate=True` | Audits symmetry masks, conditional normalization, and sampled $\log\psi$ against full `forward` evaluation. |

- **Enumeration-free Abelian symmetry masking.** `PrefixConstraint` masks out local states that cannot reach the target sector via a dynamic-programming table over conserved charges, enforcing exact Abelian symmetries across spaces far beyond enumeration limits.
- **Prefix reuse and custom decoders.** `MCState` forwards sampled center $\log\psi(x)$ directly into `local_energy`, and `Transformer(..., neighbor_cache_bytes=...)` reuses shared prefix histories across compact neighbors. Wrap custom causal networks via `Autoregressive(space, amplitude_model, phase_model=None)`, or implement `conditional_log_probs` / `prepare_recurrent` ([src/nqs_torch/wavefunction.py](../src/nqs_torch/wavefunction.py)) and verify with `validate=True`.

---

Related: [Autoregressive VMC](../examples/autoregressive_vmc.py) · [Exact MPS sampling](tensor_network.md#sampling-an-open-boundary-mps) · [Variational Monte Carlo](vmc.md) · [Memory budgets](memory.md)
