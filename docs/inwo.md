# Iterative Neural Wave Operator (iNWO)

`IterativeNeuralWaveOperator` implements an iCI-inspired, finite-capacity neural wave operator
workflow for multi-root excited states with a fixed minimal spin-complete core $T$, an analytic
anchor $Z^0$, and a single deployable group of $m$ independent `SpinAdaptedNNBF` heads.

## Key Properties

- **Minimal CSF Core**: Keeps the reference space $T$ small and fixed (e.g., 42 CSFs / 252 core
  rows for $\text{Fe}_2\text{S}_2$ CAS(30e, 20o)) so the neural network represents the bulk of the
  external correlation in $Q$.
- **Positive-Definite Residual Correction**: Fits each independent correction head
  $\Xi_i = Q_k G_{\phi,i}$ against the current physical residual $h_i - E_i x_i$ under the strictly
  positive pattern-mean diagonal preconditioner $M_i(x) = \max(\bar D_{\omega(x)} - \epsilon_i, \delta)$,
  avoiding negative-curvature lockups from shifted resolvents.
- **Two-Stage Nested Metric/Force Estimation**: Evaluates the projected amplitude metric $K = A^\top A$
  on a larger $b_J$ center pool while evaluating expensive $HX_k$ actions only on a nested $b_H$
  subsample ($b_J / b_H \in \{1, 2, 4\}$) under a common weighted projector $\mathcal Q$.
- **Variational $3m$-Dim Expansion & Finite-Capacity Restart**: Forms the secondary block
  $\Theta = (P_k - P_{X_k}) H \Xi$ and solves protected Hermitian Ritz in $V = [X_k, \Xi, \Theta]$.
  Cycle 1 folds algebraically without loss ($X^+ \equiv B_0 D^+ + G W^+$); Cycles $\ge 2$ distill
  the frozen teacher into a single deployable network group (at most 2 live groups during training,
  1 trainable, 1 deployed).
- **Independent A/B/C Audit**: Role B evaluates frozen-column Rayleigh quotients, gaps, and joint
  delete-one-group covariance; Role C evaluates the full-support two-replica signed cross-residual
  without clamping negative squared estimates to zero.

## Quick Start

See [examples/inwo.py](../examples/inwo.py) for a complete standalone script using only public
`nqs_torch` APIs:

```python
from nqs_torch.driver import (
    INWOActionConfig,
    INWOCompressionConfig,
    INWOCorrectionConfig,
    INWOSamplingConfig,
    IterativeNeuralWaveOperator,
)

solver = IterativeNeuralWaveOperator(
    hamiltonian=H,
    reference=T,
    anchor=Z0,
    states=sa_nnbf_heads,
    n_roots=3,
    action=INWOActionConfig(method="semistochastic", threshold=0.02, train_weak_draws=128),
    sampling=INWOSamplingConfig(mode="mc", b_source=512, metric_ratio=2),
    correction=INWOCorrectionConfig(floor_Eh=0.05, micro_steps=4),
    compression=INWOCompressionConfig(min_keep=0.70, distill_steps=8),
)
solver.initialize(start="anchor")
reports = solver.run(max_cycles=4)
solver.save_checkpoint("inwo_deploy.pt", deploy_only=True)
```

## Method Boundaries

- Production runs on large active spaces (e.g., $\text{H}_2\text{O}$ W23, $\text{Fe}_2\text{S}_2$
  Fe20) enforce `mode="mc"` with `allow_exact_enumeration=False`; exact enumeration is restricted
  to small verification systems.
- Reference energies (FCI / DMRG) are strictly isolated to offline blind judging and never enter
  training, shift selection, or root tracking.
- See [nwo.md](nwo.md) for the base NWO reference/anchor construction and [excited_states.md](excited_states.md)
  for native NES and Route A excited-state drivers.
