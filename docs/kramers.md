# Kramers doublets with marginal NES

[简体中文](zh/kramers.md) · [Example](../examples/kramers_marginal_nes.py) · [Excited states](excited_states.md)

For an odd electron count, time reversal squares to −1. In zero field a time-reversal invariant Hermitian Hamiltonian has paired eigenstates. The example fits the lowest three doublets of a three-electron Hund model with spin–orbit coupling. It uses the full determinant space with fixed particle number. Neither total spin nor its projection is required.

```bash
python examples/kramers_marginal_nes.py --steps 2 --audit quick
torchrun --standalone --nproc-per-node=2 examples/kramers_marginal_nes.py \
    --seed 42 --steps 160 --pairs 3 --pilot-init --audit full
torchrun --standalone --nproc-per-node=2 examples/kramers_marginal_nes.py \
    --h2s 4 --seed 42 --steps 120 --pairs 2 --pilot-init --audit full
python examples/kramers_marginal_nes.py --input H2S-5-1.npz --steps 10 --no-ed
```

Only `--h2s` needs the optional `pyscf` extra. The two-step run checks the interface. The quick audit uses three independent groups and is intended for debugging. The `--ed` switch runs a separate read-only diagonalization of at most 56 determinants and exits. Training and measurement use no ED data. The optional `--pilot-init` reproduces the earlier CPU random draws for the linear layers, then promotes all weights to FP64 before evaluating any rows.

## Spinors and integrals

Use ascending creation order and adjacent spinors with $T|p\rangle=|\bar p\rangle$ and $T|\bar p\rangle=-|p\rangle$. `nqs_torch.kramers.time_reverse(x)` returns the flipped occupations and the many-body sign. Only occupied second spinors with an empty first partner contribute a minus sign. On a doubly occupied pair the exchange sign cancels it. The input is an int64 tensor with one occupation per spinor.

Supply an ordinary compiled spinor QC Hamiltonian, a single fixed `U1Fermi` axis and all partners. Use the chemist convention with the complete complex s1 tensor. `check_kramers_hamiltonian(H)` checks both integral tensors against this gauge. A Zeeman term, a missing partner or a sector with a fixed nonzero spin projection is outside this implementation. Transform general spinors, integrals and initial orbitals to the stated gauge first. A numerical symmetry check cannot recover the basis convention.

For `--input`, supply a NumPy archive with `h[L,L]`, `g[L,L,L,L]`, scalar `ecore` and `nelec`, `units="Eh"` and `layout="adjacent:T(p)=pbar,T(pbar)=-p;chemist-s1"`. The example omits the core constant during training and adds it to absolute energies once. It also accepts a distorted H₂S⁺ input via `--h2s 4` (3e/8 spinors) or `--h2s 5` (5e/10). It uses scalar X2C ROHF orbitals, the spin trace of the one-body X2C operator, its spin-dependent remainder and bare Coulomb repulsion. It omits two-electron picture change, SOC screening and dynamic correlation.

## Constructing paired states

`nqs_torch.models.KramersAdaptedNNBF` shares real network parameters and $m=(N-1)/2$ closed Kramers pairs between $K$ open spinors. It interleaves each state with its antiunitary partner, producing $d=2K$ complex columns. Each orbital set contributes one determinant per column. A complex coefficient on a representative is conjugated on its partner. `initialize_holes(noise=0.06)` seeds distinct holes in the first $m+1$ occupied pairs using the built-in backbone with $R=K\le m+1$. Generic initializations allow other $R$.

Custom `orbital_net` modules receive real invariant features of shape `[B,L]`. For pair occupations $(a,b)$, the features are $(a+b-1,(a-b)\sigma)$ with $\sigma$ the sign of the first single occupation. Return a complex correction of shape `[B,R,L,m+K]` or real and imaginary parts on an extra last axis. Match the model precision and device. Use deterministic, row-independent modules and real trainable parameters. `orbitals` supplies the initial offset. `coefficients` has shape `[R,K]`.

`KramersPairedStates(space, representatives, n_pairs=K)` also accepts K independent representatives or a shared K-output network. Supply `amplitude(x, log_scale=...)` for derivatives at nodes. For forward-only modules specify `forward_returns="amplitude"` or `"log"`. A log-only function cannot supply the derivative through a zero. Both paired classes return complex logs in `forward`, with phase zero at exact nodes. Their raw `amplitude` multiplies by $\exp(-\mathrm{log\_scale})$. Use a scalar or explicit `[B,1]`, `[1,d]`, `[B,d]` axes.

## Measure and objective

```python
from nqs_torch.driver import ExcitedVMC
from nqs_torch.models import KramersAdaptedNNBF
from nqs_torch.objective import NES
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import QuaternionicMetropolis
from nqs_torch.vqs import MultiState
import torch

# Given the 3e/8 spinor H in the example, on one worker
model = KramersAdaptedNNBF(H.space, n_pairs=2, hidden_sizes=(12,), n_orbital_sets=2)
model.initialize_holes()
sampler = QuaternionicMetropolis(
    beta=0.85, row_floor=1e-8, n_chains=48, n_discard=25, n_rethermalize=4
)
state = MultiState(
    H.space,
    model=model,
    sampling=sampler,
    n_samples=240,
    seed=215,
    action_method="systematic",
    action_threshold=0.025,
    action_draws=12,
)
loop = ExcitedVMC(
    H,
    state=state,
    optimizer=torch.optim.SGD(model.parameters(), lr=0.28),
    objective=NES(
        born_estimator="marginal",
        energy_reduction="mean",
        coalesce_rows=True,
        marginal_diagnostics=True,
    ),
    preconditioner=MinSR(diag_shift=0.002, memory_budget_bytes=1 << 30),
)
record = loop.step()
audit = loop.audit_kramers(seed=10420000)
print(audit.values, audit.standard_errors)
```

`n_chains` on the sampler is **local**. `n_samples` is the **global number of tuples**. A tuple contains K oriented representatives and K time reverses. The log density is

$$
\log |\det_{\mathbb C} X_A| + \sum_{a\in A}\log t_a,\qquad
t_a=(\Vert f_x\Vert^2+\delta)^{-\beta}.
$$

Here $f_x$ contains all physical columns at row $x$. Each pair contributes once. `beta=0` is the pure volume law, `beta=0.85` is a development setting. The sampler floor $\delta$ has the units of the squared row norm. Under a common amplitude rescaling by $c$ also multiply it by $|c|^2$. Use the frozen descriptor on `TupleBatch.quaternionic`. A change of model or measure invalidates a fixed batch. Use a fresh state for a new law. Checkpoint with the usual driver functions and a fingerprint covering the integrals, schedule and seed mapping. The checkpoint records the sampler configuration and checks the representatives’ output convention on restore.

The marginal estimator uses the analytic one-pair law or fits Tyler directions for multiple pairs. It removes the tilt from both physical rows and raw actions, shifts the derivative gauges by the same amount, then reconstructs the physical overlap and projected Hamiltonian. The objective uses the unsymmetrized projected residual. Weak edges are drawn per occurrence before derivative compression. `mirror_pairs=False` computes both sides for comparison. `action_method="exact"` enumerates connections of sampled rows only. Ordinary Born and guided tuple policies keep their own meanings. Pair volumes require equal weights, mean reduction, fixed draws and unmerged tuples. A fixed batch may carry repeated counts for exact actions. For stochastic actions, retain the original occurrences and weights. Set `coalesce_rows=True` to compress the derivative workload.

**Two separate failure modes matter.** A fully saturated proper span can prevent a unique Tyler fit even when the model has full rank. Record inclusion, curvature, condition, residual and importance concentration. A whole-pair node has zero volume for every finite floor. Its raw derivative can still contribute to the force. Use `sampler.check_support(model, probe_rows)` to reject known missing pairs. Samples cannot prove support elsewhere. A positive independent proposal can diagnose missing contributions. There is no automatic switch or regularization of the fitted shape.

## Independent measurement

`loop.audit_kramers` freezes a copy and starts new walkers. Its default is 12 groups of 96 **global** chains, 40 burn-in sweeps and 8 retained sweeps. Reserve disjoint seeds for every rank and group, two consecutive streams per worker for proposals and action draws. The optional `retain_observations=True` retains local, unmerged tuples and scaled rows for replay. The existing physical-row `loop.audit` is separate.

The audit pools raw samples before fitting and solving the generalized Ritz problem. It records the Hermitian and self-dual defects of the raw matrices and doublet splittings before enforcing self-duality. The resulting paired spectrum alone cannot establish a physical degeneracy. `values` gives the K doublet energies followed by gaps in lower-triangle order, e.g. $10,20,21$. Every jackknife deletion refits the remaining groups. Use `jackknife_values` for nonlinear statistics. `group_values` serves as a small-sample bias diagnostic. `mixing` includes tuple-level conditional influences for energies and gaps, then spatial occupancies. Only the refitted errors include shape fluctuations. Statistical errors exclude model and Hamiltonian errors.
