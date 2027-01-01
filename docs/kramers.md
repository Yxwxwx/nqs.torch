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

For five or seven electrons, `KramersAdaptedNNBF(..., accelerate_cofactors=True)` enables the existing complex128 Triton cofactor sweep on Ada GPUs. The example accepts `--accelerate-cofactors`. This changes only the determinant derivative implementation. The default is off. Unsupported shapes, deterministic mode and higher-order transforms retain the PyTorch path.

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

### Separate the shape fit from the Hamiltonian budget

The default volume policy uses the original complex solver and a single pool. To use the self-dual solver, set `shape_solver="self_dual"` on `QuaternionicMetropolis`. For two or three pairs the fit runs in the real, trace-free Hermitian self-dual tangent of dimension $2K^2-K-1$. Each Newton trial keeps the shape positive and must decrease the moment residual. The span test checks proper subsets of a full Kramers frame. A saturated or numerically unresolved pair span raises an error. MinSR damping only affects the parameter solve. With one pair the marginal is analytic. Only $x=1$ is valid and both training and audit report zero fitting tuples.

`fit_multiplier=x` accepts 1, 2, 4, 8 or 16. Each group contains $M$ primary tuples and $(x-1)M$ additional tuples on independent chains. Each pool has unit global mass before mixing in proportions $1/x$ and $(x-1)/x$. A repeated configuration contributes at every occurrence. Only the $M$ primary tuples receive Hamiltonian actions, contribute to the physical Ritz problem and enter derivatives. For physical row pair $X_a$, its primary weight is proportional to
$$
\frac{m_i^H}{t_a\ell_a(\widehat G)},\qquad
\ell_a(G)=\tfrac12\operatorname{Tr}(X_aG^{-1}X_a^\dagger).
$$
The shape $\widehat G$ is held fixed through the derivatives. Assess the extra work by measuring complete steps at fixed $M$. Extra chains can reduce shape noise but leave weak-action noise. `cache_rows=True` reuses unchanged representative rows within a draw. A new draw evaluates the starting rows again. Whole-tuple proposals evaluate every slot. Test the switch on the target hardware.

With marginal diagnostics enabled, `marginal_max_inclusion` is the largest empirical probability of seeing a physical row in a primary tuple. A repeated slot counts once for inclusion and at every occurrence for integration. For $K>1$, volume sampling also reports `marginal_fit_max_inclusion` over the full fit pool.

### Positive independent slots

Replace the volume policy in the example above with one of these alternatives before constructing `MultiState`.

```python
from nqs_torch.sampler import PairPilot, PositivePairMetropolis

chains = dict(n_chains=48, n_discard=25, n_rethermalize=4)
i1 = PositivePairMetropolis(row_offset=0.04, **chains)
qr = PositivePairMetropolis(row_offset=1e-8, **chains)
i2 = PositivePairMetropolis(pilot=PairPilot(samples=512), **chains)
```

Every slot evolves by a symmetric fermion hop or a global uniform move (probability 0.2). Slots can repeat and successive sweeps are correlated. Both partners contribute, with inverse **single-slot** mass. The offset law uses $q_a\propto r_a+\eta$ with $r_a=\|f_x\|^2$. The historical I1 offsets are 0.04 on the 3e/8 molecule and 0.05 on the Hund model. The small offset in `qr` is a separate control. Scale offsets and `row_floor` with squared amplitudes.

For I2, an independent uniform pilot estimates $\sum_a t_a X_a^\dagger X_a$. Its size is global. Normalize the trace to $2K$, then shrink 5% toward identity. The guide is
$$
\widetilde q_a=t_a\ell_a(G_0)+\epsilon\bar q,\qquad
\bar q=\operatorname{mean}_{\rm pilot}\{t_b\ell_b(G_0)\}.
$$
The default tilt is 0.85 with floor $10^{-8}$. The default $\epsilon=0.01$ scales a uniform tail. Its mixture weight depends on the unknown normalization. `PairPilot(samples=0)` uses $G_0=I$ and $\bar q=1$. A nonempty pilot with no positive mass fails. I2 refreshes the pilot at the next training draw. An audit shares one new, frozen guide across all groups and deletions. The reported errors are conditional on that guide. Repeat entire audits with fresh seeds to include pilot variability. Never pool samples across arbitrary pilots. Positive policies omit Tyler and require raw differentiable amplitudes at nodes. Extremely small positive masses can still give poor mixing and unreliable intervals.

### Refit and restore

```python
fit_check = loop.audit_kramers(
    seed=10430000, shape_solver="self_dual", fit_multiplier=2, batch_groups=True
)
independent = loop.audit_kramers(seed=10440000, sampling=i2, batch_groups=True)
print(independent.complete, independent.bias, independent.covariance)
```

These calls leave the example's volume training policy unchanged. The default audit has $M=9216$ primary tuples across 12 groups. Each deletion removes one group and its auxiliary chains and recomputes the entire estimate. `batch_groups=True` draws independent logical groups together with separate generators. Its proposal streams differ from the serial schedule. Use a fixed backend, rank count and grouping for replay. Reserve disjoint seed ranges, including the streams obtained by flipping bit 30 for auxiliary samples or bit 29 for a pilot (bit 0 is least significant). The cluster bootstrap uses bit 28. Persistent checkpoints include all training walkers and RNG states. A seeded `state.warmup_chains(sweeps, seed=...)` moves the walkers with temporary streams and preserves the training streams, including the pilot or auxiliary sampler. On CPU reserve disjoint low 32 seed bits. Resetting the chains clears their saved auxiliary stream. Use independent audit seeds for independent replicates.

Check `complete` before quoting errors. A failed deletion invalidates the covariance. Doublets separated by at most `degeneracy_gap_tol` or two jackknife standard errors are grouped. The affected individual errors are withheld. `diagnostics["cluster_bootstrap"]` records whole-group refits of cluster centroids, principal angles in radians and projector distances, including any failed refits. Increasing the number of groups cannot correct a common burn-in bias. Compare independent starts, longer burn-in, and a second measurement law.

```bash
torchrun --standalone --nproc-per-node=2 examples/kramers_marginal_nes.py \
    --input H2S-5-1.npz --no-ed --pilot-init --pairs 3 --steps 5 --audit off \
    --shape-solver self_dual --fit-multiplier 2 --cache-rows --checkpoint step5.h5
torchrun --standalone --nproc-per-node=2 examples/kramers_marginal_nes.py \
    --input H2S-5-1.npz --no-ed --pilot-init --pairs 3 --steps 10 --audit off \
    --shape-solver self_dual --fit-multiplier 2 --cache-rows --resume step5.h5 --checkpoint step10.h5
torchrun --standalone --nproc-per-node=2 examples/kramers_marginal_nes.py \
    --input H2S-5-1.npz --no-ed --pilot-init --pairs 3 --audit-only step10.h5 \
    --shape-solver self_dual --fit-multiplier 2 --cache-rows --audit full \
    --audit-sampler i2 --audit-seed 22050000 --batch-groups --output audit.json
```

`--steps` counts total committed updates. Reuse the training options on restore. For a separate volume measurement use `--audit-shape-solver` and `--audit-fit-multiplier`. Use `--sampler i1`, `qr` or `i2` without Tyler flags for positive training. `--write-input` and `--output` require new paths. JSON reports absolute chemical energies and gaps in Eh, mEh and inverse centimetres. Standard errors, leave-one-group-out spectra and cluster centroid quantiles use the base unit. Covariances use its square. The constant shifts absolute energies only. The JSON also records the training schedule and `mixing` diagnostics for spectral quantities followed by spatial occupations. The Hund model uses its own units.
