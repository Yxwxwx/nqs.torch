# Block inverse power iteration

[简体中文](zh/ipi.md) · [Excited states](excited_states.md) · [Ising ring](../examples/ipi_tfim.py) · [Molecular singlet](../examples/ipi_molecular.py)

**Experimental.** Use IPI when you can initialize a known eigenstate or cluster and follow it along a sequence of Hamiltonians. A shift alone cannot identify a root. Check the result against an independent physical measurement, especially near crossings.

## Transport one electron–phonon state

[The 30-site PPP–Peierls example](../examples/ipi_peierls.py) attempts one interval in FP64. It starts from an open-chain Hückel singlet and the oscillator vacuum. The optical state adds the two spin excitations coherently. The proposal samples their incoherent mixture and a uniform tail so a node can still contribute to the residual.

`PeierlsChain` takes int64 rows ordered as up occupations, down occupations and phonon numbers. For the separate `TwoSurface` operator, each row contains only the vibrational occupations. Joint parity selects the electronic surface. Both operators generate neighbors on demand.

`VibronicPath.driver(model, samples)` builds a single-state `ExcitedVMC`. The anchor determines the initial branch. The integer in `target=(0,)` labels it for restart. It cannot select an eigenstate by itself. With `ProductPolicy(backend="pools", tolerance=0.004)`, the driver contracts independently sampled electronic and vibrational factors without materializing all pairs. The pool estimator evaluates each distinct oscillator string once per rank and sums its draw weights using the original global sample count. Independent checks retain every observation. The default `"joint"` uses IID configurations. Both use fresh joint rows to check the realized wavefunction. The tolerance is a residual norm in the energy units of the Hamiltonian.

If one vibration dominates the fluctuations, try `ProductPolicy(tolerance=0.004, sum_mode=0)`. The joint backend sums all levels of the first vibrational mode in the projected equation. Count from zero, excluding electronic sites. This costs up to one row per level for each draw of the other coordinates. Fitting and approval still use independent joint samples. Use a product guide with per-mode cutoffs and no total occupation cutoff.

The experimental driver currently runs in one process. Supply a sample count divisible by eight. To continue, pass `checkpoint="path.pt"`, then recreate the same driver and policy with `resume=True` on the next `transport` call. A rejected interval restores the model and consumes its draws. Inspect `result.coordinate`, `reason` and `estimates`. Only τ = 1 reaches the physical operator. A candidate still needs an independent check of branch identity and precision.

## Follow a molecular branch with Monte Carlo

[H₆](../examples/ipi_h6.py) uses one spin-adapted output for the ninth triplet, counting from zero. [O₂](../examples/ipi_o2.py) follows three excited triplets together. Both start from restricted open-shell orbital energies. Set `ne` to the active alpha and beta counts, `c0` to the reference energy minus the active occupied orbital energy sum and `ecore` to the constant in the interacting Hamiltonian. Keep one orbital order throughout.

```python
from nqs_torch.driver import IPIBranch, IPIPolicy, MolecularPath

path = MolecularPath(eps=eps, ne=(4, 2), c0=c0, h1e=h1e, g2e=g2e, ecore=ecore)
target = IPIBranch(anchor=(1, 3, 3, 0, 1, 0), root=8)
support = path.prepare(target)
rows = support.sampling(128, first=32, capacity=64)
vmc = support.driver(rows, seed=32001, floor=0.02, rcond=1e-6, lift="ket", guard_ridge_rel=0.003)
result = vmc.transport(
    path=path,
    target=target,
    policy=IPIPolicy(segments=16, acceptance="paired"),
    max_seconds=600,
    checkpoint="h6.chk",
)
print(result.status, result.coordinate, result.estimates)
```

Local codes 0, 1, 2 and 3 denote empty, alpha, beta and double occupation. To keep a cluster, use `IPICluster(path.first_shell(), (1, 2, 3))` with the O₂ integrals. The complete initial shell fixes the slopes that separate the three targets from the guard. The builder expects a highest-weight, even-electron sector and a shell of spin-pure configurations. An ambiguous boundary raises `anchor_unresolved`.

The model starts exactly at the anchor. A frozen initial copy cancels the initial network, leaving all live parameters trainable. Each fit draws the core, a sample of high-residual configurations and a uniform tail without replacement. Rank partitions share one global draw. One-hop neighbors enter both the action and its derivative, including rows where the amplitude vanishes. Those neighbors can span the whole sector even when only a few centers are sampled.

```sh
python examples/ipi_h6.py --attempts 3
python examples/ipi_h6.py --resume
NQS_DEVICE=cuda python examples/ipi_o2.py
```

The scripts use the optional `pyscf` extra or accept `--integrals file.npz` with `eps, ne, c0, h, g, ecore`. Keep the orbital archive and HDF5 checkpoint together. Recreate the same recipe, ranks and time budget with `resume=True`. Pausing consumes the elapsed time. Rejected steps consume fresh samples.

`paused` permits continuation. For `unresolved`, inspect `reason`, the last committed `coordinate` and the Hamiltonian used for the measurement (`estimates["evaluated_at"]` when available). A `candidate` passed empirical checks on independent panels. Verify its spin, branch and residual independently before reporting an excitation. Within a cluster, compare subspaces because the columns can rotate.

### Choose how to update the network

Different parameter changes can produce the same tangent on the sampled rows. With `lift="ket"`, the solver chooses the change that minimizes squared horizontal motion on the unique one-hop configurations, including the centers, plus a ridge penalty. It then rebuilds the signed inverse equation in these coordinates. The ridge scale is `guard_ridge_rel` times the RMS row norm of the fitted tangent. The solver uses a direct factorization for small guards and projected conjugate gradients for larger ones. A large guard can still require derivatives on nearly the entire sector.

`lift="sampled_ket", guard_rows=b` keeps all distinct centers and samples up to `b` additional visited configurations with inverse inclusion weights. This reduces the guard cost but can miss important directions. The default `"euclidean"` retains the minimum parameter norm.

With `acceptance="paired"`, one fresh panel chooses the step size and another can veto it. Four fresh panels compare both ends at the same trial Hamiltonian before advancing. A rejected segment restores its initial parameters and may be bisected. A paused checkpoint can contain a trial state beyond the last committed coordinate. Use the same policy on resume. Omit the new options when restarting legacy runs.

For a first-segment prediction, set `start="predictor"` on the paired policy. A temporary first-order amplitude table guides a neural fit. Only the network with its original anchor enters transport. This option adds work and can fail to reproduce the analytic improvement.

## Choose the equation

All three methods use `ExcitedVMC`. Match the state, objective and solver to the physical task.

| Task | State and sampling | Objective | Preconditioner |
|---|---|---|---|
| Lowest joint subspace | Multiple states, `NESMetropolis` tuples or `ExactSum` | `NES()` | `MinSR(diag_shift=1e-3)` |
| One state in a known window | One state, physical rows | `ShiftedTarget(omega)` | `MinSR(diag_shift=1e-3)` |
| Track an initialized branch or block | One or more states, physical rows with exact neighbors | `BlockIPI(shift="ritz")` or a fixed real shift | `IPISolver()` |

For a fixed Hamiltonian and an initialized model, one step looks like this.

```python
import torch
from nqs_torch.driver import ExcitedVMC
from nqs_torch.objective import BlockIPI
from nqs_torch.optimizer import IPISolver
from nqs_torch.sampler import ExactSum
from nqs_torch.vqs import MultiState

state = MultiState(H.space, model=model, sampling=ExactSum())
objective = BlockIPI(shift="ritz")
vmc = ExcitedVMC(
    H,
    state=state,
    objective=objective,
    preconditioner=IPISolver(),
    optimizer=torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1.0),
)
step = vmc.step()
current = objective.evaluate(H, state)
print(current.diagnostics["ritz_energies"], current.loss.sqrt())
```

The step record describes the incoming state. The second evaluation measures the new parameters and can draw another batch. At a wavefunction node, implement `amplitude(x, *, log_scale=0.0)` as the differentiable raw wavefunction times `exp(-log_scale)`. Exponentiating a singular log derivative loses the derivative at the node.

## What the step solves

The physical rows whiten the model columns to $Q$. Write $L=Q^\dagger HQ$ and $R=HQ-QL$. The horizontal tangent $T$ removes rotations and changes of column normalization. In real parameter coordinates the solver uses

$$
\operatorname{Re} T^\dagger [H(Td)-(Td)\Omega]
= -\operatorname{Re} T^\dagger R.
$$

A scalar shift sets $\Omega=\omega I$. The Ritz option uses the Hermitian part of $L$ at every step. The solver compresses the tangent by thin SVD. Exact sums preserve signed curvature, while sampled rows use a general SVD of the reduced operator. Plain SGD applies the step once. `transport()` checks finite steps on an independent panel. A bare `vmc.step()` provides numerical rollback but cannot certify identity or guarantee a smaller residual.

`physical_energy` is the sum of the Ritz energies. `loss` is the mean squared column residual. The force is the half-gradient of the energy trace. A small linear-system defect or a small residual alone cannot rule out the wrong state.

## Exact-sum examples and memory

```sh
python examples/ipi_tfim.py
python examples/ipi_molecular.py
NQS_DEVICE=cuda python examples/ipi_molecular.py
```

The molecular example requires the `pyscf` extra. Both examples use FP64 and exact sums over 16 configurations. For $B$ global rows, $m$ columns and $p$ real parameters, the two real designs alone use $16 Bmp$ bytes, doubled for complex amplitudes. With 120 rows, three real columns and 7,352 parameters this lower bound is 40.4 MiB. Neighbor derivatives, SVD, the candidate map and transactional copies add to the peak. Each rank retains the global designs. Use `MultiState(..., memory=MemoryPolicy(budget_bytes=...))` from `nqs_torch.memory` to bound the workspace. An insufficient budget raises an error.

The [scalar transport paper](https://arxiv.org/abs/2510.15030v2) motivates the method. The molecular block equation, Ritz shift and trial controls are experimental extensions. The isolated author adapter uses its own log-derivative convention.
