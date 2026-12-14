# Time-Dependent Variational Principle (TDVP / tVMC)

[简体中文](zh/tdvp.md) · [Documentation](README.md)

`TDVP` evolves any PyTorch `nn.Module` wavefunction under a static, time-dependent, or piecewise-quenched `Hamiltonian` using real-parameter projective McLachlan dynamics ($\hbar = 1$). The same driver dispatches to two evaluation backends without duplicating the integration loop:

- **FullSum TDVP** (`FullSumState`): deterministic summation over a bounded Hilbert sector, eliminating sampling noise while retaining the variational projection error of the ansatz.
- **Monte Carlo tVMC** (`MCState`): stochastic estimation of the same variational equation using existing samplers and exact local-energy evaluation.

## Compare the two routes

Run [tdvp.py](../examples/tdvp.py) and [tvmc.py](../examples/tvmc.py) on CPU with the base installation.

```bash
python examples/tdvp.py
python examples/tvmc.py
```

Both scripts evolve six spins on a ring from $|+\rangle^{\otimes 6}$ under $H=-\sum_i Z_i Z_{i+1}$. The nearest-neighbor Jastrow wavefunction represents the exact evolving state with coupling $it$. Each script prints the transverse magnetization per site alongside $\langle M_x(t)\rangle=\cos^2(2t)$. Compare the state and integrator in section B. TDVP sums all 64 configurations with adaptive RK45. tVMC draws 4,096 Metropolis samples at each fixed-step RK4 stage and uses a separate random stream for measurements.

## Equations and conventions

With bra-row matrix elements $H_{xy} = \langle x|H|y\rangle$, globally normalized weights $w_s \ge 0$ ($\sum_s w_s = 1$), real trainable parameters $\theta \in \mathbb{R}^P$, log derivatives $O_{s\mu} = \partial_{\theta_\mu}\log\psi(x_s)$, centered derivatives $D = O - \langle O\rangle_w$, and $\delta E = E_{\mathrm{loc}} - \langle E_{\mathrm{loc}}\rangle_w$, define

$$
S = D^\dagger W D, \qquad F = D^\dagger W \delta E, \qquad G = \operatorname{Re} S.
$$

Projective McLachlan dynamics solves the real-coordinate linear system

$$
G\dot{\theta} = +\operatorname{Im} F \quad (\text{real time}), \qquad
G\dot{\theta} = -\operatorname{Re} F \quad (\text{imaginary time}),
$$

via the shared realified least-squares kernel $\min_v \|\sqrt{W}(Dv - y)\|^2 + v^T R v$ with $y = -i\delta E$ (real time) or $y = -\delta E$ (imaginary time). Legacy `VMC` continues to pass $y = 2\delta E$ through its existing wrappers.

On `FullSumState`, states containing nodes ($\psi(x) = 0$ with $\partial_\theta \psi(x) \ne 0$) are differentiated directly through `model.amplitude(x, log_scale=s)` with detached scale $s$:

$$
a = e^{-s}\psi, \qquad z = \frac{a}{\sqrt{a^\dagger a}}, \qquad
B = \frac{\partial_\theta a}{\sqrt{a^\dagger a}}, \qquad A = B - z(z^\dagger B),
$$

solving $[\operatorname{Re}(A^\dagger A) + R]v = \operatorname{Re}(A^\dagger u)$ with $u = -i(Hz - Ez)$ or $u = -(Hz - Ez)$. If a node is encountered and the model does not provide `amplitude(x, log_scale=...)`, `TDVP` raises a `ValueError` rather than clamping or dropping zero rows.

For any regularized solution $v$, the reported projection residual uses the full unregularized expression

$$
r = \sqrt{\operatorname{Var}(H) + v^T G v - 2 v^T b},
$$

computed from raw unmerged sample statistics rather than coalesced center means. Note that general real-coordinate McLachlan manifolds are not automatically symplectic and do not universally conserve static energy unless the tangent space is closed under multiplication by $i$ (for example, full complex states or holomorphic complex-parameterized ansätze expressed in paired Re/Im coordinates).

## Quick start

```python
from nqs_torch.driver import TDVP
from nqs_torch.dynamics import integrators, sampling, solvers
from nqs_torch.vqs import FullSumState, MCState

# FullSum TDVP with adaptive RK45 and spectral pseudoinverse
full = FullSumState(H.space, model_fs, max_states=4096)
exact_driver = TDVP(
    state=full,
    operator=H,
    propagation="real",
    solver=solvers.Spectral(hard_cutoff=1e-8, smooth_cutoff=0.0),
    integrator=integrators.RK45(dt=1e-3, atol=1e-6, rtol=0.0, norm="qgt"),
)
history = exact_driver.run(t_end=2.0, observe={"Mx": Mx})

# Monte Carlo tVMC with fixed-step RK4 and fresh per-stage sampling
mc = MCState(sampler, model_mc, n_samples=4096, seed=123)
mc_driver = TDVP(
    state=mc,
    operator=H,
    propagation="real",
    solver=solvers.MinSR(diag_shift=1e-4, gram_storage="auto", solver="auto"),
    integrator=integrators.RK4(dt=1e-3),
    sampling=sampling.ResampleEachStage(),
)
mc_history = mc_driver.run(t_end=1.0, observe={"Mx": Mx})
```

The step number counts accepted steps across calls and restarts. Set `log_every` to measure at multiples of that interval and at the final endpoint. For physical observation times, use `run(t_end=1.0, times=[0.25, 0.5, 0.75], observe={"Mx": Mx})`. The driver includes the final time and keeps every accepted step in the returned history. The built-in solver reports `energy` at the start of the step. Use `observe={"E": H}` for the endpoint energy of a static Hamiltonian.

## Supported combinations and explicit boundaries

`TDVP` enforces mathematical and statistical contracts upfront and rejects unsupported combinations with `TDVPContractError` rather than silently changing algorithms:

| Component / combination | Status | Notes |
| --- | --- | --- |
| `FullSumState` + `Euler` / `Heun` / `RK4` / adaptive `RK23` / `RK45` | Supported | Adaptive norms: `"state"` (cancellation-safe ray distance), `"qgt"` (raw unregularized metric, retaining budgeted $G_0$ when materialized while freeing $A$/$X$), `"parameter"`, or custom callable. Deterministic `FullSumState` + `McLachlanRHS` supports FSAL (`fsal=True` default on `RK23`/`RK45`: steady-state $4\to 3$ and $7\to 6$ RHS evals) and rejected-step stage-0 reuse, automatically invalidated across quenches, operator revisions, external parameter/buffer mutations, and checkpoint restores. |
| `MCState` + fixed `Euler` / `Heun` / `RK4` | Supported | Exact local-energy estimator (`method="exact"`, `threshold=0.0`) |
| `MCState` + `adaptive=True` | Rejected | Ordinary embedded RK differences are corrupted by fresh-stage sampling noise |
| `solvers.Spectral` ($\lambda \ge 0$, $\rho \ge 0$, hard & 6th-order smooth cutoffs) | Supported | Rank-aware `eigh`; supports `cutoff_mode="eigenvalue"` or `"singular_value"` |
| `solvers.SVD` ($\lambda \ge 0$, $\rho \ge 0$, hard & 6th-order smooth cutoffs) | Supported ($R=0$ or all $r_i > 0$; mixed zero/positive $R$ rejected) | Budget-bounded direct thin SVD on $X=[\operatorname{Re}(A);\operatorname{Im}(A)]$ ($R=0$) or whitened $X_w=X R^{-1/2}$ ($R>0$). Cutoffs, `effective_rank`, and `condition_number` ($\sigma_{\max}/\sigma_{\min,\text{retained}}$) apply to $X$ or $X_w$; when filtering is enabled, $R>0$ `SVD` is not automatically equivalent to `Spectral` on $G+R$ at the same cutoff value. Linear residual is always evaluated on the original parameter equation. |
| `solvers.Dense` / `solvers.MinSR` / `solvers.MatrixFree` | Supported | Requires strictly positive regularization; `MinSR` enforces `gram_storage` (`replicated`/`sharded`/`auto`), `solver` (`cholesky`/`cg`/`auto`), `preconditioner` (`auto`/`none`/`jacobi`/`nystrom`), `tolerance`, exact whitened Woodbury dual solve on both `MCState` and `FullSumState`, CUDA multi-GPU auto-sharding ($M \ge 8192$), and tight-budget implicit dual CG fallback. `MatrixFree` supports optional streaming O(chunk × P) `preconditioner="diagonal"`, GPU block-checked CG, and transactional parameter-space `warm_start=True` (always verified against true primal residual). Use `solvers.recommend_solver(...)` for semantics-, world-size-, factored-, and budget-aware selection. |
| Real-force SNR (`Spectral(snr_tol > 0)`) | Supported (MC + dense + fresh equal-weight Born draws) | Uses `Im(D* δE)` (real) / `-Re(D* δE)` (imag), true global $N = \sum c_u$ for IID counts, and ordered chain/time block-means for MCMC |
| SNR + `FullSumState`, `ReweightWithinStep`, `MinSR`/`MatrixFree`, tempered/weighted batches, or MCMC without `chain_ids`/`time_ids` | Rejected | No silent dense fallback or invalid IID variance formula |
| `sampling.ReweightWithinStep(min_ess_fraction=...)` | Supported (`MCState`) | Global stabilized log ratios preserving base `weights` and `counts`, count-compressed importance ESS $= (\sum c a)^2 / \sum c a^2$, rollback or bounded whole-step resample retry on low ESS. Note that importance ESS only measures reweighting weight degeneracy relative to the stage-0 anchor; when using Metropolis chains, monitor chain autocorrelation ($\tau_{\mathrm{int}}$) and acceptance rate separately for slow observables. |
| Direct / semistochastic local-energy estimators in `TDVP` | Rejected | Preserved in `VMC`; current `TDVP` requires exact local energy |

## Time-dependent Hamiltonians, quenches, and frozen parameters

- **Smooth $H(t)$**: pass a pure callable `operator(t) -> Hamiltonian` (or wrap in `operators.TimeDependentOperator`). Returning the same mutable object at different times without incrementing `.revision` is rejected so `FullSumState` CSR caches are never stale.
- **Piecewise quenches**: pass `operators.PiecewiseOperator([operators.QuenchSegment(t0, tq, H_pre), operators.QuenchSegment(tq, t1, H_post)])`. Step sizes clip to every breakpoint so the closing stage uses $H(t_q^-)$, caches flush across the discontinuity, and the opening stage of the next segment uses $H(t_q^+)$.
- **Frozen parameter subspaces**: set `p.requires_grad_(False)` on any parameter subset before constructing `TDVP`. Frozen parameters still participate in the forward pass, remain bit-for-bit unchanged, and are recorded alongside the exact active parameter layout in dynamics checkpoints. Stage tangents snapshot active parameters and registered buffers while sharing immutable frozen backbones via identity/`_version` checks (mutating a frozen parameter after stage construction, or mutating registered buffers inside `forward` during derivative evaluation, raises `TDVPContractError`). Factored `NNBF` adapters automatically fall back to exact autograd when a subset is frozen.

## Transactional steps, RNG isolation, memory budgets, and checkpoints

Every `step()` executes transactionally: parameters are bound via `torch.no_grad()` `copy_` (never `.data`), and any stage error, low-ESS abort, adaptive rejection, or rank-local distributed failure rolls back parameters, buffers, physical time, step index, RNG states, and sampler chains consistently across all ranks. Standalone `measure()` also executes transactionally on the diagnostic stream: failures roll back measurement RNG, measurement estimator RNG, and measurement chains across ranks without rolling back previously accepted dynamics steps. Diagnostic sampling (`measure()` and `shadow_validation=True`) shares `MCState`'s rank-local/collective sampling coordination path.

Production sampling (`MCState.sampler_rng`, `estimator_rng`), accepted-endpoint measurements (`TDVP.measurement_rng`), and optional shadow validation (`shadow_validation=True`, `TDVP.validation_rng` with an independent sampler state) use separate RNG streams. Enabling observables or shadow diagnostics does not alter the production trajectory. Note that step-level `projection_residual` is evaluated at stage 0 (step start), whereas `observables` are evaluated at the committed step endpoint; accuracy assessment should distinguish variational projection error, time-integration error, Monte Carlo statistical error, and regularization/filtering bias.

When `MCState` carries a `MemoryPolicy`, `TDVP` reserves live bytes for accepted/trial vectors, RK slopes, transactional snapshots, and step-local anchors before planning estimator and solver workspaces.

## Verified execution acceleration and hardware scope

- **FP64 Metropolis short-block CUDA Graphs** (`MetropolisSampler`, qualified on NVIDIA Ada SM89 with PyTorch 2.12–2.14, Triton, and `CUDAGraph.register_generator_state`): replays bounded proposal blocks into preallocated output buffers with a budgeted multi-stream LRU cache (preventing mutual eviction across production, endpoint measurement, and shadow validation streams). Live in-place parameter updates, RNG rollback, hooks/storage invalidation, and `MemoryPolicy` accounting are preserved; unsupported models, rules, tight budgets, CPU, and Volta (SM70) automatically use the portable eager/Triton path.
- **FullSum execution and Ada CUDA Graph stages** (`FullSumState` + `McLachlanRHS`): all devices benefit from budget-bounded automatic `chunk_size`, cached immutable basis configurations (`sample()` returns a mutable clone), a bounded 4-entry CSR LRU cache across Hamiltonian and observable evaluations, batched single-sync stage diagnostics, and budgeted raw $G_0$ retention. On qualified Ada SM89 CUDA runtimes (PyTorch 2.12–2.14), single-rank pure-tensor `Dense` FullSum stages additionally replay via a bounded CUDA Graph, falling back automatically to the eager/amplitude path on nodes, hooks, buffer mutations, or tight budgets. Volta (SM70) and CPU retain the portable reference path without unverified graph capture.
- **Distributed multi-GPU MinSR and CG** (`MinSR` / `MatrixFree`): on NVIDIA SM70 and SM89 with NCCL, row-sharded Gram assembly uses upper-triangular symmetric GEMM and `reduce_scatter_tensor`, while CUDA CG uses GPU-resident block convergence checks and zero-allocation workspace/preconditioner reuse. Asynchronous Gram reduction overlap (with control-stream failure-coordination rendezvous) is enabled on Ada (SM89); Volta (SM70) uses the verified synchronous reduction path. See [Memory budgets](memory.md) for planning details.

`save_checkpoint(tdvp, path, fingerprint=...)` and `load_checkpoint(tdvp, path, fingerprint=...)` publish atomic HDF5 dynamics checkpoints (`format="nqs-torch-tdvp"`) containing full model state, exact active-parameter metadata, integrator/time/segment state, and per-rank CPU/CUDA/sampler/measurement/validation RNG and chain states, while keeping legacy `VMC` v2 checkpoints unchanged. Restart requires matching world size, device type, fingerprint, and active layout.

## Reference benchmark scripts and extension points

Four standalone benchmark drivers reproduce the physical protocols of the reference NQS dynamics manuals with machine-readable manifests and trajectories:

- [tools/validation/tdvp_netket_ising.py](../tools/validation/tdvp_netket_ising.py) — 10-spin 1D PBC Ising quench (NetKet protocol: FullSum RK23, fixed-step MC RK4, independent 1024-dim ED, plus 2-spin precession)
- [tools/validation/tdvp_jvmc_ising.py](../tools/validation/tdvp_jvmc_ising.py) — 6-spin 1D PBC Ising unitary evolution (jVMC 2.0 protocol: FullSum RK45 + `Spectral`, independent 64-dim ED, MC extension)
- [tools/validation/tdvp_quantax_ising2d.py](../tools/validation/tdvp_quantax_ising2d.py) — $4 \times 4$ 2D PBC Ising quench (Quantax protocol: sparse Krylov ED for both ideal $|+\rangle^{\otimes 16}$ and prepared NQS states, FullSum and MC Heun with chain resets)
- [tools/validation/tvmc_laqx_hofstadter.py](../tools/validation/tvmc_laqx_hofstadter.py) — $8 \times 6$ OBC 4-fermion Hofstadter quench (LaQX protocol: frozen-backbone NNBF + trainable complex head, RK4 + 6th-order smooth spectral filter, endpoint and RK4 stage-averaged densities, optional sparse Krylov ED)

To prototype new dynamics algorithms without rewriting `TDVP`, `Hamiltonian`, or ansätze, replace a single layer via the protocols in `nqs_torch.dynamics`:

- Custom variational equation / target: pass `rhs=` implementing `EvolutionRHS.evaluate(time, parameters, context) -> RHSResult` (empty `diagnostics={}` is accepted; physical fields default to `None` on `TDVPStep`).
- Custom linear solver or filter: pass `solver=` implementing `TangentSolver.solve(problem) -> (SolveResult, rhs_raw)`, where `problem.tangent.jvp`, `problem.tangent.adjoint`, and `problem.target` all share the same Euclidean residual space for both `FullSumState` and `MCState`.
- Custom RK scheme: instantiate `integrators.ExplicitRK(tableau=integrators.RKTableau(...), ...)`.
- Custom MC stage policy: pass `sampling=` implementing `stage_samples(state, *, context, estimator)`.

---

[Variational Monte Carlo](vmc.md) · [Memory budgets](memory.md) · [Documentation](README.md)
