# Time-Dependent Variational Principle (TDVP / tVMC)

[简体中文](zh/tdvp.md) · [Documentation](README.md)

`TDVP` evolves any PyTorch `nn.Module` wavefunction under a static, smoothly time-dependent $H(t)$, or piecewise-quenched `Hamiltonian` via real-parameter projective McLachlan dynamics ($\hbar = 1$). One unified driver dispatches across two evaluation backends while sharing integrators, tangent solvers, transactional rollback, and checkpointing:

- **FullSum TDVP (`FullSumState`)** — deterministic summation over a bounded symmetry sector, isolating the variational manifold's projection error from sampling noise.
- **Monte Carlo tVMC (`MCState`)** — stochastic estimation of the same variational equation using existing samplers and exact local-energy evaluation.

## Comparing FullSum TDVP and Monte Carlo tVMC

Run [examples/tdvp.py](../examples/tdvp.py) and [examples/tvmc.py](../examples/tvmc.py) on CPU with the base installation:

```bash
python examples/tdvp.py
python examples/tvmc.py
```

Both scripts evolve a 6-spin periodic ring from $|+\rangle^{\otimes 6}$ under $H = -\sum_i Z_i Z_{i+1}$, where a nearest-neighbor Jastrow state with coupling $it$ represents the exact evolving wavefunction and reproduces the analytic curve $\langle M_x(t)\rangle = \cos^2(2t)$. `tdvp.py` sums all 64 basis configurations under adaptive RK45; `tvmc.py` draws 4,096 Metropolis samples at each fixed-step RK4 stage and measures observables on an isolated RNG stream.

## Variational equations and node-safe tangents

With bra-row matrix elements $H_{xy} = \langle x|H|y\rangle$, globally normalized weights $w_s \ge 0$ ($\sum_s w_s = 1$), real trainable parameters $\theta \in \mathbb{R}^P$, log derivatives $O_{s\mu} = \partial_{\theta_\mu}\log\psi(x_s)$, centered derivatives $D = O - \langle O\rangle_w$, and $\delta E = E_{\mathrm{loc}} - \langle E_{\mathrm{loc}}\rangle_w$, define $S = D^\dagger W D$, $F = D^\dagger W \delta E$, and $G = \operatorname{Re} S$. Projective McLachlan dynamics solves

$$G\dot{\theta} = +\operatorname{Im} F \quad (\text{real time}), \qquad G\dot{\theta} = -\operatorname{Re} F \quad (\text{imaginary time}),$$

through the realified least-squares kernel $\min_v \|\sqrt{W}(Dv - y)\|^2 + v^\top R v$ with $y = -i\delta E$ (real time) or $y = -\delta E$ (imaginary time).

- **Exact nodal tangents on `FullSumState`.** Whenever configurations reach wavefunction nodes ($\psi(x) = 0$ with $\partial_\theta\psi(x) \ne 0$), `TDVP` differentiates $a = e^{-s}\psi$ directly via `model.amplitude(x, log_scale=s)` with detached scale $s$, forming $z = a / \sqrt{a^\dagger a}$, $B = (\partial_\theta a)/\sqrt{a^\dagger a}$, and $A = B - z(z^\dagger B)$ to solve $[\operatorname{Re}(A^\dagger A) + R]v = \operatorname{Re}(A^\dagger u)$ ($u = -i(Hz - Ez)$ or $-(Hz - Ez)$). Models lacking `amplitude(x, log_scale=...)` raise `ValueError` at nodes rather than clamping or dropping zero rows.
- **Unregularized projection residual.** Every step reports $r = \sqrt{\operatorname{Var}(H) + v^\top G v - 2 v^\top b}$ computed from raw unmerged sample statistics. General real-parameter manifolds are not automatically symplectic and conserve static energy only when the tangent space is closed under multiplication by $i$ (e.g. paired Re/Im holomorphic parameterizations).

## Quick start

```python
from nqs_torch.driver import TDVP
from nqs_torch.dynamics import integrators, sampling, solvers
from nqs_torch.vqs import FullSumState, MCState

# Deterministic FullSum TDVP with adaptive RK45 and spectral pseudoinverse
full = FullSumState(H.space, model_fs, max_states=4096)
exact_driver = TDVP(
    state=full,
    operator=H,
    propagation="real",
    solver=solvers.Spectral(hard_cutoff=1e-8, smooth_cutoff=0.0),
    integrator=integrators.RK45(dt=1e-3, atol=1e-6, rtol=0.0, norm="qgt"),
)
history = exact_driver.run(t_end=2.0, observe={"Mx": Mx})

# Stochastic tVMC with fixed-step RK4 and fresh per-stage sampling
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

Step counts accumulate accepted steps across calls and checkpoint restarts. Use `log_every` to measure observables at step multiples and `t_end`, or pass `times=[0.25, 0.5, 0.75]` for physical observation times (step `energy` reflects stage 0 at step start; pass `observe={"E": H}` when you also want endpoint energies).

## Supported combinations and explicit contract checks

Unsupported combinations raise `TDVPContractError` upfront rather than silently altering the algorithm:

| Component / combination | Status | Contract details |
| --- | --- | --- |
| `FullSumState` + `Euler`, `Heun`, `RK4`, adaptive `RK23` / `RK45` | Supported | Error norms: `"state"` (ray distance), `"qgt"` (raw $G_0$), `"parameter"`, or callable. Adaptive `RK23`/`RK45` default to `fsal=True` (cutting steady-state RHS calls from $4\to 3$ and $7\to 6$) and reuse stage 0 after rejected steps, invalidating automatically across quenches, operator revisions, external mutations, and restores. |
| `MCState` + fixed-step `Euler`, `Heun`, `RK4` | Supported | Requires exact local energy (`method="exact"`, `threshold=0.0`); `adaptive=True` and stochastic local-energy estimators are rejected on `MCState`. |
| `solvers.Spectral` ($\lambda, \rho \ge 0$; hard & 6th-order smooth cutoffs) | Supported | Rank-aware `eigh` with `cutoff_mode="eigenvalue"` or `"singular_value"`. Real-force SNR filtering (`snr_tol > 0`) is supported for dense equal-weight fresh-stage MC Born draws (using $N = \sum c_u$ for IID counts and ordered chain/time block means for MCMC; rejected on `FullSumState`, `ReweightWithinStep`, `MinSR`/`MatrixFree`, or tempered batches). |
| `solvers.SVD` ($\lambda, \rho \ge 0$; $R = 0$ or strictly $R > 0$) | Supported | Budgeted thin SVD on $X$ ($R=0$) or whitened $X R^{-1/2}$ ($R>0$; mixed zero/positive $R$ is rejected). Primal linear residual is always verified on the original parameter system. |
| `solvers.Dense`, `solvers.MinSR`, `solvers.MatrixFree` ($R > 0$) | Supported | `MinSR` supports `gram_storage` (`replicated`/`sharded`/`auto`), `solver` (`cholesky`/`cg`/`auto`), `preconditioner` (`auto`/`none`/`jacobi`/`nystrom`), whitened Woodbury dual solves, CUDA auto-sharding ($M \ge 8192$), and tight-budget implicit dual CG. `MatrixFree` supports streaming `preconditioner="diagonal"`, GPU block-checked CG, and verified `warm_start=True`. Use `solvers.recommend_solver(...)` for budget- and world-size-aware selection. |
| `sampling.ResampleEachStage` / `ReweightWithinStep` | Supported (`MCState`) | `ReweightWithinStep(min_ess_fraction=...)` reweights stage ratios against stage 0 (preserving `weights` and `counts`) and aborts or resamples the whole step (`on_low_ess="resample_step"`) when importance ESS drops below threshold. |

## Time-dependent Hamiltonians, quenches, and frozen subspaces

- **Smooth $H(t)$ and piecewise quenches.** Pass a pure callable `operator(t) -> Hamiltonian` (or `operators.TimeDependentOperator`; mutating an operator in place without incrementing `.revision` is rejected). For instantaneous quenches, use `operators.PiecewiseOperator([QuenchSegment(t0, tq, H_pre), QuenchSegment(tq, t1, H_post)])`—integrator steps clip automatically to $t_q$, closing with $H(t_q^-)$, flushing operator caches, and opening the next segment with $H(t_q^+)$.
- **Frozen parameter subspaces.** Set `p.requires_grad_(False)` on any parameter subset before instantiating `TDVP`. Frozen parameters remain bit-for-bit invariant, share storage across stage snapshots via `_version` guards, and are recorded in the dynamics checkpoint's active layout.

## Transactional execution, RNG stream isolation, and checkpoints

Every `step()` executes transactionally (`torch.no_grad()` `copy_`): stage failures, low-ESS aborts, adaptive step rejections, or single-rank exceptions roll back parameters, buffers, physical time, step counter, RNG streams, and walker chains across all ranks. Production sampling (`MCState.sampler_rng`, `estimator_rng`), accepted-endpoint measurements (`TDVP.measurement_rng`), and optional `shadow_validation=True` (`TDVP.validation_rng` with private chains) run on strictly isolated RNG streams so turning on measurements never perturbs the physical trajectory.

`save_checkpoint(tdvp, path, fingerprint=...)` and `load_checkpoint(tdvp, path, fingerprint=...)` persist atomic HDF5 dynamics checkpoints (`format="nqs-torch-tdvp"`) covering weights, active parameter layout, integrator/time/segment state, and all per-rank RNG and walker states.

## Verified execution acceleration and hardware scope

- **FP64 Metropolis short-block CUDA Graphs (Ada SM89, PyTorch 2.12–2.14 + Triton).** Replays fixed-shape proposal blocks into preallocated buffers through a budgeted multi-stream LRU cache (isolating production, measurement, and validation streams) while falling back automatically on tight budgets, unsupported rules, CPU, or Volta (SM70).
- **FullSum caching and Ada CUDA Graph stages.** All devices use automatic `chunk_size` planning, cached basis states, a 4-entry CSR LRU cache across Hamiltonians and observables, and budgeted raw $G_0$ retention; qualified single-rank Ada SM89 `Dense` FullSum stages additionally replay via a bounded CUDA Graph (falling back automatically at nodes or hooks).
- **Multi-GPU sharded `MinSR` and CG (SM70 & SM89 NCCL).** Combines upper-triangular symmetric GEMM with `reduce_scatter_tensor` (overlapped asynchronously on SM89 with control-stream failure rendezvous; synchronous on SM70) and GPU-resident block convergence checks in CG. See [Memory budgets](memory.md).

## Validation suites and custom dynamics protocols

Standalone validation scripts in `tools/validation/` reproduce standard community benchmarks: [tdvp_netket_ising.py](../tools/validation/tdvp_netket_ising.py) (10-spin 1D Ising quench), [tdvp_jvmc_ising.py](../tools/validation/tdvp_jvmc_ising.py) (6-spin unitary evolution), [tdvp_quantax_ising2d.py](../tools/validation/tdvp_quantax_ising2d.py) ($4\times 4$ 2D Ising quench), and [tvmc_laqx_hofstadter.py](../tools/validation/tvmc_laqx_hofstadter.py) ($8\times 6$ 4-fermion Hofstadter quench with frozen-backbone `NNBF`).

To prototype new dynamics methods without modifying `TDVP`, plug in a custom `EvolutionRHS` (`rhs=`), `TangentSolver` (`solver=`), `ExplicitRK(tableau=RKTableau(...))` (`integrator=`), or MC stage sampling policy (`sampling=`) from `nqs_torch.dynamics`.

---

[Variational Monte Carlo](vmc.md) · [Memory budgets](memory.md) · [Documentation](README.md)
