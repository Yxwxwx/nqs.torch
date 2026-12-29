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

Both scripts evolve a 6-spin periodic ring from $|+\rangle^{\otimes 6}$ under $H = -\sum_i Z_i Z_{i+1}$, where a nearest-neighbor Jastrow state reproduces the analytic magnetization curve $\langle M_x(t)\rangle = \cos^2(2t)$. `tdvp.py` sums all 64 basis configurations under adaptive RK45; `tvmc.py` draws 4,096 Metropolis samples at each fixed-step RK4 stage and measures observables on an isolated RNG stream.

## Variational equations and node-safe tangents

With bra-row matrix elements $H_{xy} = \langle x|H|y\rangle$, globally normalized weights $w_s \ge 0$ ($\sum_s w_s = 1$), real trainable parameters $\theta \in \mathbb{R}^P$, log derivatives $O_{s\mu} = \partial_{\theta_\mu}\log\psi(x_s)$, centered derivatives $D = O - \langle O\rangle_w$, and $\delta E = E_{\mathrm{loc}} - \langle E_{\mathrm{loc}}\rangle_w$, define $S = D^\dagger W D$, $F = D^\dagger W \delta E$, and $G = \operatorname{Re} S$. Projective McLachlan dynamics solves

$$G\dot{\theta} = +\operatorname{Im} F \quad (\text{real time}), \qquad G\dot{\theta} = -\operatorname{Re} F \quad (\text{imaginary time}),$$

through the realified least-squares kernel $\min_v \|\sqrt{W}(Dv - y)\|^2 + v^\top R v$ with $y = -i\delta E$ (real time) or $y = -\delta E$ (imaginary time).

- **Exact nodal tangents on `FullSumState`.** Whenever configurations reach wavefunction nodes ($\psi(x) = 0$ with $\partial_\theta\psi(x) \ne 0$), `TDVP` differentiates $a = e^{-s}\psi$ directly via `model.amplitude(x, log_scale=s)` with detached scale $s$. Models lacking `amplitude(x, log_scale=...)` raise `ValueError` at nodes rather than clamping or dropping zero rows.
- **Unregularized projection residual.** Every step reports $r = \sqrt{\operatorname{Var}(H) + v^\top G v - 2 v^\top b}$ from raw unmerged sample statistics. General real-parameter manifolds conserve static energy only when the tangent space is closed under multiplication by $i$ (e.g. paired Re/Im holomorphic parameterizations).

## Quick start

Given a compiled Hamiltonian `H`, observable `Mx`, and complex-capable `nn.Module` instances `model_fs` and `model_mc` (see [examples/tdvp.py](../examples/tdvp.py) and [examples/tvmc.py](../examples/tvmc.py) for the complete 6-spin ring setup):

```python
from nqs_torch.driver import TDVP
from nqs_torch.dynamics import integrators, sampling, solvers
from nqs_torch.sampler import MetropolisSampler
from nqs_torch.vqs import FullSumState, MCState

# 1. Deterministic FullSum TDVP with adaptive RK45 and spectral pseudoinverse
full = FullSumState(H.space, model_fs, max_states=4096)
exact_driver = TDVP(
    state=full,
    operator=H,
    propagation="real",
    solver=solvers.Spectral(hard_cutoff=1e-8, smooth_cutoff=0.0),
    integrator=integrators.RK45(dt=1e-3, atol=1e-6, rtol=0.0, norm="qgt"),
)
history = exact_driver.run(t_end=2.0, observe={"Mx": Mx})

# 2. Stochastic tVMC with fixed-step RK4 and fresh per-stage sampling
sampler = MetropolisSampler(H.space, n_chains=64, n_discard=8)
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
| `FullSumState` + `Euler`, `Heun`, `RK4`, adaptive `RK23` / `RK45` | Supported | Error norms: `"state"` (ray distance), `"qgt"` (raw $G_0$), `"parameter"`, or callable. Adaptive `RK23`/`RK45` default to `fsal=True` and invalidate cached stage 0 automatically across quenches, operator revisions, mutations, and restores. |
| `MCState` + fixed-step `Euler`, `Heun`, `RK4` | Supported | Requires exact local energy (`method="exact"`, `threshold=0.0`); `adaptive=True` and stochastic local-energy estimators are rejected on `MCState`. |
| `solvers.Spectral` ($\lambda, \rho \ge 0$; hard & 6th-order smooth cutoffs) | Supported | Rank-aware `eigh` with `cutoff_mode="eigenvalue"` or `"singular_value"`, plus real-force `snr_tol > 0` filtering on equal-weight fresh-stage MC Born draws. |
| `solvers.SVD` ($\lambda, \rho \ge 0$; $R = 0$ or strictly $R > 0$) | Supported | Budgeted thin SVD on $X$ ($R=0$) or whitened $X R^{-1/2}$ ($R>0$), always verifying primal linear residuals on the original parameter system. |
| `solvers.Dense`, `solvers.MinSR`, `solvers.MatrixFree` ($R > 0$) | Supported | `MinSR` supports `replicated`/`sharded`/`auto` storage, `cholesky`/`cg`/`auto` solves, `jacobi`/`nystrom` preconditioning, and tight-budget implicit dual CG. `MatrixFree` supports streaming diagonal preconditioning and verified `warm_start=True`. Use `solvers.recommend_solver(...)` for automatic selection. |
| `sampling.ResampleEachStage` / `ReweightWithinStep` | Supported (`MCState`) | `ReweightWithinStep(min_ess_fraction=...)` reweights stage ratios against stage 0 and aborts or resamples (`on_low_ess="resample_step"`) when importance ESS drops below threshold. |

## Time-dependent Hamiltonians, quenches, and frozen subspaces

- **Smooth $H(t)$ and piecewise quenches.** Pass a pure callable `operator(t) -> Hamiltonian` (or `operators.TimeDependentOperator`). For instantaneous quenches, use `operators.PiecewiseOperator([QuenchSegment(t0, tq, H_pre), QuenchSegment(tq, t1, H_post)])`—steps clip automatically to $t_q$, closing with $H(t_q^-)$ and opening the next segment with $H(t_q^+)$.
- **Operator identity.** Return a fresh Hamiltonian at each time, or update a mutable operator’s `.revision` when time changes. A custom operator can supply its version via `TimeDependentOperator(fn, revision_fn=...)`. RK23 and RK45 reuse the last derivative only when every rank still has a valid cache for the same live operator and revision.
- **Frozen parameter subspaces.** Set `p.requires_grad_(False)` on any parameter subset before instantiating `TDVP`; frozen parameters remain bit-for-bit invariant and are recorded in the dynamics checkpoint layout.

## Transactional execution, RNG stream isolation, and checkpoints

Every `step()` executes transactionally: stage failures, low-ESS aborts, adaptive rejections, or single-rank exceptions roll back parameters, buffers, physical time, step counter, RNG streams, and walker chains across all ranks. Production sampling, accepted-endpoint measurements (`TDVP.measurement_rng`), and optional `shadow_validation=True` run on strictly isolated RNG streams so turning on measurements never perturbs the trajectory.

`save_checkpoint(tdvp, path, fingerprint=...)` and `load_checkpoint(tdvp, path, fingerprint=...)` persist atomic HDF5 dynamics checkpoints (`format="nqs-torch-tdvp"`).

## Verified execution acceleration and hardware scope

- **FP64 Metropolis short-block CUDA Graphs (Ada SM89, PyTorch 2.12–2.14 + Triton).** Replays fixed-shape proposal blocks into preallocated buffers through a budgeted multi-stream LRU cache while falling back automatically on tight budgets, unsupported rules, CPU, or Volta (SM70).
- **FullSum caching and Ada CUDA Graph stages.** Uses automatic `chunk_size` planning, cached basis states, a 4-entry CSR LRU cache across Hamiltonians and observables, and bounded single-rank Ada SM89 `Dense` FullSum CUDA Graphs.
- **Multi-GPU sharded `MinSR` and CG (SM70 & SM89 NCCL).** Combines upper-triangular symmetric GEMM with `reduce_scatter_tensor` and GPU-resident block convergence checks in CG. See [Memory budgets](memory.md).

## Custom dynamics protocols

To prototype new dynamics methods without modifying `TDVP`, plug in a custom `EvolutionRHS` (`rhs=`), `TangentSolver` (`solver=`), `ExplicitRK(tableau=RKTableau(...))` (`integrator=`), or MC stage sampling policy (`sampling=`) from `nqs_torch.dynamics`.

---

Related: [Variational Monte Carlo](vmc.md) · [Memory budgets](memory.md) · [Documentation](README.md)
