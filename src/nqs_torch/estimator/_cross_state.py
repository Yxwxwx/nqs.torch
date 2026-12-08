"""Independent cross-state subspace estimation, generalized Ritz solver, and transition observables."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch

from nqs_torch._wavefunction import model_device
from nqs_torch.distributed import SampleParallel
from nqs_torch.local_energy._action import apply_operator, apply_operator_pair

from ._spin import SpinSquaredOperator


@dataclass(frozen=True)
class GeneralizedRitzResult:
    """Physical whitening and generalized Ritz eigenproblem solution."""

    energies: torch.Tensor
    eigenvectors: torch.Tensor
    gram_eigenvalues: torch.Tensor
    effective_rank: int
    rank_deficient: bool
    orthonormality_error: float
    anti_hermitian_S_norm: float
    anti_hermitian_H_norm: float
    min_gram_eigenvalue: float
    nes_direct_eigenvalues: torch.Tensor | None = None


@dataclass(frozen=True)
class SubspaceEstimate:
    """Frozen-parameter subspace S/H/O estimate, Ritz roots, transitions, and diagnostics."""

    energies: torch.Tensor
    eigenvectors: torch.Tensor
    overlap: torch.Tensor
    normalized_overlap: torch.Tensor
    hamiltonian: torch.Tensor
    gram_eigenvalues: torch.Tensor
    effective_rank: int
    rank_deficient: bool
    orthonormality_error: float
    anti_hermitian_S_norm: float
    anti_hermitian_H_norm: float
    physical_residual_norms: torch.Tensor | None = None
    variances: torch.Tensor | None = None
    spin_squared: torch.Tensor | None = None
    spin_variances: torch.Tensor | None = None
    observables: dict[str, torch.Tensor] = field(default_factory=dict)
    raw_observables: dict[str, torch.Tensor] = field(default_factory=dict)
    nes_direct_eigenvalues: torch.Tensor | None = None
    energy_errors: torch.Tensor | None = None
    gap_errors: torch.Tensor | None = None
    log_scales: torch.Tensor | None = None
    sampling_diagnostics: dict[str, Any] = field(default_factory=dict)


def solve_generalized_ritz(
    overlap: torch.Tensor,
    hamiltonian: torch.Tensor,
    *,
    rank_tol: float = 1e-10,
    require_full_rank: bool = False,
    hermitian_tol: float | None = None,
    compute_nes_direct: bool = True,
) -> GeneralizedRitzResult:
    """Solve H C = S C diag(E) via Hermitian whitening with explicit rank and Hermiticity diagnostics.

    Never clamps negative Gram eigenvalues or silently takes ``.real`` of non-Hermitian
    eigenvectors. Inspects anti-Hermitian norms first and retains complex eigenvalues
    of ``S^{-1} H`` separately as ``nes_direct_eigenvalues``.
    """
    if (
        overlap.ndim != 2
        or overlap.shape[0] != overlap.shape[1]
        or overlap.shape != hamiltonian.shape
    ):
        raise ValueError("overlap and hamiltonian must be matching square [K, K] matrices")
    k = overlap.shape[0]
    dtype = (
        torch.complex128 if (overlap.is_complex() or hamiltonian.is_complex()) else torch.float64
    )
    S_raw = overlap.detach().to(dtype)
    H_raw = hamiltonian.detach().to(dtype)

    if not torch.isfinite(S_raw).all() or not torch.isfinite(H_raw).all():
        raise ValueError("overlap and hamiltonian matrices must be finite")

    S_ah = 0.5 * (S_raw - S_raw.mH)
    H_ah = 0.5 * (H_raw - H_raw.mH)
    s_norm = float(torch.linalg.norm(S_raw).item())
    h_norm = float(torch.linalg.norm(H_raw).item())
    ah_s = float(torch.linalg.norm(S_ah).item())
    ah_h = float(torch.linalg.norm(H_ah).item())
    if hermitian_tol is not None:
        if ah_s > hermitian_tol * max(1.0, s_norm):
            raise ValueError(
                f"overlap matrix anti-Hermitian component {ah_s:.3e} exceeds tolerance"
            )
        if ah_h > hermitian_tol * max(1.0, h_norm):
            raise ValueError(
                f"Hamiltonian matrix anti-Hermitian component {ah_h:.3e} exceeds tolerance"
            )

    S_herm = 0.5 * (S_raw + S_raw.mH)
    H_herm = 0.5 * (H_raw + H_raw.mH)

    gram_eigs, U = torch.linalg.eigh(S_herm)
    min_eig = float(gram_eigs[0].item())
    max_eig = float(gram_eigs[-1].item())
    if max_eig <= 0.0:
        raise ValueError(f"overlap Gram matrix has nonpositive spectrum (max eig = {max_eig:.3e})")
    if min_eig < -max(1e-8, rank_tol) * max_eig:
        raise ValueError(
            f"overlap Gram matrix has significant negative eigenvalue {min_eig:.3e} "
            f"(max eig = {max_eig:.3e}); check sampling weights or Hermiticity"
        )

    keep = gram_eigs > rank_tol * max_eig
    eff_rank = int(keep.sum().item())
    rank_deficient = eff_rank < k
    if require_full_rank and rank_deficient:
        raise ValueError(
            f"subspace Gram matrix is rank-deficient: effective rank {eff_rank} < K={k} "
            f"(eigenvalues={gram_eigs.tolist()})"
        )
    if eff_rank == 0:
        raise ValueError("subspace Gram matrix has zero effective rank")

    U_keep = U[:, keep]
    s_keep = gram_eigs[keep]
    W = U_keep * s_keep.rsqrt()[None, :]
    H_white = W.mH @ H_herm @ W
    H_white = 0.5 * (H_white + H_white.mH)
    energies, V = torch.linalg.eigh(H_white)
    C = W @ V

    ident = torch.eye(eff_rank, dtype=dtype, device=C.device)
    ortho_err = float(torch.linalg.norm(C.mH @ S_herm @ C - ident).item())

    nes_direct = None
    if compute_nes_direct and not rank_deficient:
        try:
            nes_mat = torch.linalg.solve(S_raw, H_raw)
            nes_direct = torch.linalg.eigvals(nes_mat)
        except RuntimeError:
            nes_direct = None

    return GeneralizedRitzResult(
        energies=energies.to(torch.float64),
        eigenvectors=C,
        gram_eigenvalues=gram_eigs.to(torch.float64),
        effective_rank=eff_rank,
        rank_deficient=rank_deficient,
        orthonormality_error=ortho_err,
        anti_hermitian_S_norm=ah_s,
        anti_hermitian_H_norm=ah_h,
        min_gram_eigenvalue=min_eig,
        nes_direct_eigenvalues=nes_direct,
    )


def subspace_principal_angles(U: torch.Tensor, V: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Compute principal angles (radians) and projector distance ||P_U - P_V||_F between subspaces.

    Inputs ``U`` [D, m] and ``V`` [D, m] need not be orthonormal; QR orthonormalization
    is performed internally. Suitable for degenerate and near-degenerate clusters.
    """
    dtype = torch.complex128 if (U.is_complex() or V.is_complex()) else torch.float64
    qu, _ = torch.linalg.qr(U.to(dtype), mode="reduced")
    qv, _ = torch.linalg.qr(V.to(dtype), mode="reduced")
    svals = torch.linalg.svdvals(qu.mH @ qv).clamp(0.0, 1.0)
    angles = torch.acos(svals)
    # ||P_U - P_V||_F^2 = 2 * sum(sin^2(theta_i))
    proj_dist = float((2.0 * (1.0 - svals.square()).clamp_min(0.0).sum()).sqrt().item())
    return angles, proj_dist


def _wrap_states(states) -> tuple[Any, int]:
    """Accept a multi-state container or a sequence of single-state nn.Modules without importing models."""
    if hasattr(states, "n_states") and callable(states):
        return states, int(states.n_states)
    if isinstance(states, Sequence) and not isinstance(states, (str, bytes)):
        if not states:
            raise ValueError("states sequence must be nonempty")

        class _SeqFamily(torch.nn.Module):
            def __init__(self, items):
                super().__init__()
                self.states = torch.nn.ModuleList(items)

            @property
            def n_states(self):
                return len(self.states)

            def forward(self, x):
                cols = [s(x) for s in self.states]
                dt = cols[0].dtype
                for c in cols[1:]:
                    dt = torch.promote_types(dt, c.dtype)
                return torch.stack([c.to(dt) for c in cols], dim=1)

            def amplitude(self, x, *, log_scale=0.0):
                cols = []
                for idx, s in enumerate(self.states):
                    if isinstance(log_scale, torch.Tensor):
                        if log_scale.ndim == 0:
                            sc = log_scale
                        elif log_scale.ndim == 1 and len(log_scale) == len(self.states):
                            sc = log_scale[idx]
                        elif log_scale.ndim == 1 and len(log_scale) == len(x):
                            sc = log_scale
                        else:
                            sc = log_scale[:, idx]
                    else:
                        sc = log_scale
                    amp_fn = getattr(s, "amplitude", None)
                    if amp_fn is not None:
                        from nqs_torch._wavefunction import scale_amplitude

                        sc_t = (
                            sc.to(device=x.device, dtype=torch.float64)
                            if isinstance(sc, torch.Tensor)
                            else torch.as_tensor(sc, dtype=torch.float64, device=x.device)
                        )
                        if sc_t.ndim > 0 and len(x) > 0:
                            fin = torch.isfinite(sc_t)
                            base = sc_t[fin].amax() if bool(fin.any()) else sc_t.new_zeros(())
                            cols.append(scale_amplitude(amp_fn(x, log_scale=base), base - sc_t))
                        else:
                            cols.append(amp_fn(x, log_scale=0.0 if sc_t.ndim > 0 else sc_t))
                    else:
                        logs = s(x)
                        lr = logs.real
                        is_n = lr.isneginf()
                        sr = torch.where(is_n, torch.zeros_like(lr), lr)
                        sh = sr.detach()
                        if logs.is_complex():
                            si = torch.where(is_n, torch.zeros_like(logs.imag), logs.imag)
                            u = torch.complex(sr - sh, si).exp()
                        else:
                            u = (sr - sh).exp()
                        u = torch.where(is_n, torch.zeros_like(u), u)
                        from nqs_torch._wavefunction import scale_amplitude

                        cols.append(scale_amplitude(u, sh - sc))
                dt = cols[0].dtype
                for c in cols[1:]:
                    dt = torch.promote_types(dt, c.dtype)
                return torch.stack([c.to(dt) for c in cols], dim=1)

        fam = _SeqFamily(states)
        return fam, len(states)
    if isinstance(states, torch.nn.Module):
        return _wrap_states([states])
    raise TypeError("states must be a multi-state container or sequence of nn.Module states")


def _eval_family_amplitudes_frozen(
    family, x: torch.Tensor, log_scale: torch.Tensor, chunk_size: int
) -> torch.Tensor:
    """Evaluate exp(-log_scale) * psi_a(x) [B, K] in FP64/complex128 with no_grad."""
    n = len(x)
    k = int(getattr(family, "n_states", 1))
    if n == 0:
        return torch.empty((0, k), dtype=torch.complex128, device=x.device)
    parts: list[torch.Tensor] = []
    amp_fn = getattr(family, "amplitude", None)
    for start in range(0, n, chunk_size):
        batch = x[start : start + chunk_size]
        if log_scale.ndim == 0:
            sc = log_scale
        elif log_scale.ndim == 1 and len(log_scale) == n:
            sc = log_scale[start : start + len(batch)]
        elif log_scale.ndim == 2 and len(log_scale) == n:
            sc = log_scale[start : start + len(batch)]
        else:
            sc = log_scale
        if amp_fn is not None:
            val = amp_fn(batch, log_scale=sc)
        else:
            logs = family(batch)
            lr = logs.real.to(torch.float64)
            is_n = lr.isneginf()
            sr = torch.where(is_n, torch.zeros_like(lr), lr)
            if logs.is_complex():
                si = torch.where(is_n, torch.zeros_like(logs.imag), logs.imag).to(torch.float64)
                u = torch.polar(torch.where(is_n, torch.zeros_like(sr), torch.ones_like(sr)), si)
            else:
                u = torch.where(is_n, torch.zeros_like(sr), torch.ones_like(sr))
            if sc.ndim == 1 and len(sc) == len(batch):
                sb = sc[:, None]
            elif sc.ndim == 1 and len(sc) == k:
                sb = sc[None, :]
            else:
                sb = sc
            from nqs_torch._wavefunction import scale_amplitude

            val = scale_amplitude(u, sr - sb)
        parts.append(val.to(torch.complex128 if val.is_complex() else torch.float64))
    dt = parts[0].dtype
    for p in parts[1:]:
        dt = torch.promote_types(dt, p.dtype)
    return torch.cat([p.to(dt) for p in parts], dim=0)


def _column_log_scales(
    family, x: torch.Tensor, chunk_size: int, parallel: SampleParallel
) -> torch.Tensor:
    """Compute a global detached per-column peak log scale [K] for numerical balancing."""
    k = int(getattr(family, "n_states", 1))
    device = x.device
    if len(x) == 0:
        local_peak = torch.full((k,), -torch.inf, dtype=torch.float64, device=device)
    else:
        peaks = []
        for batch in x.split(chunk_size):
            logs = family(batch).real.to(torch.float64)
            peaks.append(logs.amax(dim=0))
        local_peak = torch.stack(peaks, dim=0).amax(dim=0)
    global_peak = parallel.max_(local_peak.clone())
    return torch.where(global_peak.isfinite(), global_peak, torch.zeros_like(global_peak))


def _jackknife_ritz(
    weights: torch.Tensor,
    f: torch.Tensor,
    h: torch.Tensor,
    chain_ids: torch.Tensor | None,
    rank_tol: float,
    n_blocks: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Chain-grouped block jackknife over Ritz eigenvalues and excitation gaps."""
    b = len(weights)
    if b < 4 or n_blocks < 2:
        return None, None
    if chain_ids is not None:
        uniq_chains = torch.unique(chain_ids)
        if len(uniq_chains) >= 2:
            groups = [chain_ids == cid for cid in uniq_chains]
        else:
            edges = torch.linspace(0, b, steps=min(n_blocks, b) + 1, dtype=torch.int64)
            groups = [
                (torch.arange(b, device=weights.device) >= edges[i])
                & (torch.arange(b, device=weights.device) < edges[i + 1])
                for i in range(len(edges) - 1)
            ]
    else:
        edges = torch.linspace(0, b, steps=min(n_blocks, b) + 1, dtype=torch.int64)
        groups = [
            (torch.arange(b, device=weights.device) >= edges[i])
            & (torch.arange(b, device=weights.device) < edges[i + 1])
            for i in range(len(edges) - 1)
        ]

    S_tot = (weights[:, None] * f).mH @ f
    H_tot = (weights[:, None] * f).mH @ h
    eigs_list = []
    gaps_list = []
    skipped_blocks = 0
    for mask in groups:
        if not bool(mask.any()):
            continue
        w_b = weights[mask]
        f_b = f[mask]
        h_b = h[mask]
        S_loo = S_tot - (w_b[:, None] * f_b).mH @ f_b
        H_loo = H_tot - (w_b[:, None] * f_b).mH @ h_b
        try:
            res = solve_generalized_ritz(
                S_loo, H_loo, rank_tol=rank_tol, require_full_rank=False, compute_nes_direct=False
            )
        except ValueError:
            skipped_blocks += 1
            continue
        eigs_list.append(res.energies)
        if len(res.energies) >= 2:
            gaps_list.append(res.energies[1:] - res.energies[0])
    if len(eigs_list) < 2:
        return None, None, skipped_blocks
    min_len = min(len(e) for e in eigs_list)
    stacked = torch.stack([e[:min_len] for e in eigs_list], dim=0)
    m = len(stacked)
    mean = stacked.mean(dim=0)
    se = ((m - 1) / m * (stacked - mean).square().sum(dim=0)).sqrt()
    gap_se = None
    if len(gaps_list) == m and min_len >= 2:
        g_stack = torch.stack([g[: min_len - 1] for g in gaps_list], dim=0)
        g_mean = g_stack.mean(dim=0)
        gap_se = ((m - 1) / m * (g_stack - g_mean).square().sum(dim=0)).sqrt()
    return se, gap_se, skipped_blocks


def _estimate_mcmc_tau_int(
    series: torch.Tensor,
    chain_ids: torch.Tensor | None,
    time_ids: torch.Tensor | None,
) -> float | None:
    """Estimate integrated autocorrelation time tau_int from per-chain time series."""
    if chain_ids is None or time_ids is None or len(series) < 8:
        return None
    chains = torch.unique(chain_ids)
    if len(chains) == 0:
        return None
    vals_per_chain = []
    for cid in chains:
        mask = chain_ids == cid
        if int(mask.sum().item()) < 4:
            continue
        order = torch.argsort(time_ids[mask])
        vals_per_chain.append(series[mask][order].to(torch.float64))
    if not vals_per_chain:
        return None
    t_len = min(len(v) for v in vals_per_chain)
    if t_len < 4:
        return None
    mat = torch.stack([v[:t_len] for v in vals_per_chain], dim=0)  # [C, T]
    centered = mat - mat.mean()
    var = float(centered.square().mean().item())
    if var <= 1e-30:
        return 1.0
    max_lag = min(t_len // 2, 64)
    tau = 1.0
    for lag in range(1, max_lag + 1):
        cov = float((centered[:, :-lag] * centered[:, lag:]).mean().item())
        rho = cov / var
        if rho <= 0.0:
            break
        tau += 2.0 * rho
    return float(max(1.0, tau))


@torch.no_grad()
def estimate_subspace(
    H,
    *,
    states,
    sampling,
    observables: Mapping[str, Any] | None = None,
    spin_operator: Any | None = None,
    measure_spin: bool = False,
    n_samples: int | None = None,
    seed: int = 0,
    parallel: SampleParallel = SampleParallel(),
    chunk_size: int = 4096,
    action_method: str = "exact",
    action_threshold: float = 0.0,
    action_draws: int = 100,
    rank_tol: float = 1e-10,
    require_full_rank: bool = False,
    n_jackknife_blocks: int = 16,
    execution: str = "auto",
) -> SubspaceEstimate:
    """Independently estimate physical S/H/O matrices and Ritz eigenstates on frozen states.

    Works identically for ``ExactSum`` (physical D x K enumeration, never D^K) and
    common-measure Monte Carlo samplers (``GuidedMixture`` or pre-drawn ``MeasureBatch``).
    All matrices S, H, O share the exact same frozen column scales and measure ``u(x)``,
    so the unknown normalizing factor ``Z_u`` cancels identically in Ritz roots and
    transformed transition matrix elements ``C^H O C``.
    """
    family, k = _wrap_states(states)
    device = model_device(family)
    space = getattr(H, "space", getattr(family, "space", None))
    if space is None:
        raise ValueError("Hamiltonian or states must expose a Hilbert Space")

    sampling_diag: dict[str, Any] = {}
    est_gen = torch.Generator(device=device).manual_seed(
        (seed + 1000003 + 2 * parallel.rank) % (1 << 64)
    )
    smp_gen = torch.Generator(device=device).manual_seed((seed + 2 * parallel.rank) % (1 << 64))

    # Determine sampling mode by duck-typing (never importing objective or concrete models)
    if hasattr(sampling, "configurations") and hasattr(sampling, "log_measure"):
        # Pre-drawn MeasureBatch
        batch = sampling
        x = batch.configurations.to(device)
        weights = batch.normalized_weights(parallel)
        log_u = batch.log_measure.to(device=device, dtype=torch.float64)
        chain_ids = batch.chain_ids
        time_ids = getattr(batch, "time_ids", None)
        is_exact = False
        sampling_diag = {"mode": "measure_batch", "n_rows_local": len(x)}
    elif getattr(sampling, "is_exact_sum", False):
        x = sampling.configurations(space, device=device, parallel=parallel)
        weights = torch.ones(len(x), dtype=torch.float64, device=device)
        log_u = torch.zeros(len(x), dtype=torch.float64, device=device)
        chain_ids = None
        time_ids = None
        is_exact = True
        sampling_diag = {
            "mode": "exact_sum",
            "n_states_local": len(x),
            "dimension": space.index.dimension,
        }
    elif hasattr(sampling, "sample_measure"):
        total_samples = 2048 if n_samples is None else int(n_samples)
        _, local_samples = parallel.partition(total_samples)
        batch, _ = sampling.sample_measure(
            space,
            family,
            n_samples=local_samples,
            generator=smp_gen,
            state=None,
            parallel=parallel,
            chunk_size=chunk_size,
        )
        x = batch.configurations.to(device)
        weights = batch.normalized_weights(parallel)
        log_u = batch.log_measure.to(device=device, dtype=torch.float64)
        chain_ids = batch.chain_ids
        time_ids = getattr(batch, "time_ids", None)
        is_exact = False
        sampling_diag = dict(getattr(sampling, "diagnostics", {}))
        sampling_diag.setdefault("mode", "guided_mixture")
        sampling_diag["n_rows_local"] = len(x)
    else:
        raise TypeError(
            "sampling must be ExactSum, GuidedMixture, or a MeasureBatch for estimate_subspace"
        )

    # Global per-column balance scale s_a (identical for f, h, and every observable o)
    col_scales = _column_log_scales(family, x, chunk_size, parallel)
    # Total log_scale_{ia} = 0.5 * log_u[i] + col_scales[a]
    # Then f_{ia} = exp(-col_scales[a]) psi_a(x_i) / sqrt(u(x_i))
    #      h_{ia} = exp(-col_scales[a]) (H psi_a)(x_i) / sqrt(u(x_i))
    total_scale = 0.5 * log_u[:, None] + col_scales[None, :]

    f = _eval_family_amplitudes_frozen(family, x, total_scale, chunk_size)
    use_semi = action_method == "semistochastic" and action_threshold > 0.0
    if use_semi:
        h, h_pair = apply_operator_pair(
            H,
            family,
            x,
            log_scale=total_scale,
            chunk_size=chunk_size,
            execution=execution,
            threshold=action_threshold,
            n_draws=action_draws,
            generator=est_gen,
        )
    else:
        h = apply_operator(
            H,
            family,
            x,
            log_scale=total_scale,
            chunk_size=chunk_size,
            execution=execution,
            method="exact",
        )
        h_pair = h

    mat_dtype = torch.complex128 if (f.is_complex() or h.is_complex()) else torch.float64
    if parallel.group is not None:
        is_c = bool(
            parallel.max_(
                torch.tensor(
                    int(len(x) > 0 and mat_dtype.is_complex), device=device, dtype=torch.int64
                )
            ).item()
        )
        mat_dtype = torch.complex128 if is_c else torch.float64
    f_c = f.to(mat_dtype)
    h_c = h.to(mat_dtype)
    h2_c = h_pair.to(mat_dtype)
    wf = weights[:, None] * f_c

    S = parallel.sum_(wf.mH @ f_c)
    H_sub = parallel.sum_(wf.mH @ h_c)
    # Cross-estimated <H psi_a | H psi_b> (exact when action is exact; avoids action variance bias in semi!)
    H2_sub = parallel.sum_((weights[:, None] * h_c).mH @ h2_c)

    diag_s = S.diagonal().real.clamp_min(1e-300)
    inv_sqrt_d = diag_s.rsqrt()
    norm_S = S * (inv_sqrt_d[:, None] * inv_sqrt_d[None, :])

    ritz = solve_generalized_ritz(
        S,
        H_sub,
        rank_tol=rank_tol,
        require_full_rank=require_full_rank,
        compute_nes_direct=True,
    )

    C = ritz.eigenvectors.to(mat_dtype)
    # Residual norm squared for each Ritz state chi_r = sum_a C_{ar} psi_a:
    # ||(H - E_r) chi_r||^2 / ||chi_r||^2 = (C^H H2_sub C)_{rr} - E_r^2  (since C^H S C = I, C^H H C = E)
    h2_ritz = (C.mH @ H2_sub @ C).diagonal().real
    # Also direct exact residual in FullSum to avoid catastrophic cancellation near machine precision:
    if is_exact:
        h_ritz_vec = h_c @ C  # [D_local, K_eff]
        f_ritz_vec = f_c @ C  # [D_local, K_eff]
        res_vec = h_ritz_vec - f_ritz_vec * ritz.energies[None, :]
        res_sq = parallel.sum_((weights[:, None] * res_vec.abs().square()).sum(dim=0)).real
        phys_res_norms = res_sq.clamp_min(0.0).sqrt()
        variances = res_sq
    else:
        variances = h2_ritz - ritz.energies.square()
        phys_res_norms = variances.clamp_min(0.0).sqrt()

    # Optional S^2 spin measurement
    spin_sq = None
    spin_var = None
    if measure_spin or spin_operator is not None:
        s2_op = spin_operator if spin_operator is not None else SpinSquaredOperator(space)
        s2_act = apply_operator(
            s2_op,
            family,
            x,
            log_scale=total_scale,
            chunk_size=chunk_size,
            execution=execution,
            method="exact",
        ).to(mat_dtype)
        S2_sub = parallel.sum_(wf.mH @ s2_act)
        S2_ritz = (C.mH @ S2_sub @ C).diagonal().real
        spin_sq = S2_ritz
        if is_exact:
            s2_vec = s2_act @ C - (f_c @ C) * S2_ritz[None, :]
            spin_var = parallel.sum_((weights[:, None] * s2_vec.abs().square()).sum(dim=0)).real
        else:
            S4_sub = parallel.sum_((weights[:, None] * s2_act).mH @ s2_act)
            s4_ritz = (C.mH @ S4_sub @ C).diagonal().real
            spin_var = s4_ritz - S2_ritz.square()

    # Arbitrary transition observables O^{Ritz} = C^H O_sub C
    ritz_obs: dict[str, torch.Tensor] = {}
    raw_obs: dict[str, torch.Tensor] = {}
    if observables:
        for name, op in observables.items():
            o_act = apply_operator(
                op,
                family,
                x,
                log_scale=total_scale,
                chunk_size=chunk_size,
                execution=execution,
                method="exact",
            )
            o_dtype = torch.promote_types(mat_dtype, o_act.dtype) if len(x) > 0 else mat_dtype
            if parallel.group is not None:
                o_is_c = bool(
                    parallel.max_(
                        torch.tensor(
                            int(len(x) > 0 and o_dtype.is_complex),
                            device=device,
                            dtype=torch.int64,
                        )
                    ).item()
                )
                o_dtype = torch.complex128 if o_is_c else torch.float64
            O_sub = parallel.sum_(wf.to(o_dtype).mH @ o_act.to(o_dtype))
            raw_obs[name] = O_sub
            ritz_obs[name] = C.to(o_dtype).mH @ O_sub @ C.to(o_dtype)

    energy_se = None
    gap_se = None
    skipped_jk = 0
    if not is_exact and parallel.size == 1 and n_jackknife_blocks >= 2:
        energy_se, gap_se, skipped_jk = _jackknife_ritz(
            weights, f_c, h_c, chain_ids, rank_tol, n_jackknife_blocks
        )

    # Separate quadrature-weight ESS from physical per-state importance-weight ESS (w_i |f_a(x_i)|^2)
    # and chain-based MCMC autocorrelation time tau_int so correlated sample count is never conflated with ESS.
    w_sq_sum = float(parallel.sum_(weights.square().sum()).item())
    quad_ess = 1.0 / w_sq_sum if w_sq_sum > 0 else 0.0
    max_w = float(parallel.max_(weights.max() if len(weights) else weights.new_zeros(())).item())
    state_imp_weights = weights[:, None] * f_c.abs().square()  # [B_local, K]
    imp_sum = parallel.sum_(state_imp_weights.sum(dim=0))
    imp_sq_sum = parallel.sum_(state_imp_weights.square().sum(dim=0))
    imp_max_local = (
        state_imp_weights.amax(dim=0)
        if len(weights)
        else torch.zeros(k, dtype=torch.float64, device=device)
    )
    imp_max = parallel.max_(imp_max_local)
    state_imp_ess = [
        float((imp_sum[a].square() / imp_sq_sum[a]).item())
        if float(imp_sq_sum[a].item()) > 0
        else 0.0
        for a in range(k)
    ]
    state_max_imp_w = [
        float((imp_max[a] / imp_sum[a]).item()) if float(imp_sum[a].item()) > 0 else 0.0
        for a in range(k)
    ]
    tau_int = None
    if not is_exact and len(x) > 0:
        # Use local trace observable Re(sum_a conj(f_a) h_a) as scalar autocorrelation proxy
        local_trace = (f_c.conj() * h_c).sum(dim=1).real
        tau_int = _estimate_mcmc_tau_int(local_trace, chain_ids, time_ids)
    sampling_diag.update(
        quadrature_weight_ess=quad_ess,
        max_quadrature_weight=max_w,
        state_importance_ess=state_imp_ess,
        state_max_importance_weight=state_max_imp_w,
        mcmc_tau_int=tau_int,
        skipped_jackknife_blocks=skipped_jk,
    )

    return SubspaceEstimate(
        energies=ritz.energies,
        eigenvectors=C,
        overlap=S,
        normalized_overlap=norm_S,
        hamiltonian=H_sub,
        gram_eigenvalues=ritz.gram_eigenvalues,
        effective_rank=ritz.effective_rank,
        rank_deficient=ritz.rank_deficient,
        orthonormality_error=ritz.orthonormality_error,
        anti_hermitian_S_norm=ritz.anti_hermitian_S_norm,
        anti_hermitian_H_norm=ritz.anti_hermitian_H_norm,
        physical_residual_norms=phys_res_norms,
        variances=variances,
        spin_squared=spin_sq,
        spin_variances=spin_var,
        observables=ritz_obs,
        raw_observables=raw_obs,
        nes_direct_eigenvalues=ritz.nes_direct_eigenvalues,
        energy_errors=energy_se,
        gap_errors=gap_se,
        log_scales=col_scales,
        sampling_diagnostics=sampling_diag,
    )
