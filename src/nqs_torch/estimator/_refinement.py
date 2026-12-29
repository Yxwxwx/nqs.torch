"""Unified post-processing Model-Space Refinement (MSR) for single- and multi-state NQS.

Supports:
  - Single-state ground-state refinement ``[T, f]`` (MCState, FullSumState, or nn.Module)
  - Multi-state refinement ``[T, F]`` and optional explicit-anchor ``[T, Z0, F]``
    (MultiState, StateCollection, SharedBackboneStates, or multi-column nn.Module)
  - Strict A (fit) / V (paired selection) / B (independent report) isolation with
    automatic fallback to the frozen bare-head baseline when no statistically resolvable
    improvement is demonstrated.
  - Zero side-effects on caller training state, parameters, optimizer, chains, or RNG.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn

from nqs_torch.hilbert import Space
from nqs_torch.local_energy._action import ActionMethod
from nqs_torch.models._deployment import _module_digest
from nqs_torch.models._refinement import RefinedWavefunction, evaluate_raw_columns
from nqs_torch.models.multistate import _same_space, freeze_wavefunction_module

from ._defensive import (
    _DefensiveFermionPrior,
    _derive_seed,
    _refinement_input,
    _RefinementInput,
    _RefinementOperator,
)
from ._refinement_moments import _assemble_exact_moments, _assemble_mc_moments_a
from ._refinement_panel import _evaluate_candidates_on_panel
from ._refinement_ritz import fit_subspaces
from ._refinement_selection import RefinementStatus, select_exact, select_paired
from ._sparse_basis import SparseBasis, _reference_block


@dataclass
class ModelSpaceRefinementResult:
    """Complete result of one :class:`ModelSpaceRefinement.solve` invocation."""

    state: RefinedWavefunction
    original_state: RefinedWavefunction
    candidate_states: dict[str, RefinedWavefunction]
    selected: str
    status: RefinementStatus
    reason: str
    a_fits: dict[str, dict[str, Any]]
    v_selection: dict[str, Any]
    b_audit: dict[str, Any]
    costs: dict[str, float]
    metadata: dict[str, Any] = field(default_factory=dict)

    def save(self, path: str | Path) -> Path:
        return self.state.save(path)


@dataclass(frozen=True)
class _FrozenBasis:
    sparse: SparseBasis | None = None
    modules: tuple[nn.Module, ...] = ()
    scales: torch.Tensor | None = None


def _freeze_basis(
    source: SparseBasis | nn.Module | Sequence[nn.Module] | None,
    name: str,
    space,
    device: torch.device,
) -> _FrozenBasis:
    if isinstance(source, SparseBasis):
        if not _same_space(space, source.space):
            raise ValueError(f"{name} SparseBasis Space does not match Hamiltonian Space")
        sparse = source.to(device) if source.n_rows and source.n_cols else None
        return _FrozenBasis(sparse=sparse)

    if source is None:
        return _FrozenBasis()
    modules = []
    for item in (source,) if isinstance(source, nn.Module) else source:
        if not isinstance(item, nn.Module):
            raise TypeError(f"{name} sequence must contain nn.Module instances")
        _refinement_input(item, space)
        modules.append(freeze_wavefunction_module(item))
    count = sum(int(getattr(m, "n_states", 1)) for m in modules)
    scales = torch.zeros(count, dtype=torch.float64, device=device) if count else None
    return _FrozenBasis(modules=tuple(modules), scales=scales)


class ModelSpaceRefinement:
    """Unified optional post-processing model-space refinement for single- and multi-state NQS."""

    def __init__(
        self,
        H: _RefinementOperator,
        *,
        reference: SparseBasis | nn.Module | Sequence[nn.Module] | None = None,
        method: ActionMethod = "semistochastic",
        threshold: float = 1e-3,
        n_draws: int = 1000,
        chunk_size: int = 1024,
        n_centers_a: int = 1024,
        n_centers_v: int = 1024,
        n_centers_b: int = 2048,
        v_groups: int = 16,
        b_groups: int = 16,
        n_chains: int = 64,
        n_discard: int = 128,
        thin: int = 2,
        alpha: float = 0.80,
        rank_tol: float = 1e-10,
        gs_drift_tol_mEh: float = 0.0,
        family_alpha: float = 0.05,
        exact_tol_Eh: float = 1e-12,
        compute_residual: bool = False,
        compute_spin: bool = False,
        max_group_mass: float = 0.50,
        max_rhat: float = 1.25,
        min_ess: float = 16.0,
    ) -> None:
        self.H = H
        self.space: Space = H.space
        self.reference = reference
        self.method: ActionMethod = method
        self.threshold: float = float(threshold)
        self.n_draws: int = int(n_draws)
        self.chunk_size: int = int(chunk_size)
        self.n_centers_a: int = int(n_centers_a)
        self.n_centers_v: int = int(n_centers_v)
        self.n_centers_b: int = int(n_centers_b)
        self.v_groups: int = int(v_groups)
        self.b_groups: int = int(b_groups)
        self.n_chains: int = int(n_chains)
        self.n_discard: int = int(n_discard)
        self.thin: int = int(thin)
        self.alpha: float = float(alpha)
        self.rank_tol: float = float(rank_tol)
        self.gs_drift_tol_mEh: float = float(gs_drift_tol_mEh)
        self.family_alpha: float = float(family_alpha)
        self.exact_tol_Eh: float = float(exact_tol_Eh)
        self.compute_residual: bool = bool(compute_residual)
        self.compute_spin: bool = bool(compute_spin)
        self.max_group_mass: float = float(max_group_mass)
        self.max_rhat: float = float(max_rhat)
        self.min_ess: float = float(min_ess)

    def _candidate(
        self,
        name: str,
        coefficients: np.ndarray,
        slices: dict[str, slice],
        reference: _FrozenBasis,
        anchor: _FrozenBasis,
        network: nn.Module,
        scales: torch.Tensor,
        metadata: dict[str, Any],
    ) -> RefinedWavefunction:
        coeff = torch.as_tensor(coefficients, device=scales.device)
        ref, anc = reference.sparse, anchor.sparse
        modules, blocks, log_scales = [], [], []
        for key, basis in (("extra", reference), ("extra_anchor", anchor)):
            if basis.scales is not None:
                modules.extend(basis.modules)
                blocks.append(coeff[slices[key]])
                log_scales.append(basis.scales)
        return RefinedWavefunction(
            self.space,
            n_roots=coeff.shape[1],
            ref_rows=ref.rows if ref is not None else None,
            ref_keys=ref.keys if ref is not None else None,
            ref_values=ref.values if ref is not None else None,
            coef_ref=coeff[slices["ref"]] if ref is not None else None,
            anchor_rows=anc.rows if anc is not None else None,
            anchor_keys=anc.keys if anc is not None else None,
            anchor_values=anc.values if anc is not None else None,
            coef_anchor=coeff[slices["anchor"]] if anc is not None else None,
            network=network,
            coef_network=coeff[slices["net"]],
            network_log_scales=scales,
            extra_modules=modules,
            coef_extra=torch.cat(blocks) if blocks else None,
            extra_log_scales=torch.cat(log_scales) if log_scales else None,
            chunk_size=self.chunk_size,
            label=name,
            metadata=metadata,
            already_frozen=True,
        )

    @torch.no_grad()
    def solve(
        self,
        state: _RefinementInput,
        *,
        anchors: SparseBasis | nn.Module | Sequence[nn.Module] | None = None,
        n_roots: int | None = None,
        seed: int = 0,
        exact: bool | None = None,
    ) -> ModelSpaceRefinementResult:
        """Refine a frozen variational state using the configured model space and optional anchors."""
        t_total0 = perf_counter()
        raw_mod, device, is_fullsum = _refinement_input(state, self.space)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        n_net_cols = int(getattr(raw_mod, "n_states", 1))
        m = n_net_cols if n_roots is None else int(n_roots)
        if m < 1 or m > n_net_cols:
            raise ValueError(f"n_roots={m} must be in [1, {n_net_cols}] for supplied state")

        frozen_net = freeze_wavefunction_module(raw_mod)
        net_log_scales = torch.zeros(n_net_cols, dtype=torch.float64, device=device)

        use_exact = is_fullsum if exact is None else bool(exact)
        if use_exact and int(self.space.index.dimension) > 100000:
            raise RuntimeError(
                f"exact mode forbidden on large Hilbert space dim={int(self.space.index.dimension)}"
            )

        if not use_exact:
            if not 0 <= self.alpha < 1:
                raise ValueError("alpha must be in [0, 1) for a full-support proposal")
            if not 0 < self.family_alpha < 1:
                raise ValueError("family_alpha must be in (0, 1)")
            if min(self.v_groups, self.b_groups) < 2:
                raise ValueError("validation and audit require at least two jackknife groups")
            if (
                min(self.n_centers_a, self.n_centers_v, self.n_centers_b, self.n_chains, self.thin)
                < 1
                or self.n_discard < 0
            ):
                raise ValueError(
                    "positive center counts, chains and thinning, and nonnegative discard are required"
                )

        reference = _freeze_basis(self.reference, "reference", self.space, device)
        anchor = _freeze_basis(anchors, "anchors", self.space, device)
        ref_sparse = reference.sparse
        t_build0 = perf_counter()
        h_dd, c_shift = (
            _reference_block(self.H, ref_sparse) if ref_sparse is not None else (None, 0.0)
        )
        t_build_s = perf_counter() - t_build0

        t_a0 = perf_counter()
        prior_ref_row: torch.Tensor | None = None
        if not use_exact and ref_sparse is not None:
            # Center the defensive excitation ladder on the highest-amplitude core determinant
            f_core = evaluate_raw_columns(
                frozen_net, ref_sparse.rows, net_log_scales, chunk_size=self.chunk_size
            )
            core_sq = f_core.abs().square().mean(dim=1)
            prior_ref_row = ref_sparse.rows[torch.argmax(core_sq)]
        prior = (
            None
            if use_exact
            else _DefensiveFermionPrior(
                self.space,
                core_rows=ref_sparse.rows if ref_sparse is not None else None,
                core_keys=ref_sparse.keys if ref_sparse is not None else None,
                ref_row=prior_ref_row,
                device=device,
            )
        )
        if use_exact:
            S_all, K_all, slices = _assemble_exact_moments(
                self,
                ref_sparse=ref_sparse,
                anc_sparse=anchor.sparse,
                frozen_net=frozen_net,
                net_log_scales=net_log_scales,
                extra_mods=reference.modules,
                extra_log_scales=reference.scales,
                extra_anc_mods=anchor.modules,
                extra_anc_log_scales=anchor.scales,
                c_shift=c_shift,
                device=device,
            )
            a_diag: dict[str, Any] = {"mode": "exact", "dim": int(self.space.index.dimension)}
        else:
            assert prior is not None
            S_all, K_all, slices, a_diag = _assemble_mc_moments_a(
                self,
                ref_sparse=ref_sparse,
                anc_sparse=anchor.sparse,
                frozen_net=frozen_net,
                net_log_scales=net_log_scales,
                extra_mods=reference.modules,
                extra_log_scales=reference.scales,
                extra_anc_mods=anchor.modules,
                extra_anc_log_scales=anchor.scales,
                prior=prior,
                h_dd=h_dd,
                c_shift=c_shift,
                seed=seed,
                device=device,
            )
        del h_dd
        a_fits, coefficients = fit_subspaces(
            S_all,
            K_all,
            slices,
            c_shift=c_shift,
            n_roots=m,
            rank_tol=self.rank_tol,
            outer_unestimated=bool(a_diag.get("outer_unestimated", False)),
        )
        candidates = {}
        for name, fit in a_fits.items():
            label = name
            metadata: dict[str, Any] = {"seed": seed}
            if name in coefficients:
                roots = coefficients[name]
                metadata.update(c_shift=c_shift, a_energies_Eh=fit["energies_Eh"])
            elif name == "bare":
                # A failed bare Ritz fit still needs a deployable copy of the original heads.
                label = "bare_identity"
                roots = np.zeros((len(S_all), m))
                roots[slices["net"]] = np.eye(n_net_cols, m)
            else:
                continue
            candidates[name] = self._candidate(
                label,
                roots,
                slices,
                reference if name != "bare" else _FrozenBasis(),
                anchor if name == "reference_anchor" else _FrozenBasis(),
                frozen_net,
                net_log_scales,
                metadata,
            )
        orig_wf = candidates["bare"]
        t_a_s = perf_counter() - t_a0

        if use_exact:
            v_sel = {"mode": "exact", "candidates": a_fits.copy()}
            b_aud = {"mode": "exact", "candidates": a_fits.copy()}
            selected, status, reason = select_exact(
                a_fits, energy_tol=self.exact_tol_Eh, drift_tol=self.gs_drift_tol_mEh
            )
        else:
            assert prior is not None
            if len(candidates) == 1:
                v_sel = {}
                selected = "bare"
                status = "unresolved" if len(a_fits) > 1 else "no_gain"
                reason = (
                    "all_refinement_candidates_unresolved_on_A" if len(a_fits) > 1 else "bare_only"
                )
            else:
                v_sel = _evaluate_candidates_on_panel(
                    self,
                    candidates,
                    prior,
                    c_shift=c_shift,
                    n_centers=self.n_centers_v,
                    n_groups=self.v_groups,
                    seed=_derive_seed(seed, "V_panel"),
                    panel_role="V",
                    device=device,
                    compute_residual=False,
                    compute_spin=self.compute_spin,
                )
                selected, status, reason = select_paired(
                    a_fits,
                    v_sel,
                    n_roots=m,
                    groups=self.v_groups,
                    family_alpha=self.family_alpha,
                    drift_tol=self.gs_drift_tol_mEh,
                )

            # Panel B is independent of both the fit and selection.
            b_aud = _evaluate_candidates_on_panel(
                self,
                candidates,
                prior,
                c_shift=c_shift,
                n_centers=self.n_centers_b,
                n_groups=self.b_groups,
                seed=_derive_seed(seed, "B_panel"),
                panel_role="B",
                device=device,
                compute_residual=self.compute_residual,
                compute_spin=self.compute_spin,
            )
            if b_aud["candidates"].get(selected, {}).get("status") != "ok":
                selected = "bare"
                status = "unresolved"
                reason = "b_audit_failed_fallback_to_bare"

        peak_alloc = (
            int(torch.cuda.max_memory_allocated(device)) / (1024.0**2)
            if device.type == "cuda"
            else 0.0
        )
        peak_resv = (
            int(torch.cuda.max_memory_reserved(device)) / (1024.0**2)
            if device.type == "cuda"
            else 0.0
        )

        return ModelSpaceRefinementResult(
            state=candidates[selected],
            original_state=orig_wf,
            candidate_states=candidates,
            selected=selected,
            status=status,
            reason=reason,
            a_fits={"diagnostics": a_diag, "subspaces": a_fits},
            v_selection=v_sel,
            b_audit=b_aud,
            costs={
                "t_build_s": t_build_s,
                "a_fit_s": t_a_s,
                "v_select_s": float(v_sel.get("seconds", 0.0)),
                "b_audit_s": float(b_aud.get("seconds", 0.0)),
                "total_s": perf_counter() - t_total0,
                "peak_gpu_alloc_MiB": peak_alloc,
                "peak_gpu_reserved_MiB": peak_resv,
            },
            metadata={
                "seed": int(seed),
                "n_roots": m,
                "n_network_heads": n_net_cols,
                "exact": use_exact,
                "c_shift_Eh": c_shift,
                "input_model_digest": _module_digest(frozen_net),
                "selected_deploy_digest": candidates[selected].deploy_digest(),
                "original_deploy_digest": orig_wf.deploy_digest(),
            },
        )
