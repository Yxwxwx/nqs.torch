"""Neural Wave Operator (NWO) sourced variational objective."""

from __future__ import annotations

from operator import index
from typing import Any, Sequence

import torch

from nqs_torch.distributed import SampleParallel
from nqs_torch.estimator._nwo import NWOBlock, NWOReference
from nqs_torch.estimator._nwo_phase1 import NWOAnalyticAnchor, QProjectedFamily
from nqs_torch.gradient._amplitude import RealParameterLayout
from nqs_torch.gradient._nwo import (
    build_nwo_design_matrix,
    build_nwo_tangent_operator,
    eval_scaled_amplitudes,
    nwo_center_force_vjp,
    nwo_design_memory_bytes,
    realify_residual,
)
from nqs_torch.local_energy import anchor_action_on_rows, apply_operator
from nqs_torch.local_energy._one_hop import OneHop
from nqs_torch.sampler import MeasureBatch

from ._protocols import ObjectiveEvaluation

_ALLOWED_GUIDE_IDENTITIES = frozenset(
    ("exact_sum", "stratified", "nwo_fixed_panel", "excitation_rank_hh")
)


class NWO:
    """Sourced Löwdin exterior-response objective for a frozen NWOBlock.

    Minimizes the half-Hylleraas functional
        L_i(z_i) = 0.5 <z_i | (Q H Q - sigma_i I) | z_i> + Re <z_i | r_i>,
    where z_i = a_i Q psi_{theta_i} and r_i = B u_i = Q H T u_i.
    """

    channels_per_state: int = 1
    ipi_method: None = None

    def __init__(
        self,
        block: NWOBlock,
        *,
        log_scales: torch.Tensor | Sequence[float] | float = 0.0,
        columns: Sequence[int] | None = None,
        anchor: NWOAnalyticAnchor | None = None,
        jacobian_chunk_size: int = 64,
        forward_chunk_size: int = 1024,
        allow_fixed_panel: bool = False,
    ) -> None:
        if not isinstance(block, NWOBlock):
            raise TypeError("NWO requires a frozen NWOBlock")
        if not block.reference.mask_exact:
            raise ValueError("NWO requires a spin-complete pattern NWOReference")
        self.block = block
        cols = tuple(range(block.n_roots)) if columns is None else tuple(index(c) for c in columns)
        if not cols or len(set(cols)) != len(cols):
            raise ValueError("columns must be a nonempty sequence of distinct column indices")
        if min(cols) < 0 or max(cols) >= block.n_roots:
            raise ValueError(f"columns {cols} out of range for block n_roots={block.n_roots}")
        self.columns = cols
        scale_t = torch.as_tensor(log_scales, dtype=torch.float64)
        if scale_t.ndim == 0:
            scale_t = scale_t.expand(len(cols)).clone()
        elif scale_t.ndim == 1 and len(scale_t) == len(cols):
            scale_t = scale_t.clone()
        elif scale_t.ndim == 1 and len(scale_t) == block.n_roots:
            scale_t = scale_t[list(cols)].clone()
        else:
            raise ValueError(
                f"log_scales shape {tuple(scale_t.shape)} incompatible with columns {cols}"
            )
        if not bool(torch.isfinite(scale_t).all().item()):
            raise ValueError("log_scales must be finite")
        self.log_scales = scale_t.detach()
        if anchor is not None:
            if not isinstance(anchor, NWOAnalyticAnchor):
                raise TypeError("anchor must be an NWOAnalyticAnchor or None")
            if anchor.reference_digest != block.reference.digest:
                raise ValueError("anchor reference_digest does not match block reference")
            if anchor.n_roots != block.n_roots:
                raise ValueError("anchor n_roots does not match block n_roots")
        self.anchor = anchor
        self.jacobian_chunk_size = max(1, index(jacobian_chunk_size))
        self.forward_chunk_size = max(1, index(forward_chunk_size))
        self.allow_fixed_panel = bool(allow_fixed_panel)

    @property
    def reference(self) -> NWOReference:
        return self.block.reference

    @property
    def n_columns(self) -> int:
        return len(self.columns)

    def checkpoint_metadata(self) -> dict[str, Any]:
        return {
            "objective": "NWO",
            "columns": list(self.columns),
            "log_scales": [float(v) for v in self.log_scales.detach().cpu().tolist()],
            "block": self.block.metadata(),
            "reference": self.block.reference.metadata(),
        }

    def _validate_state_and_batch(self, H, state, batch: MeasureBatch, exact: bool) -> None:
        parallel: SampleParallel = getattr(state, "parallel", SampleParallel())
        if parallel.size != 1:
            raise NotImplementedError(
                "NWO Phase 0 supports single-rank single-device execution only"
            )
        action_method = getattr(state, "action_method", "exact")
        action_threshold = float(getattr(state, "action_threshold", 0.0))
        action_draws = int(getattr(state, "action_draws", 0))
        if action_method == "exact":
            if action_threshold != 0.0:
                raise ValueError("NWO exact action requires action_threshold=0.0")
        elif action_method == "semistochastic":
            if action_threshold <= 0.0 or action_draws <= 0:
                raise ValueError(
                    "NWO semistochastic action requires action_threshold > 0 and action_draws > 0"
                )
        else:
            raise ValueError(f"unsupported NWO action_method={action_method!r}")
        n_states = int(getattr(state.model, "n_states", 1))
        if n_states != self.n_columns:
            raise ValueError(
                f"model has {n_states} states, expected {self.n_columns} for columns={self.columns}"
            )
        self.block.reference.validate_hamiltonian(H)
        if batch.weights is not None or batch.counts is not None:
            raise ValueError(
                "NWO requires an unweighted, un-deduplicated without-replacement batch "
                "(weights=None, counts=None)"
            )
        if not exact:
            guide = getattr(batch, "guide_identity", None)
            if guide not in _ALLOWED_GUIDE_IDENTITIES and not (
                self.allow_fixed_panel and guide == "fixed_panel"
            ):
                raise ValueError(
                    f"unsupported NWO MeasureBatch guide_identity={guide!r}; expected ExactSum, "
                    "StratifiedMeasure, or an explicitly tagged nwo_fixed_panel"
                )
            if not bool(torch.isfinite(batch.log_measure).all().item()):
                raise ValueError("nonfinite log_measure in MeasureBatch")

    def evaluate(
        self,
        H,
        state,
        *,
        need_tangent: bool = False,
        diagnostics: bool = True,
    ) -> ObjectiveEvaluation:
        batch, exact = state.draw_physical_batch(state.model)
        self._validate_state_and_batch(H, state, batch, exact)

        x = batch.configurations
        device = x.device
        block = self.block.to(device)
        ref = block.reference
        ell = self.log_scales.to(device=device, dtype=torch.float64)
        col_idx = torch.tensor(self.columns, dtype=torch.int64, device=device)
        sigma = block.sigma[col_idx]

        if exact:
            w = torch.ones(len(x), dtype=torch.float64, device=device)
        else:
            w = (-batch.log_measure.to(torch.float64)).exp()
            if not bool((torch.isfinite(w) & (w > 0)).all().item()):
                raise ValueError("nonpositive or nonfinite inclusion weights in MeasureBatch")
        sqrt_w = w.sqrt()

        workspace = None
        if getattr(state, "_memory_plan", None) is not None:
            workspace = state._memory_plan.get("workspace_bytes")

        action_method = getattr(state, "action_method", "exact")
        action_threshold = float(getattr(state, "action_threshold", 0.0))
        action_draws = int(getattr(state, "action_draws", 0))
        anchor_dev = None if self.anchor is None else self.anchor.to(device)
        n_unique_kets = 0
        anc_stats: dict[str, int] = {
            "n_centers": len(x),
            "n_candidate_edges": 0,
            "n_anchor_hits": 0,
        }

        with torch.no_grad():
            outside = ~ref.is_core_mask(x)
            if action_method == "exact" and anchor_dev is None:
                op = OneHop.build(
                    H,
                    x,
                    w,
                    execution=getattr(state, "execution", "auto"),
                    workspace=workspace,
                )
                n_unique_kets = int(len(op.states))
                ket_chunks = [
                    eval_scaled_amplitudes(
                        state.model, op.states[s : s + self.forward_chunk_size], ell
                    )
                    for s in range(0, len(op.states), self.forward_chunk_size)
                ]
                raw_ket = torch.cat(ket_chunks, dim=0)
                ket_core = ref.is_core_mask(op.states)
                z_ket = raw_ket.masked_fill(ket_core[:, None], 0.0)
                zw, minus_hzw = op.apply(z_ket, 0.0)  # already multiplied by sqrt(w)
                hzw = -minus_hzw
                is_complex_amp = bool(z_ket.is_complex())
            else:
                q_fam = QProjectedFamily(state.model, ref)
                f_x = torch.cat(
                    [
                        eval_scaled_amplitudes(q_fam, x[s : s + self.forward_chunk_size], ell)
                        for s in range(0, len(x), self.forward_chunk_size)
                    ],
                    dim=0,
                )
                hf = apply_operator(
                    H,
                    q_fam,
                    x,
                    log_scale=ell.reshape(1, -1),
                    chunk_size=self.forward_chunk_size,
                    execution=getattr(state, "execution", "auto"),
                    method=action_method,
                    threshold=action_threshold,
                    n_draws=action_draws,
                    generator=getattr(state, "estimator_rng", None),
                )
                if anchor_dev is not None:
                    z0_full = anchor_dev.lookup(ref.space, x)[:, col_idx]
                    hz0_full, anc_stats = anchor_action_on_rows(
                        H,
                        anchor_dev.keys,
                        anchor_dev.values[:, col_idx],
                        x,
                        chunk_size=min(256, self.forward_chunk_size),
                        execution=getattr(state, "execution", "auto"),
                    )
                    z_x = z0_full.to(f_x.dtype) + f_x
                    hz_x = hz0_full.to(hf.dtype) + hf
                else:
                    z_x = f_x
                    hz_x = hf
                zw = z_x * sqrt_w.to(z_x.dtype)[:, None]
                hzw = hz_x * sqrt_w.to(hz_x.dtype)[:, None]
                is_complex_amp = bool(z_x.is_complex() or hz_x.is_complex())

            rw = block.source(x, self.columns).to(zw.dtype) * sqrt_w.to(zw.dtype)[:, None]
            kw = hzw - zw * sigma.to(zw.dtype)[None, :]
            y_raw = kw + rw
            y_masked = y_raw.masked_fill(~outside[:, None], 0.0)

            # Half-Hylleraas functional L = sum_i 0.5 <z_i, (H - sigma_i) z_i> + Re <z_i, r_i>.
            loss = (zw.conj() * (0.5 * kw + rw)).real.sum().to(torch.float64)

            # Monitoring quantity: sum of single-column graph-state Rayleigh quotients E_graph,i.
            u_cols = block.U[:, col_idx]
            u_norm2 = (u_cols.conj() * u_cols).real.sum(dim=0).to(torch.float64)
            u_au = (u_cols.conj() * (ref.A @ u_cols)).sum(dim=0)
            z_norm2 = (zw.conj() * zw).real.sum(dim=0).to(torch.float64)
            z_r = (zw.conj() * rw).sum(dim=0)
            z_hz = (zw.conj() * hzw).sum(dim=0)
            denom = (u_norm2 + z_norm2).clamp(min=1e-30)
            num_complex = u_au + 2.0 * z_r.real + z_hz
            graph_e_real = (num_complex.real / denom).to(torch.float64)
            num_imag = (
                num_complex.imag
                if num_complex.is_complex()
                else torch.zeros_like(num_complex, dtype=torch.float64)
            )
            graph_e_imag = (num_imag / denom).to(torch.float64)
            physical_energy = graph_e_real.sum()
            energy_imag = graph_e_imag.sum()

        layout = RealParameterLayout(state.model)
        y_vec = realify_residual(y_masked)
        is_complex = bool(y_masked.is_complex() or is_complex_amp)

        tangent = None
        if need_tangent:
            design_peak = nwo_design_memory_bytes(
                len(x),
                self.n_columns,
                layout.n_parameters,
                is_complex=is_complex,
                chunk_size=self.jacobian_chunk_size,
            )
            design = build_nwo_design_matrix(
                state.model,
                x,
                sqrt_w,
                outside,
                ell,
                layout,
                n_columns=self.n_columns,
                force_complex=is_complex,
                chunk_size=self.jacobian_chunk_size,
            )
            force = design.T @ y_vec
            tangent = build_nwo_tangent_operator(
                design,
                layout=layout,
                parallel=getattr(state, "parallel", SampleParallel()),
                residual_shape=tuple(y_masked.shape),
                complex_residual=is_complex,
                design_peak_bytes=design_peak,
            )
        else:
            force = nwo_center_force_vjp(
                state.model,
                x,
                sqrt_w,
                outside,
                ell,
                layout,
                y_masked,
                chunk_size=self.jacobian_chunk_size,
            )

        diag_dict: dict[str, Any] = {}
        if diagnostics:
            defect_norm = float(torch.linalg.vector_norm(y_vec).item())
            z_weighted_norm2 = float(z_norm2.sum().item())
            diag_dict = {
                "energy_kind": "graph_rayleigh_sum",
                "graph_energies_Eh": [float(v) for v in graph_e_real.detach().cpu().tolist()],
                "response_defect_norm": defect_norm,
                "z_weighted_norm2": z_weighted_norm2,
                "n_centers": int(len(x)),
                "n_external_centers": int(outside.sum().item()),
                "n_unique_kets": n_unique_kets,
                "neighbor_coverage": float(n_unique_kets) / float(H.space.index.dimension)
                if n_unique_kets > 0
                else 0.0,
                "action_method": action_method,
                "has_anchor": anchor_dev is not None,
                "n_candidate_edges_anchor": int(anc_stats["n_candidate_edges"]),
                "n_anchor_hits": int(anc_stats["n_anchor_hits"]),
                "exact_sum": bool(exact),
                "columns": list(self.columns),
                "block_version": int(block.version),
                "block_digest": block.digest,
            }

        return ObjectiveEvaluation(
            loss=loss,
            physical_energy=physical_energy,
            energy_imag=energy_imag,
            force=force.to(torch.float64),
            layout=layout,
            tangent=tangent,
            target=y_vec,
            measure=batch,
            diagnostics=diag_dict,
            revision=layout.version_signature(),
            ipi=None,
        )


__all__ = ["NWO"]
