"""Plan 3.1 compensated-source NWO development trainer.

Minimizes the proximal shifted half-Hylleraas functional with frozen physical columns
``Y_k = Z^0 A_{z,k} + F_k W_k`` and trial parameterization ``Y_theta = Y_k + (F_theta - F_k) W_k``:

    (C - E_i + s_i) y_{k+1,i} = -B u_i + s_i y_{k,i}

so that a safely positive-definite downshift ``s_i > 0`` stabilizes the inner problem
while vanishing identically at the fixed point ``Y_theta = Y_k``.

Development runner only: no DMRG access, no modification of historical Phase 3 locks.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from nqs_torch.estimator import pattern_mean_diagonal
from nqs_torch.gradient._nwo import (
    build_nwo_preconditioned_design_and_target,
    compensated_source_pullback,
    projected_amplitude,
)
from tools.validation.nwo_phase0.common import model_parameter_digest
from tools.validation.nwo_phase3.cli import _build_nwo_trainer_from_cfg
from tools.validation.nwo_phase3.lock import load_and_verify_lock

from .correct import Correction, filehash, rayleigh


class CompensatedSourceCorrection(Correction):
    """Plan 3.1 compensated-source NWO trainer on real FP64 semistochastic panels."""

    def __init__(
        self,
        trainer,
        *,
        downshift: float = 0.6,
        groups: int = 4,
        outer: int = 512,
        pool: int = 4,
        lr: float = 0.2,
        metric_floor: float = 0.05,
        metric_inertia: float = 0.1,
        repeat: int = 0,
        readout: str | None = None,
    ):
        super().__init__(
            trainer,
            groups=groups,
            outer=outer,
            pool=pool,
            lr=lr,
            metric_floor=metric_floor,
            metric_inertia=metric_inertia,
            repeat=repeat,
            readout=readout,
        )
        if not np.isfinite(downshift) or downshift < 0.0:
            raise ValueError("downshift must be finite and non-negative")
        self.downshift = float(downshift)
        self.shifts = torch.full((self.m,), self.downshift, dtype=torch.float64, device=self.dev)
        self.e_k: torch.Tensor | None = None
        self.frozen_family: torch.nn.Module | None = None

    @torch.no_grad()
    def _eval_frozen_f(self, x: torch.Tensor, outside: torch.Tensor) -> torch.Tensor:
        assert self.frozen_family is not None
        return projected_amplitude(
            self.frozen_family,
            x,
            self.t.log_scales,
            outside_mask=outside,
            chunk_size=self.t.forward_chunk,
        ).to(torch.float64)

    @torch.no_grad()
    def fit(self, i: int) -> dict:
        info = super().fit(i)
        # Freeze current neural heads for Y_k = Z0 @ A_z + F_k @ W (no H F_k needed).
        self.frozen_family = copy.deepcopy(self.t.family).to(self.dev)
        self.frozen_family.eval()
        for p in self.frozen_family.parameters():
            p.requires_grad_(False)

        # Estimate frozen root energies E_k on an independent pilot panel.
        mats = self.moments(self.panels(i, "comp_fit_e", self.groups), i, "comp_fit_e", self.a)
        g, k = mats.mean(0)
        _, lam, cond = rayleigh(g, k)
        e_diag = (torch.diagonal(k).real / torch.diagonal(g).real.clamp_min(1e-30)) + self.c
        self.e_k = e_diag.detach().to(torch.float64)

        # Report normalized W contribution on the frozen columns.
        p_dim = self.t.reference.p
        w_mix = self.a[p_dim + self.m :]
        az = self.a[p_dim : p_dim + self.m]
        b = self.panels(i, "comp_w_diag", 1)[0]
        v, w, _ = self.rows(b, i, "comp_w_diag", 0)
        x_tot = v @ self.a
        f_part = v[:, p_dim + self.m :] @ w_mix
        z_part = v[:, p_dim : p_dim + self.m] @ az
        tot_norm = torch.sqrt((w[:, None] * x_tot.square()).sum(dim=0).clamp_min(1e-30))
        f_norm = torch.sqrt((w[:, None] * f_part.square()).sum(dim=0))
        z_norm = torch.sqrt((w[:, None] * z_part.square()).sum(dim=0))
        info.update(
            downshift_Eh=self.downshift,
            frozen_energies_Eh=self.e_k.cpu().tolist(),
            fit_G_cond=cond,
            w_norm_fraction=(f_norm / tot_norm).cpu().tolist(),
            z0_norm_fraction=(z_norm / tot_norm).cpu().tolist(),
        )
        return info

    def propose(self, i: int):
        t = self.t
        assert self.a is not None and self.e_k is not None and self.frozen_family is not None
        p_dim = t.reference.p
        u_k = self.a[:p_dim]
        az_k = self.a[p_dim : p_dim + self.m]
        w_k = self.a[p_dim + self.m :]

        b = self.panels(i, "grad", 1)[0]
        x = b.configurations
        v, w, hv = self.rows(b, i, "grad", 0)
        outside = ~t.reference.is_core_mask(x)

        bu = (hv[:, :p_dim] @ u_k).masked_fill(~outside[:, None], 0.0)
        z0 = v[:, p_dim : p_dim + self.m]
        hz0 = hv[:, p_dim : p_dim + self.m]
        f_th = v[:, p_dim + self.m :]
        hf_th = hv[:, p_dim + self.m :]
        f_k = self._eval_frozen_f(x, outside)

        y_theta = (z0 @ az_k + f_th @ w_k).masked_fill(~outside[:, None], 0.0)
        hy_theta = (hz0 @ az_k + hf_th @ w_k).masked_fill(~outside[:, None], 0.0)
        y_frozen = (z0 @ az_k + f_k @ w_k).masked_fill(~outside[:, None], 0.0)

        g_f, d_theta = compensated_source_pullback(
            bu,
            y_theta,
            hy_theta,
            y_frozen,
            self.e_k,
            self.shifts,
            w_k,
            outside_mask=outside,
        )

        # Positive pattern-mean diagonal preconditioner for C - E_i + s_i.
        d_pat = pattern_mean_diagonal(t.H, x)
        w_row_sq = (w_k.square()).sum(dim=1)  # [m_heads]
        floor = max(float(w_row_sq.max()) * 1e-4, 1e-8, self.metric_inertia)

        directions = []
        slopes = []
        caps = []
        for a, lay in enumerate(t.layouts):
            if float(w_row_sq[a]) <= 1e-14:
                directions.append(torch.zeros_like(lay.pack_parameters()).detach())
                slopes.append(0.0)
                caps.append(0.0)
                continue
            diag_shift = (d_pat - self.e_k[a] + self.shifts[a]).clamp_min(self.metric_floor)
            metric_col = diag_shift * w_row_sq[a].clamp_min(floor)
            design, y, sqrt_m, _ = build_nwo_preconditioned_design_and_target(
                t.heads[a],
                x,
                w,
                outside,
                t.log_scales[a],
                lay,
                metric_col=metric_col,
                pullback_col=g_f[:, a],
                space=t.reference.space,
                chunk_size=min(256, t.forward_chunk),
                deduplicate_centers=True,
            )
            if len(design) == 0:
                raise ValueError("empty external design")
            self.work["jacobian_rows"] += len(design)
            ridge = max(
                t.min_ridge, t.relative_ridge * float(design.square().sum()) / t.damping_denom
            )
            gram = design @ design.T
            gram.diagonal().add_(ridge)
            step = self.lr * (design.T @ torch.linalg.solve(gram, y))
            if not bool(torch.isfinite(step).all()):
                raise ValueError("nonfinite compensated-source direction")
            step *= min(1.0, t.max_param_step / max(1e-20, float(step.norm())))
            tangent = design @ step
            amp = float((tangent / sqrt_m).norm() * w_k[a].norm())
            caps.append(amp)
            slopes.append(float(tangent @ y))
            directions.append(step)

        y_norm = float(torch.sqrt((w[:, None] * y_theta.square()).sum().clamp_min(1e-30)))
        delta_norm = float(torch.sqrt((w[:, None] * (y_theta - y_frozen).square()).sum()))
        res_norm = float(torch.sqrt((w[:, None] * d_theta.square()).sum()))
        cap = min(1.0, t.max_rel_tangent_step * max(y_norm, 1.0) / max(sum(caps), 1e-20))
        return [cap * d for d in directions], {
            "physical_cap": cap,
            "slopes": slopes,
            "w_row_norm_sq": w_row_sq.cpu().tolist(),
            "response_delta_norm": delta_norm,
            "compensated_residual_norm": res_norm,
        }


def run_compensated(trainer, args, out: Path, meta: dict) -> dict:
    start = perf_counter()
    pilot = CompensatedSourceCorrection(
        trainer,
        downshift=args.downshift,
        groups=args.groups,
        outer=args.outer,
        pool=args.pool,
        lr=args.lr,
        metric_floor=args.metric_floor,
        metric_inertia=args.metric_inertia,
        repeat=args.repeat,
        readout=args.readout,
    )
    fits = [pilot.fit(0)]
    start_a = pilot.a.cpu().numpy()
    before = pilot.measure(0, "check-before")
    records = []
    with (out / "steps.jsonl").open("w", encoding="utf-8") as log:
        for i in range(1, args.steps + 1):
            t0 = perf_counter()
            rec = pilot.step(i)
            rec["seconds"] = perf_counter() - t0
            if i % args.period == 0 and i < args.steps:
                fits.append(pilot.fit(i))
            records.append(rec)
            log.write(json.dumps(rec, allow_nan=False) + "\n")
    after_same = pilot.measure(args.steps + 1, "check-same")
    end_fit = pilot.fit(args.steps + 2)
    end_a = pilot.a.cpu().numpy()
    after_refit = pilot.measure(args.steps + 3, "check-refit")
    if trainer.device.type == "cuda":
        torch.cuda.synchronize(trainer.device)
    summary = {
        "schema": "nwo.repair.compensated.v1",
        "scope": "development only; Plan 3.1 compensated-source NWO; not a blind audit",
        "parent": {
            "lock": meta["lock"],
            "input": meta["input"],
            "kzz": meta["kzz"],
            "model_digest": meta["model_digest"],
        },
        "arm": trainer.arm,
        "readout": pilot.readout,
        "seed": trainer.seed,
        "start_attempt": trainer.attempt,
        "steps": args.steps,
        "accepted_steps": sum(int(r["accepted"]) for r in records),
        "downshift_Eh": args.downshift,
        "outer": args.outer,
        "pool": args.pool,
        "groups": args.groups,
        "lr": args.lr,
        "metric_floor": args.metric_floor,
        "metric_inertia": args.metric_inertia,
        "period": args.period,
        "repeat": args.repeat,
        "fits": fits + [end_fit],
        "before_fixed_trace": before,
        "after_same_columns_trace": after_same,
        "after_refit_trace": after_refit,
        "work": pilot.work,
        "seconds": perf_counter() - start,
        "device": str(trainer.device),
        "torch": str(torch.__version__),
        "model_digest": model_parameter_digest(trainer.family),
    }
    checkpoint = {
        "schema": "nwo.repair.development.v1",
        "model_state_dict": trainer.family.state_dict(),
        "arm": trainer.arm,
        "case_id": trainer.spec.case_id,
        "seed": trainer.seed,
        "width": meta["width"],
        "sets": meta["sets"],
        "attempt": trainer.attempt + args.steps,
        "reference_digest": trainer.reference.digest,
        "anchor_digest": trainer.anchor.digest,
        "model_digest": summary["model_digest"],
        "log_scales": trainer.log_scales,
        "coefficients_raw": end_a,
        "initial_coefficients_raw": start_a,
        "summary": summary,
    }
    torch.save(checkpoint, out / "development.pt")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--arm", choices=("sds", "full"), required=True)
    parser.add_argument("--readout", choices=("sds", "full"), default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--downshift", type=float, default=0.6)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--outer", type=int, default=512)
    parser.add_argument("--pool", type=int, default=4)
    parser.add_argument("--groups", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.2)
    parser.add_argument("--metric-floor", type=float, default=0.05)
    parser.add_argument("--metric-inertia", type=float, default=0.1)
    parser.add_argument("--period", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=0)
    args = parser.parse_args()
    if args.out_dir.exists() or args.out_dir.is_symlink():
        raise FileExistsError(args.out_dir)
    if args.steps < 1 or args.period < 1:
        raise ValueError("invalid branch length")
    lock = load_and_verify_lock(args.lock, arm=args.arm, seed=args.seed)
    cfg = lock["resolved_config"]
    directory = Path(lock["input_manifest_path"]).parent
    for name in ("manifest.json", "anchor_kzz.json"):
        if not (directory / name).is_file():
            raise FileNotFoundError(directory / name)
    t, _ = _build_nwo_trainer_from_cfg(
        directory, cfg, arm=args.arm, seed=args.seed, device=torch.device(args.device)
    )
    ck = t.load_checkpoint(args.checkpoint)
    if (
        ck["case_id"] != t.spec.case_id
        or ck["target"] != t.target
        or ck["width"] != cfg["model"]["width"]
        or ck["sets"] != cfg["model"]["sets"]
        or ck["model_digest"] != model_parameter_digest(t.family)
    ):
        raise ValueError("source model/config mismatch")
    meta = {
        "width": ck["width"],
        "sets": ck["sets"],
        "lock": filehash(args.lock),
        "input": filehash(args.checkpoint),
        "kzz": filehash(directory / "anchor_kzz.json"),
        "model_digest": ck["model_digest"],
    }
    args.out_dir.mkdir(exist_ok=False, parents=True)
    print(json.dumps(run_compensated(t, args, args.out_dir, meta), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
