"""Plan 3.1 compensated-source NWO development trainer.

Uses bounded trial steps for the proximal shifted half-Hylleraas functional with frozen physical columns
``Y_k = Z^0 A_{z,k} + F_k W_k`` and trial parameterization ``Y_theta = Y_k + (F_theta - F_k) W_k``:

    (C - E_i + s_i) y_{k+1,i} = -B u_i + s_i y_{k,i}

The proximal force vanishes at Y_theta = Y_k. No claim of global positivity.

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

from .binding import bind, restore_development
from .correct import Correction, filehash
from .trust import head_metric, paired_trace, ritz_rotation, trusted_step


class CompensatedSourceCorrection(Correction):
    """Plan 3.1 compensated-source NWO trainer on real FP64 semistochastic panels."""

    def __init__(
        self,
        trainer,
        *,
        downshift: float = 0.6,
        accept_se: float = 1.0,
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
        if not np.isfinite(accept_se) or accept_se < 0:
            raise ValueError("accept_se must be finite and nonnegative")
        self.frozen_a = None
        self.accept_se = accept_se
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
        if self.frozen_a is None:
            info = super().fit(i)
        else:
            if i != 0:
                raise ValueError("frozen A is valid only at the block origin")
            self.a, primary, mats, info = self.frozen_a
        # Freeze current neural heads for Y_k = Z0 @ A_z + F_k @ W (no H F_k needed).
        self.frozen_family = copy.deepcopy(self.t.family).to(self.dev)
        self.frozen_family.eval()
        for p in self.frozen_family.parameters():
            p.requires_grad_(False)

        # Whiten in one common metric and rotate T, Z and F together. The
        # legacy pilot is independent. Frozen-A mode deliberately keeps the A fit
        # and both of its split estimates; none is independent validation.
        if self.frozen_a is None:
            mats = self.moments(self.panels(i, "comp_fit_e", self.groups), i, "comp_fit_e")
            g, k = mats.mean(0)
        else:
            g, k = primary
        e, rot, cond = ritz_rotation(self.a.mH @ g @ self.a, self.a.mH @ k @ self.a)
        self.a = (self.a @ rot).detach()
        self.e_k = e + self.c
        p = self.t.reference.p
        d = self.a[p:]
        wn = self.a[-self.m :]
        az = self.a[p : p + self.m]

        def norm(c, G):
            return (c.mH @ G @ c).diagonal().real.clamp_min(0.0).sqrt().cpu().tolist()

        # This diagnostic does not assign LMCT character or infer full-Q definiteness.
        def spectrum(G, K):
            return ritz_rotation(G[p:, p:], K[p:, p:])[0] + self.c

        try:
            lam = spectrum(g, k)
            half = [float(spectrum(*x.mean(0))[0]) for x in torch.tensor_split(mats, 2)]
            margins = lam[0] - self.e_k + self.shifts
            diagnostics = {
                "status": "pilot_only",
                "spectrum_Eh": lam.tolist(),
                "min_halves_Eh": half,
                "per_root_shifted_margin_Eh": margins.tolist(),
                "minimum_half_margin_Eh": min(half) - float((self.e_k - self.shifts).max()),
                "n_low_modes_per_root": (lam[:, None] < self.e_k - self.shifts).sum(0).tolist(),
            }
        except ValueError:
            diagnostics = {"status": "unresolved_gram"}
        gdd = g[p:, p:]
        ev = torch.linalg.eigvalsh((d.mH @ gdd @ d + (d.mH @ gdd @ d).mH) * 0.5)
        info.update(
            downshift_Eh=self.downshift,
            frozen_energies_Eh=self.e_k.tolist(),
            fit_G_cond=cond,
            W_singular_values=torch.linalg.svdvals(wn).tolist(),
            w_norm_fraction=norm(wn, g[-self.m :, -self.m :]),
            z0_norm_fraction=norm(az, g[p : p + self.m, p : p + self.m]),
            y_singular_values=ev.clamp_min(0).sqrt().tolist(),
            physical_reference_singular_values=torch.linalg.svdvals(self.a[:p]).tolist(),
            projected_curvature=diagnostics,
        )
        return info

    def step(self, i):
        return trusted_step(self, i)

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
        metric = head_metric(
            d_pat, self.e_k, self.shifts, w_k, self.metric_floor, self.metric_inertia
        )

        directions = []
        slopes = []
        caps = []
        for a, lay in enumerate(t.layouts):
            if float(w_row_sq[a]) <= 1e-14:
                directions.append(torch.zeros_like(lay.pack_parameters()).detach())
                slopes.append(0.0)
                caps.append(0.0)
                continue
            metric_col = metric[:, a]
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
        accept_se=args.accept_se,
        groups=args.groups,
        outer=args.outer,
        pool=args.pool,
        lr=args.lr,
        metric_floor=args.metric_floor,
        metric_inertia=args.metric_inertia,
        repeat=args.repeat,
        readout=args.readout,
    )
    if args.balanced_a is not None:
        pilot.frozen_a = bind(args.balanced_a, pilot, meta)
    fits = [pilot.fit(0)]
    start_a = pilot.a.detach().clone()
    held = pilot.panels(0, "outer-fixed-holdout", pilot.groups)
    pre = pilot.moments(held, 0, "outer-fixed-holdout", start_a)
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
            log.flush()
    post = pilot.moments(held, 0, "outer-fixed-holdout", start_a)
    paired = paired_trace(pre, post)
    pilot.a = start_a
    after_same = pilot.measure(args.steps + 1, "check-same")
    if pilot.frozen_a is None:
        fits.append(pilot.fit(args.steps + 2))
        after_refit = pilot.measure(args.steps + 3, "check-refit")
    else:
        after_refit = None
    end_a = pilot.a.detach().cpu().clone()
    if trainer.device.type == "cuda":
        torch.cuda.synchronize(trainer.device)
    summary = {
        "schema": "nwo.repair.compensated.v2",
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
        "fits": fits,
        "terminal_columns": "refit" if pilot.frozen_a is None else "held_start_only",
        "accept_se": args.accept_se,
        "paired_held_start_gauge": paired,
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
        "initial_coefficients_raw": start_a.cpu(),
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
    parser.add_argument(
        "--balanced-a", type=Path, help="One short block on checked, frozen A. No implicit re-fit."
    )
    parser.add_argument("--accept-se", type=float, default=1.0)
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
    if args.balanced_a is not None and args.steps > args.period:
        parser.error("a frozen A requires steps <= period; run a fresh A between blocks")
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
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if ck.get("schema") == "nwo.repair.development.v1":
        restore_development(t, ck, filehash(args.lock), cfg)
    else:
        ck = t.load_checkpoint(args.checkpoint)
    if (
        ck["case_id"] != t.spec.case_id
        or ck.get("target", t.target) != t.target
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
