"""One-step or short-branch physical trace correction of a frozen Phase 3 NWO model.

This is a development runner. No DMRG data, no reference energies, no final
blind audit and no change to the historical trainer or its counters.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from nqs_torch.estimator import (
    build_sds_basis_map,
    eval_split_panel_vy,
    pattern_mean_diagonal,
    select_nwo_a1_a2,
)
from nqs_torch.gradient._nwo import build_nwo_preconditioned_design_and_target
from nqs_torch.local_energy import AnchorActionCache
from tools.validation.nwo_phase0.common import model_parameter_digest, stream_seed
from tools.validation.nwo_phase3.cli import _build_nwo_trainer_from_cfg
from tools.validation.nwo_phase3.lock import load_and_verify_lock
from tools.validation.nwo_phase3.runner import build_phase3_rank_measure

from .pooling import pool_panel


def herm(x):
    return (x + x.mH) * 0.5


def rayleigh(g, k, rtol=1e-9):
    """Return trace, right multiplier and condition number in a fixed gauge."""
    g, k = herm(g), herm(k)
    ev = torch.linalg.eigvalsh(g)
    if ev[0] <= ev[-1] * rtol or ev[0] <= 0 or not torch.isfinite(k).all():
        raise ValueError("unresolved target Gram or nonfinite moment")
    lam = torch.linalg.solve(g, k)
    return lam.trace().real, lam, float((ev[-1] / ev[0]).item())


def trace_force(x, hx, g, k, mixing):
    """d tr(G^-1 K) = Re tr(dF^H force) for X=base+F@mixing; project to Q outside."""
    trace, lam, cond = rayleigh(g, k)
    # RHS evaluation is detached. Never invert the physical mixing matrix.
    right = torch.linalg.solve(herm(g), mixing.mH)
    force = 2 * (hx - x @ lam) @ right
    influence = (mixing @ right).diagonal().real
    return force, influence, trace, cond


def sample_moments(v, hv, w):
    wv = w[:, None] * v
    return wv.mH @ v, wv.mH @ hv


class Correction:
    """Real FP64 pilot. Refit on independent panels and use paired trial evaluations."""

    def __init__(
        self,
        trainer,
        *,
        groups=4,
        outer=512,
        pool=1,
        lr=0.05,
        metric_floor=0.05,
        metric_inertia=0.1,
        repeat=0,
        readout=None,
    ):
        self.t = trainer
        self.m = trainer.spec.n_roots
        self.dev = trainer.device
        self.groups, self.outer, self.pool, self.lr = groups, outer, pool, lr
        self.metric_floor = metric_floor
        self.metric_inertia = metric_inertia
        self.repeat = repeat
        self.readout = readout or trainer.arm
        if min(groups, outer, pool, lr, metric_floor) <= 0 or groups < 2 or metric_inertia < 0:
            raise ValueError("invalid pilot size or step")
        if trainer.action_method != "semistochastic" or trainer.reference.dtype != torch.float64:
            raise ValueError("requires FP64 semistochastic reference")
        self.policy = build_phase3_rank_measure(
            trainer.spec, trainer.reference, trainer.anchor, include_core=True, n_outer=outer * pool
        )
        self.cache = AnchorActionCache.from_anchor(
            trainer.reference,
            trainer.anchor,
            pivot_row=trainer.spec.rhf_row,
            device=self.dev,
            max_entries=131072,
        )
        self.a = None
        self.c = float(trainer.A_evals_np[0])
        self.work = {"candidate_rows": 0, "action_rows": 0, "jacobian_rows": 0}

    def key(self, i, role, g, part):
        return stream_seed(
            {
                "stream": "repair_trace_v1",
                "seed": self.t.seed,
                "case": self.t.spec.case_id,
                "start": self.t.attempt,
                "i": i,
                "role": role,
                "panel": g,
                "part": part,
                "repeat": self.repeat,
            }
        )

    def gen(self, *keys):
        return torch.Generator(device=self.dev).manual_seed(self.key(*keys))

    @torch.no_grad()
    def panels(self, i, role, n):
        t = self.t
        batches = []
        for j in range(n):
            b = self.policy.draw(t.reference.space, self.key(i, role, j, "pool"), device=self.dev)
            x = b.configurations
            self.work["candidate_rows"] += len(x)
            if self.pool > 1:
                # Rebalance the cheap exterior columns inside this candidate pool.
                z = t.anchor.lookup(t.reference.space, x)
                f = torch.cat(
                    [
                        t.q_family.amplitude(xx, log_scale=t.log_scales[None, :])
                        for xx in x.split(t.forward_chunk)
                    ]
                )
                a = torch.cat((z, f), dim=1)
                w = (-b.log_measure).exp()
                norm2 = (w[:, None] * a.abs().square()).sum(0)
                a = a / norm2.clamp_min(1e-24).sqrt()
                b, _ = pool_panel(
                    b,
                    t.reference.is_core_mask(x),
                    a,
                    draws=self.outer,
                    generator=self.gen(i, role, j, "pick"),
                )
            batches.append(b)
        return batches

    @torch.no_grad()
    def rows(self, b, i, role, j):
        t = self.t
        self.work["action_rows"] += len(b.configurations)
        v, w, hv, _, _ = eval_split_panel_vy(
            t.H,
            t.reference,
            t.q_family,
            t.log_scales,
            b,
            anchor=t.anchor,
            anchor_cache=self.cache,
            action_method=t.action_method,
            threshold=t.threshold,
            n_draws=t.train_weak_draws,
            dual_replica=False,
            generator=self.gen(i, role, j, "edges"),
            chunk_size=t.forward_chunk,
        )
        if v.is_complex() or hv.is_complex():
            raise ValueError("real amplitudes required in the Phase 3 training path")
        return v, w, hv

    @torch.no_grad()
    def moments(self, batches, i, role, a=None):
        vals = []
        for j, b in enumerate(batches):
            v, w, hv = self.rows(b, i, role, j)
            if a is not None:
                v, hv = v @ a, hv @ a
            vals.append(torch.stack(sample_moments(v, hv - self.c * v, w)))
        return torch.stack(vals)

    @torch.no_grad()
    def fit(self, i):
        # All construction is disconnected from search, step checks and blind audits.
        t = self.t

        def pair(role):
            g, k = self.moments(self.panels(i, role, self.groups), i, role).mean(0)
            return g.cpu().numpy(), (k + self.c * g).cpu().numpy()

        s, k = pair("M")
        bmap = build_sds_basis_map(
            s,
            k,
            t.A_evals_np,
            t.A_evecs_np,
            m=self.m,
            mode=self.readout,
            rank_tol=t.rank_tol,
            secondary_min_gap=t.secondary_min_gap,
        )
        if bmap.status != "ok" or bmap.L is None:
            raise ValueError(f"basis construction failed: {bmap.reason}")
        lift = bmap.L
        if lift.shape[1] <= self.m:
            raise ValueError("no guard root")
        s1, k1 = pair("A1")
        s2, k2 = pair("A2")
        sel = select_nwo_a1_a2(
            *(lift.T @ r @ lift for r in (s1, k1, s2, k2)),
            n_roots=self.m,
            clusters=[self.m],
            n_guard=min(t.spec.n_guard, lift.shape[1] - self.m),
            rank_tol=t.rank_tol,
            guard_tol=t.guard_tol,
            cluster_tol=t.cluster_tol,
        )
        if sel.status != "ok" or sel.coefficients is None:
            raise ValueError(f"root selection failed: {sel.reason}")
        a = lift @ sel.coefficients
        if np.linalg.norm(a.T @ s2 @ a - np.eye(self.m)) > 1e-6:
            raise ValueError("target orthogonality failure")
        # The physical state is held fixed throughout a trial, including the SDS map.
        self.a = torch.as_tensor(a, dtype=torch.float64, device=self.dev)
        return {
            "fit_attempt": i,
            "dim": int(lift.shape[1]),
            "guard_gap_Eh": sel.min_guard_gap_Eh,
            "W_singular_values": np.linalg.svd(a[-self.m :], compute_uv=False).tolist(),
        }

    @torch.no_grad()
    def measure(self, i, role):
        mats = self.moments(self.panels(i, role, self.groups), i, role, self.a)
        g, k = mats.mean(0)
        tr, _, cond = rayleigh(g, k)
        loo = torch.stack([rayleigh(*(mats.sum(0) - r))[0] for r in mats])
        se = float(torch.linalg.vector_norm(loo - loo.mean()) * ((len(loo) - 1) / len(loo)) ** 0.5)
        return {"trace_Eh": float(tr) + self.m * self.c, "trace_se_mEh": 1000 * se, "G_cond": cond}

    def propose(self, i):
        t = self.t
        # Pilot absolute scale and a new independent force panel.
        g, k = self.moments(self.panels(i, "pilot", self.groups), i, "pilot", self.a).mean(0)
        b = self.panels(i, "grad", 1)[0]
        x = b.configurations
        v, w, hv = self.rows(b, i, "grad", 0)
        u, hu = v @ self.a, hv @ self.a
        W = self.a[-self.m :]
        force, h, tr, cond = trace_force(u, hu - self.c * u, g, k, W)
        outside = ~t.reference.is_core_mask(x)
        # A positive metric only. No shift occurs in the physical objective.
        d = pattern_mean_diagonal(t.H, x) - (self.c + tr / self.m)
        metric = (d.square() + self.metric_floor**2).sqrt()
        floor = max(float(h.max()) * 1e-4, 1e-8, self.metric_inertia)
        directions = []
        slopes = []
        caps = []
        for a, lay in enumerate(t.layouts):
            if float(h[a]) <= 1e-14:
                directions.append(torch.zeros_like(lay.pack_parameters()).detach())
                slopes.append(0.0)
                caps.append(0.0)
                continue
            design, y, sqrt_m, _ = build_nwo_preconditioned_design_and_target(
                t.heads[a],
                x,
                w,
                outside,
                t.log_scales[a],
                lay,
                metric_col=metric * h[a].clamp_min(floor),
                pullback_col=force[:, a],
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
                raise ValueError("nonfinite physical direction")
            step *= min(1.0, t.max_param_step / max(1e-20, float(step.norm())))
            tangent = design @ step
            # Upper bound via triangle inequality, including physical head mixing.
            amp = float((tangent / sqrt_m).norm() * W[a].norm())
            caps.append(amp)
            slopes.append(float(tangent @ y))
            directions.append(step)
        cap = min(1.0, t.max_rel_tangent_step * float(g.trace().sqrt()) / max(sum(caps), 1e-20))
        return [cap * d for d in directions], {
            "pilot_cond": cond,
            "physical_cap": cap,
            "slopes": slopes,
            "head_influence": h.tolist(),
        }

    def step(self, i):
        t = self.t
        save = t._snapshot_params()
        ds, info = self.propose(i)
        chk = self.panels(i, "check", self.groups)

        def score():
            g, k = self.moments(chk, i, "check", self.a).mean(0)
            return float(rayleigh(g, k)[0])

        old = score()
        accepted = False
        tried = []
        try:
            for scale in (1.0, 0.5, 0.25):
                t._restore_params([p - scale * d for p, d in zip(save, ds, strict=True)])
                val = score()
                tried.append(1000 * (val - old))
                if np.isfinite(val) and val < old:
                    accepted = True
                    break
        finally:
            if not accepted:
                t._restore_params(save)
        return {**info, "i": i, "accepted": accepted, "paired_trial_delta_mEh": tried}


def run(trainer, args, out, meta):
    start = perf_counter()
    pilot = Correction(
        trainer,
        groups=args.groups,
        outer=args.outer,
        pool=args.pool,
        lr=args.lr,
        metric_floor=args.metric_floor,
        metric_inertia=args.metric_inertia,
        repeat=args.repeat,
        readout=args.readout,
    )
    fit_log = [pilot.fit(0)]
    initial = pilot.measure(0, "monitor-start")
    start_a = pilot.a.clone()
    held = pilot.panels(0, "paired-held", args.groups)
    before = pilot.moments(held, 0, "paired-held", start_a)
    n_ok = 0
    with (out / "steps.jsonl").open("x", encoding="utf8") as fh:
        for j in range(1, args.steps + 1):
            if j > 1 and (j - 1) % args.period == 0:
                fit_log.append(pilot.fit(j - 1))
            record = pilot.step(j)
            n_ok += int(record["accepted"])
            fh.write(json.dumps(record, allow_nan=False) + "\n")
            fh.flush()
    # No free final refresh. Also report the original coefficients with the final F.
    last = pilot.measure(args.steps, "monitor-end")
    end_a = pilot.a
    pilot.a = start_a
    same = last if len(fit_log) == 1 else pilot.measure(args.steps, "monitor-end-start-gauge")
    after = pilot.moments(held, 0, "paired-held", start_a)

    def delta(a, b):
        return 1000 * (rayleigh(*b)[0] - rayleigh(*a)[0])

    x, y = before.sum(0), after.sum(0)
    loo = torch.stack([delta(x - a, y - b) for a, b in zip(before, after, strict=True)])
    paired = {
        "delta_trace_mEh": float(delta(x, y)),
        "jackknife_se_mEh": float(
            torch.linalg.vector_norm(loo - loo.mean()) * ((len(loo) - 1) / len(loo)) ** 0.5
        ),
    }
    if trainer.device.type == "cuda":
        torch.cuda.synchronize(trainer.device)
    elapsed = perf_counter() - start
    summary = {
        "status": "development_only",
        "parent": meta,
        "args": {k: str(x) if isinstance(x, Path) else x for k, x in vars(args).items()},
        "readout": pilot.readout,
        "initial": initial,
        "paired_held_start_gauge": paired,
        "last": last,
        "last_start_gauge": same,
        "source_attempt": trainer.attempt,
        "correction_attempts": args.steps,
        "accepted": n_ok,
        "fit_log": fit_log,
        "work": pilot.work,
        "cache": dict(pilot.cache.stats),
        "seconds_excluding_load_io": elapsed,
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


def filehash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--arm", choices=("sds", "full"), required=True)
    parser.add_argument("--readout", choices=("sds", "full"), default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--outer", type=int, default=512)
    parser.add_argument("--pool", type=int, default=4)
    parser.add_argument("--groups", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--metric-floor", type=float, default=0.05)
    parser.add_argument("--metric-inertia", type=float, default=0.1)
    parser.add_argument("--period", type=int, default=10)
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
    print(json.dumps(run(t, args, args.out_dir, meta), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
