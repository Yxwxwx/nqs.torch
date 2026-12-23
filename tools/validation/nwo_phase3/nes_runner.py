"""Phase 3 resumable native SA-NNBF NES runner (explicit 4000 attempts, max_wall_s=0).

Preserves native ``MultiState + NESMetropolis(mode="guided") + ExcitedVMC(NES) +
BoundedSGD + MinSR + atomic_step=True`` while removing the Phase 2 400-step / 300-s
implicit truncation and supporting exact segmented checkpoint/resume.
"""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import torch

from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import ExcitedVMC
from nqs_torch.memory import MemoryPolicy
from nqs_torch.objective import NES
from nqs_torch.optimizer import BoundedSGD, MinSR
from nqs_torch.sampler import NESMetropolis
from nqs_torch.sampler._multistate import MeasureSamplerState, TupleSamplerState
from nqs_torch.sampler.rules import CompositeRule, ConstrainedRule, UniformExcitationRule
from nqs_torch.vqs import MultiState
from tools.validation.nwo_phase0.common import (
    atomic_torch_save,
    atomic_write_json,
    model_parameter_digest,
    stream_seed,
)
from tools.validation.nwo_phase2.cases import CaseSpec, build_case_spin_heads


class Phase3NESRunner:
    """Resumable native NES engine wrapper with exact attempt/accept/reject accounting."""

    def __init__(
        self,
        spec: CaseSpec,
        H,
        *,
        seed: int,
        width: int = 92,
        sets: int = 4,
        n_tuples: int = 256,
        n_chains: int = 32,
        sweep_size: int = 16,
        n_discard: int = 32,
        lr: float = 0.05,
        diag_shift: float = 0.01,
        max_displacement: float = 0.5,
        action_method: str = "semistochastic",
        threshold: float = 0.02,
        train_weak_draws: int = 128,
        chunk_size: int = 1024,
        memory_budget_bytes: int = 8 * 1024**3,
        device: str | torch.device = "cpu",
    ) -> None:
        if action_method == "semistochastic" and (
            float(threshold) <= 0.0 or int(train_weak_draws) <= 0
        ):
            raise ValueError("semistochastic NES requires threshold > 0 and train_weak_draws > 0")
        self.spec = spec
        self.H = H
        self.seed = int(seed)
        self.width = int(width)
        self.sets = int(sets)
        self.device = torch.device(device)

        self.family = build_case_spin_heads(
            H.space, spec, self.seed, width=self.width, sets=self.sets, device=self.device
        )
        rule = CompositeRule((UniformExcitationRule(), ConstrainedRule()), probabilities=(0.8, 0.2))
        sampler = NESMetropolis(
            mode="guided",
            guide=H.space.constrained_proposal,
            rule=rule,
            n_chains=int(n_chains),
            sweep_size=int(sweep_size),
            n_discard=int(n_discard),
        )
        self.optimizer = BoundedSGD(
            self.family.parameters(), lr=float(lr), max_displacement=float(max_displacement)
        )
        self.state = MultiState(
            H.space,
            model=self.family,
            sampling=sampler,
            n_samples=int(n_tuples),
            seed=stream_seed({"stream": "p3_nes_sampler", "case": spec.case_id, "seed": self.seed}),
            device=self.device,
            parallel=SampleParallel(),
            chunk_size=int(chunk_size),
            memory=MemoryPolicy(budget_bytes=int(memory_budget_bytes)),
            action_method=str(action_method),
            action_threshold=float(threshold) if action_method == "semistochastic" else 0.0,
            action_draws=int(train_weak_draws) if action_method == "semistochastic" else 0,
        )
        self.engine = ExcitedVMC(
            H,
            state=self.state,
            objective=NES(energy_reduction="sum"),
            optimizer=self.optimizer,
            preconditioner=MinSR(diag_shift=float(diag_shift), memory_budget_bytes="auto"),
            atomic_step=True,
        )

        self.attempt = 0
        self.accepted_steps = 0
        self.rejected_steps = 0
        self.exception_steps = 0
        self.consecutive_exceptions = 0

    def step(self) -> dict[str, Any]:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = perf_counter()
        self.attempt += 1
        att = self.attempt
        try:
            rec = self.engine.step()
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            dt = perf_counter() - t0
            self.accepted_steps += 1
            self.consecutive_exceptions = 0
            out: dict[str, Any] = {
                "attempt": att,
                "accepted": True,
                "reason": "ok",
                "loss": float(rec.loss),
                "seconds": dt,
            }
            extra = getattr(rec, "diagnostics", None) or {}
            for k in ("acceptance_rate", "mean_energy", "energies"):
                if k in extra:
                    out[k] = extra[k]
            return out
        except Exception as exc:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            dt = perf_counter() - t0
            self.rejected_steps += 1
            self.exception_steps += 1
            self.consecutive_exceptions += 1
            return {
                "attempt": att,
                "accepted": False,
                "reason": f"exception:{type(exc).__name__}:{exc}",
                "loss": float("nan"),
                "seconds": dt,
            }

    def save_checkpoint(self, path: Path, *, extra: dict[str, Any] | None = None) -> None:
        # Capture sampler chain state (with explicit kind) and RNG states for exact segmented resume.
        sampler_state = None
        if hasattr(self.state, "sampler_state") and self.state.sampler_state is not None:
            st = self.state.sampler_state
            raw_st = st.get_state() if hasattr(st, "get_state") else dict(st.__dict__)
            sampler_state = {
                k: (v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v)
                for k, v in raw_st.items()
            }
        rng_states: dict[str, Any] = {}
        for attr in ("_sampler_rng", "_estimator_rng", "sampler_rng", "estimator_rng"):
            g = getattr(self.state, attr, None)
            if isinstance(g, torch.Generator):
                rng_states[attr] = g.get_state().cpu()
        payload = {
            "schema": "nwo.phase3.nes_checkpoint.v1",
            "case_id": self.spec.case_id,
            "arm": "nes",
            "seed": self.seed,
            "width": self.width,
            "sets": self.sets,
            "attempt": self.attempt,
            "accepted_steps": self.accepted_steps,
            "rejected_steps": self.rejected_steps,
            "exception_steps": self.exception_steps,
            "consecutive_exceptions": self.consecutive_exceptions,
            "engine_iteration": int(getattr(self.engine, "iteration", 0)),
            "model_state_dict": {
                k: (v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v)
                for k, v in self.family.state_dict().items()
            },
            "model_digest": model_parameter_digest(self.family),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "sampler_state": sampler_state,
            "rng_states": rng_states,
            "torch_cpu_rng": torch.get_rng_state().cpu(),
            "torch_cuda_rng": (
                torch.cuda.get_rng_state(self.device).cpu() if self.device.type == "cuda" else None
            ),
            "extra": extra or {},
        }
        atomic_torch_save(path, payload)

    def load_checkpoint(self, path: Path) -> dict[str, Any]:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if ckpt.get("schema") != "nwo.phase3.nes_checkpoint.v1":
            raise ValueError(f"Unsupported NES checkpoint schema: {ckpt.get('schema')}")
        if int(ckpt["seed"]) != self.seed:
            raise ValueError(f"NES checkpoint seed mismatch: {ckpt['seed']} != {self.seed}")
        if "case_id" in ckpt and str(ckpt["case_id"]) != self.spec.case_id:
            raise ValueError(
                f"NES checkpoint case_id mismatch: {ckpt['case_id']} != {self.spec.case_id}"
            )
        if "width" in ckpt and int(ckpt["width"]) != self.width:
            raise ValueError(f"NES checkpoint width mismatch: {ckpt['width']} != {self.width}")
        if "sets" in ckpt and int(ckpt["sets"]) != self.sets:
            raise ValueError(f"NES checkpoint sets mismatch: {ckpt['sets']} != {self.sets}")

        self.family.load_state_dict(
            {
                k: (v.to(self.device) if isinstance(v, torch.Tensor) else v)
                for k, v in ckpt["model_state_dict"].items()
            }
        )
        if "model_digest" in ckpt:
            actual_digest = model_parameter_digest(self.family)
            if str(ckpt["model_digest"]) != actual_digest:
                raise ValueError(
                    f"NES checkpoint model_digest mismatch: {ckpt['model_digest']} != {actual_digest}"
                )
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        for st_val in self.optimizer.state.values():
            if isinstance(st_val, dict):
                for k, v in st_val.items():
                    if isinstance(v, torch.Tensor):
                        st_val[k] = v.to(self.device)

        self.attempt = int(ckpt["attempt"])
        self.accepted_steps = int(ckpt["accepted_steps"])
        self.rejected_steps = int(ckpt["rejected_steps"])
        self.exception_steps = int(ckpt["exception_steps"])
        self.consecutive_exceptions = int(ckpt.get("consecutive_exceptions", 0))
        if hasattr(self.engine, "iteration"):
            self.engine.iteration = int(ckpt.get("engine_iteration", self.accepted_steps))

        saved_st = ckpt.get("sampler_state")
        if saved_st is not None and hasattr(self.state, "sampler_state"):
            if not isinstance(saved_st, dict):
                raise TypeError(
                    f"Expected dict for NES sampler_state, got {type(saved_st).__name__}"
                )
            # Legacy v1 checkpoints omitted 'kind'; migrate bare dicts explicitly as TupleSamplerState.
            kind = str(saved_st.get("kind", "TupleSamplerState"))
            if kind == "TupleSamplerState":
                cfg = saved_st["configurations"]
                if not isinstance(cfg, torch.Tensor) or cfg.ndim != 3:
                    raise ValueError(
                        f"TupleSamplerState configurations must be 3D [C, K, L], got {getattr(cfg, 'shape', None)}"
                    )
                n_sites = len(self.H.space.dims)
                if cfg.shape[1] != self.spec.n_roots or cfg.shape[2] != n_sites:
                    raise ValueError(
                        f"TupleSamplerState shape {tuple(cfg.shape)} incompatible with "
                        f"(n_roots={self.spec.n_roots}, n_sites={n_sites})"
                    )
                rebuilt = TupleSamplerState(
                    configurations=cfg.to(device=self.device, dtype=torch.int64).clone(),
                    sweeps=int(saved_st.get("sweeps", 0)),
                    accepted=int(saved_st.get("accepted", 0)),
                    attempts=int(saved_st.get("attempts", 0)),
                    guide_identity=saved_st.get("guide_identity"),
                    needs_burn_in=bool(saved_st.get("needs_burn_in", False)),
                )
                self.state.sampler_state = rebuilt
            elif kind == "MeasureSamplerState":
                cfg = saved_st["configurations"]
                rebuilt_m = MeasureSamplerState(
                    configurations=cfg.to(device=self.device, dtype=torch.int64).clone(),
                    sweeps=int(saved_st.get("sweeps", 0)),
                    accepted=int(saved_st.get("accepted", 0)),
                    attempts=int(saved_st.get("attempts", 0)),
                    guide_identity=saved_st.get("guide_identity"),
                    needs_burn_in=bool(saved_st.get("needs_burn_in", False)),
                )
                self.state.sampler_state = rebuilt_m
            else:
                raise ValueError(f"Unsupported NES sampler_state kind: {kind!r}")

        for attr, st_bytes in (ckpt.get("rng_states") or {}).items():
            g = getattr(self.state, attr, None)
            if isinstance(g, torch.Generator) and st_bytes is not None:
                g.set_state(st_bytes.to(dtype=torch.uint8, device="cpu"))

        if ckpt.get("torch_cpu_rng") is not None:
            torch.set_rng_state(ckpt["torch_cpu_rng"].to(dtype=torch.uint8, device="cpu"))
        if self.device.type == "cuda" and ckpt.get("torch_cuda_rng") is not None:
            torch.cuda.set_rng_state(
                ckpt["torch_cuda_rng"].to(dtype=torch.uint8, device="cpu"), device=self.device
            )
        return ckpt


def run_nes_segment(
    runner: Phase3NESRunner,
    *,
    out_dir: Path,
    total_attempts: int = 4000,
    save_attempts: Sequence[int] = (0, 100, 250, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000),
    max_segment_attempts: int | None = None,
    checkpoint_every: int = 200,
    max_consecutive_exceptions: int = 10,
) -> dict[str, Any]:
    """Run (or resume) a native NES trajectory up to ``total_attempts`` (max_wall_s=0)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    steps_path = out_dir / "steps.jsonl"
    latest_ckpt = out_dir / "latest_checkpoint.pt"
    save_set = set(int(v) for v in save_attempts)

    if latest_ckpt.exists() and runner.attempt == 0:
        runner.load_checkpoint(latest_ckpt)

    if runner.attempt == 0 and 0 in save_set:
        snap0 = out_dir / "snapshot_0000.pt"
        if not snap0.exists():
            runner.save_checkpoint(snap0)

    target_attempt = int(total_attempts)
    if max_segment_attempts is not None:
        target_attempt = min(target_attempt, runner.attempt + int(max_segment_attempts))

    seg_t0 = perf_counter()
    train_s = 0.0
    io_s = 0.0
    aborted = False

    with steps_path.open("a", encoding="utf-8") as fh:
        while runner.attempt < target_attempt:
            rec = runner.step()
            train_s += float(rec.get("seconds", 0.0))
            fh.write(json.dumps(rec) + "\n")
            fh.flush()

            if runner.attempt in save_set:
                ti0 = perf_counter()
                runner.save_checkpoint(out_dir / f"snapshot_{runner.attempt:04d}.pt")
                io_s += perf_counter() - ti0

            if checkpoint_every > 0 and (
                runner.attempt % checkpoint_every == 0 or runner.attempt == target_attempt
            ):
                ti0 = perf_counter()
                runner.save_checkpoint(latest_ckpt)
                io_s += perf_counter() - ti0

            if runner.consecutive_exceptions >= int(max_consecutive_exceptions):
                aborted = True
                break

    if runner.attempt == int(total_attempts) or aborted:
        ti0 = perf_counter()
        runner.save_checkpoint(out_dir / "final_checkpoint.pt")
        runner.save_checkpoint(latest_ckpt)
        io_s += perf_counter() - ti0

    summary = {
        "schema": "nwo.phase3.nes_train_segment.v1",
        "case_id": runner.spec.case_id,
        "arm": "nes",
        "seed": runner.seed,
        "attempt": runner.attempt,
        "total_attempts": int(total_attempts),
        "complete": bool(runner.attempt >= int(total_attempts)),
        "aborted": aborted,
        "accepted_steps": runner.accepted_steps,
        "rejected_steps": runner.rejected_steps,
        "exception_steps": runner.exception_steps,
        "model_digest": model_parameter_digest(runner.family),
        "segment_timings_s": {
            "train_s": train_s,
            "io_s": io_s,
            "wall_s": perf_counter() - seg_t0,
        },
    }
    atomic_write_json(out_dir / "train_state.json", summary)
    return summary
