"""Paired short continuations of an unchanged late diagnostic snapshot."""

import json
import math
import os
import sys
from pathlib import Path
from time import perf_counter

import torch
from common import dev_case, restore_theta, save

from nqs_torch.driver._ipi_path import stream_key
from nqs_torch.driver._ipi_trial import PhysicalPanel, RejectedStep, Trial
from nqs_torch.optimizer import IPISolver


def run(suite, seed):
    folder = Path(os.environ["IPI_RUN"]) / "frozen" / f"{suite}-{seed}"
    point = json.loads((folder / "late.json").read_text())
    support, _, base = dev_case(suite, seed, second=False)
    sampler = base.state.sampling
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Historical segment_end was emitted before updating the path coordinate.
    # Reconstruct the last physical commit, including runs still at the anchor.
    history = [json.loads(line) for line in (folder / "steps.jsonl").read_text().splitlines()]
    commits = [
        e for e in history if e["attempt"] <= point["attempt"] and e.get("outcome") == "accepted"
    ]
    if len(commits) != point["accepted"]:
        raise ValueError("incomplete frozen history")
    lam = commits[-1]["lam"] if commits else 0.0
    point["committed_lam"] = lam
    width = 1 / (8 if suite == "DI" else 4)
    end_h = support.path(lam + width)

    def now():
        if device == "cuda":
            torch.cuda.synchronize()
        return perf_counter()

    def run_arm(parts, cosine, predict) -> dict:
        assert isinstance(base.preconditioner, IPISolver)
        d = support.driver(
            sampler, seed=seed, device=device, floor=0.02, rcond=base.preconditioner.rcond
        )
        state = d.state
        model = state.model
        restore_theta(model, folder / "late.npy")

        def draw(name, i):
            return sampler.draw(state.space, stream_key(seed, "short/" + name, i), device=device)

        def hold():
            return [PhysicalPanel(end_h, state, draw("hold", i))(model) for i in range(8)]

        pre = hold()
        attempts = []
        t = now()
        for j in range(parts):
            target = lam + (j + 1) * width / parts
            h = support.path(target)
            d.H = h
            n = 8 // parts
            first = PhysicalPanel(h, state, draw("shift", j))(model)
            shift = float(first.energies[0]) if predict else "ritz"
            for i in range(n):
                k = j * n + i
                a = draw("A", k)
                b = PhysicalPanel(h, state, draw("B", k))
                rate = 0.1 + 0.9 * math.cos(math.pi * i / (2 * (n - 1))) ** 2 if cosine else 1.0
                trial = Trial(shift=shift, panel=b, multiplier=rate)
                d.objective = trial
                state.set_fixed_batch(a)
                try:
                    d.step()
                    reason = "accepted"
                except RejectedStep as exc:
                    reason = str(exc)
                state.set_fixed_batch(None)
                attempts.append(
                    dict(
                        k=k,
                        lam=target,
                        shift=shift,
                        rate=rate,
                        reason=reason,
                        trials=trial.log["trials"],
                        kets=trial.log["design"]["kets"],
                        check=b.cost(),
                    )
                )
        duration = now() - t
        post = hold()
        ratios = [float(y.norm / x.norm) for x, y in zip(pre, post, strict=True)]
        retained = [x.retained(y) for x, y in zip(pre, post, strict=True)]
        return dict(
            parts=parts,
            cosine=cosine,
            predict=predict,
            seconds=duration,
            attempts=attempts,
            validation_seconds=now() - t - duration,
            ratios=ratios,
            retained=retained,
            accepted=d.iteration,
        )

    result = [
        run_arm(parts, cosine, shift)
        for parts in (1, 2)
        for cosine in (False, True)
        for shift in ((False, True) if suite == "DI" else (False,))
    ]
    for row in result:
        print(
            suite,
            seed,
            row["parts"],
            row["cosine"],
            row["predict"],
            row["accepted"],
            min(row["retained"]),
            sum(row["ratios"]) / 8,
            row["seconds"],
            flush=True,
        )
    save(
        folder / f"committed-grid-{os.environ['SLURM_JOB_ID']}.json",
        dict(origin=point, device=device, runs=result),
    )


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
