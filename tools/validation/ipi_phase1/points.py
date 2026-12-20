"""CPU-only training of frozen probes. Never imported by official training or scoring."""

import os
import sys
from pathlib import Path

from common import dev_case, json_line, save, write_theta

from nqs_torch.driver import IPIPolicy


def build(suite, seed):
    out = Path(os.environ["IPI_RUN"]) / "frozen" / f"{suite}-{seed}"
    out.mkdir()
    support, settings, driver = dev_case(suite, seed, second=False)
    job = os.environ["SLURM_JOB_ID"]

    def freeze(name, model, r, lam):
        identity = write_theta(out / (name + ".npy"), model)
        meta = dict(
            suite=suite,
            seed=seed,
            job=job,
            attempt=r["attempt"],
            accepted=r["accepted"],
            lam=lam,
            coordinate=r["coordinate"],
            sha256=identity,
            preparation=support.metadata,
        )
        save(out / (name + ".json"), meta)
        print(name, meta, flush=True)

    with (out / "steps.jsonl").open("x") as stream:

        def callback(r, model):
            stream.write(json_line(r) + "\n")
            stream.flush()
            if r["event"] == "segment_start" and r["attempt"] == 0:
                freeze("start", model, r, r["lam"])
            if r["event"] == "segment_end":
                freeze({0.25: "first", 0.5: "mid", 0.75: "late"}[r["lam"]], model, r, r["lam"])
            if r["event"] == "step" and r["attempt"] == 128:
                freeze("final", model, r, r["lam"])

        result = driver.transport(
            path=support.path,
            target=support.target,
            policy=IPIPolicy(controlled=False),
            callback=callback,
            max_attempts=128,
            max_seconds=5400,
            checkpoint=out / "state.chk",
        )
    save(
        out / "stopped.json",
        dict(
            scope="CPU diagnostic snapshots only",
            attempts=result.attempts,
            accepted=result.accepted,
            costs=result.costs,
            reason=result.reason,
            elapsed=result.elapsed,
        ),
    )
    assert result.attempts == 128


if __name__ == "__main__":
    build(sys.argv[1], int(sys.argv[2]))
