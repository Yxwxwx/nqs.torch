"""One frozen physical trial per method with matched row calls and fixed time."""

import argparse
import json
import os
import resource
from pathlib import Path

import torch

from nqs_torch.estimator._product_forms import joint_forms, paired_forms, pool_forms
from nqs_torch.estimator._product_guard import observe
from nqs_torch.gradient._product_fit import retract
from nqs_torch.sampler.vibronic import stencil_guide

from .step import make, sync


class Counter:
    def __init__(self, fn):
        self.fn = fn
        self.calls = 0
        self.rows = 0

    def __call__(self, x):
        self.calls += 1
        self.rows += len(x)
        return self.fn(x)


@torch.no_grad()
def run(args):
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "work.json").open("x") as f:
        json.dump(vars(args), f, default=str)
    start = sync(args.device)
    driver = make(("ppp", args.n, 3, "opt0"), args)
    model = driver.state.model.state_view(0)
    chart = model.chart()
    panels = driver.state.sampling
    panels.vibration = stencil_guide(model.vibration.products, reflect=True, pair=True)
    tau = 1 / 32

    def once(method, rep, budget=None):
        model.theta.zero_()
        panels.cursor = rep * 10000
        if args.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = sync(args.device)
        e = Counter(chart.left)
        v = Counter(chart.right)
        steps = 0
        s = k = None
        while True:
            d, y = panels.pools()
            a, b = method(driver.H, e, v, chart.mix, d, y, tau)
            if s is None or k is None:
                s, k = a, b
            else:
                s.add_(a)
                k.add_(b)
            steps += 1
            t1 = sync(args.device)
            if budget is None or t1 - t0 >= budget:
                break
        assert driver.preconditioner is not None
        step = driver.preconditioner.solve_moments(s / steps, k / steps)
        t2 = sync(args.device)
        # The scoring streams are disjoint from all training streams.
        if panels.cursor >= rep * 10000 + 5000:
            raise RuntimeError("exhausted reserved substream")
        panels.cursor = rep * 10000 + 5000
        err, dist = retract(model, chart, step.target(), panels.joint(), panels.joint())
        t3 = sync(args.device)
        approval = observe(driver.H, model, tau, panels)
        t4 = sync(args.device)
        record = dict(
            job=os.getenv("SLURM_JOB_ID"),
            arm=method.__name__,
            rep=rep,
            budget=budget,
            panels=steps,
            calls=e.calls,
            electrons=e.rows,
            vibrations=v.rows,
            rows=args.count,
            moments_s=t1 - t0,
            solve_s=t2 - t1,
            fit_s=t3 - t2,
            approval_s=t4 - t3,
            total_s=t4 - t0,
            fit=err,
            distance=dist,
            skew=float(step.skew),
            defect=float(step.defect),
            approval=approval,
            rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        if args.device == "cuda":
            record.update(
                allocated=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved(),
                free=torch.cuda.mem_get_info()[0],
            )
        if rep == 0 and method is paired_forms:
            x = torch.cat((d[0], y[0]), 1)
            ref = joint_forms(driver.H, chart, x, d[1] + y[1], tau)
            torch.testing.assert_close(ref, (s, k), atol=1.0e-9, rtol=1.0e-10)
            record["row_error"] = max(
                float((a - b).abs().max()) for a, b in zip(ref, (s, k), strict=True)
            )
        print(json.dumps(record, allow_nan=False), flush=True)
        with (args.out / "forms.jsonl").open("a") as stream:
            print(json.dumps(record, allow_nan=False), file=stream)
        return record

    print("initialization", sync(args.device) - start, flush=True)
    # Retain cold trials separately; counterbalance the warm comparisons.
    methods = (paired_forms, pool_forms)
    for rep in range(2 * args.repeats + 1):
        fixed_calls = rep <= args.repeats
        results = [
            once(m, rep, None if fixed_calls else args.seconds)
            for m in methods[:: (-1 if rep % 2 else 1)]
        ]
        if fixed_calls:
            assert len({(r["calls"], r["electrons"], r["vibrations"]) for r in results}) == 1


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--n", type=int, default=18)
    p.add_argument("--m", type=int, default=12)
    p.add_argument("--count", type=int, default=2048)
    p.add_argument("--seconds", type=float, default=2.0)
    p.add_argument("--repeats", type=int, default=4)
    p.add_argument("--seed", type=int, default=104117)
    p.set_defaults(response=True)
    run(p.parse_args())
