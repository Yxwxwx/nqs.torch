"""Check disjoint and empty factor shards against an explicit sampled Cartesian grid."""

import json
import os
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist

from nqs_torch.estimator._product_forms import joint_forms, pool_forms

from .step import make


def main():
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    device = "cuda" if use_cuda else "cpu"
    dist.init_process_group(
        "nccl" if use_cuda else "gloo",
        device_id=torch.device("cuda", torch.cuda.current_device()) if use_cuda else None,
    )
    try:
        rank = dist.get_rank()
        assert dist.get_world_size() == 2
        driver = make(
            ("ppp", 6, 3, "opt0"), SimpleNamespace(device=device, m=7, seed=17191, count=15)
        )
        model = driver.state.model.state_view(0)
        with torch.no_grad():
            model.theta.fill_(0.01)
        chart = model.chart()
        (d, p), (y, q) = driver.state.sampling.pools()
        d[-1], p[-1] = d[0], p[0]
        y[1], y[-1] = y[0], y[0]
        q[1], q[-1] = q[0] - 0.25, q[0] - 0.5
        x = torch.cat((d.repeat_interleave(len(y), 0), y.repeat(len(d), 1)), 1)
        logp = (p[:, None] + q).flatten()
        ref = joint_forms(driver.H, chart, x, logp, 0.412, chunk=27)
        world = dist.group.WORLD
        for a, b, c in [(7, 11, 149), (0, len(y), 0), (len(d), 0, len(x))]:
            i, j, k = [slice(v, None) if rank else slice(v) for v in [a, b, c]]
            dist.barrier()
            if use_cuda:
                torch.cuda.synchronize()
            tick = time.perf_counter()
            pools = pool_forms(
                driver.H,
                chart.left,
                chart.right,
                chart.mix,
                (d[i], p[i]),
                (y[j], q[j]),
                0.412,
                group=world,
            )
            full = joint_forms(driver.H, chart, x[k], logp[k], 0.412, chunk=17, group=world)
            if use_cuda:
                torch.cuda.synchronize()
            seconds = p.new_tensor(time.perf_counter() - tick)
            dist.all_reduce(seconds, op=dist.ReduceOp.MAX)
            worst = max(
                float((v - u).abs().max())
                for trial in (pools, full)
                for v, u in zip(trial, ref, strict=True)
            )
            torch.testing.assert_close(pools, ref, atol=1e-10, rtol=1e-11)
            torch.testing.assert_close(full, ref, atol=1e-10, rtol=1e-11)
            if rank == 0:
                print(
                    json.dumps(
                        dict(
                            shards=[a, b, c],
                            worst=worst,
                            seconds=float(seconds),
                            backend=dist.get_backend(),
                        )
                    ),
                    flush=True,
                )
        broken = logp.clone()
        if rank:
            broken[0] = float("-inf")
        try:
            joint_forms(driver.H, chart, x, broken, 0.412, group=world)
        except ValueError as exc:
            assert "invalid density" in str(exc)
        else:
            raise AssertionError("invalid remote density accepted")
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
