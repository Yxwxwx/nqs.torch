"""Frozen initial states, independent A/B/C draws and held-out full-sum replays."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

from .model import Vibronic
from .path import Panel
from .path import Path as PhysicalPath
from .run import sha, snapshot, write
from .step import direction, measure, normed, sync
from .transport import Settings, Transport


@torch.no_grad()
def calibrate(target, out, device):
    out.mkdir(parents=True)
    path = PhysicalPath(target)
    net = Vibronic(path, 12031).to(device)
    p = net.parameters_flat()
    snapshot(out / "init.pt", net.state_dict())
    for h in (0.125, 0.0625):
        for repeat in range(16):
            t = sync(p)
            stream = 150000 + repeat

            def log(event, **kwargs):
                with (out / "events.jsonl").open("a") as f:
                    print(json.dumps(dict(event=event, stream=stream, h=h, **kwargs)), file=f)

            engine = Transport(path, net, Settings(draws=8192), stream, log, lambda: None)
            net.install(p)
            trial = engine.screen(p, 0.0, h)
            candidate, e, rho = trial if trial is not None else (p, path.e0, None)
            evidence = engine.confirm(p, candidate, h, e)
            ok = trial is not None and evidence["ok"]
            count = engine.cost.copy()
            seconds = sync(p) - t
            # Recover the frozen mathematical parameter update with the same A.
            net.install(p)
            panel = Panel(
                path, *path.draw(8192, np.random.default_rng([stream, 0, 0])), device
            ).connect(h)
            result = direction(net, panel, mc=True)
            data = dict(
                repeat=repeat,
                stream=stream,
                h=h,
                ok=bool(ok),
                before=path.e0,
                screen=rho,
                estimate=evidence["mean"],
                upper=evidence["upper"],
                seconds=seconds,
                cost=count,
                rerun_cost=result.info,
                candidate=candidate,
                d=result.direct,
            )
            snapshot(out / f"trial-{h}-{repeat:02}.pt", data)
            print(target, h, repeat, rho, ok, seconds, flush=True)
    write(out / "seal.json", {f.name: sha(f) for f in out.iterdir() if f.is_file()})


@torch.no_grad()
def rescore(target, out, device):
    sealed = json.loads((out / "seal.json").read_text())
    assert all(sha(out / name) == digest for name, digest in sealed.items())
    path = PhysicalPath(target)
    net = Vibronic(path, 12031).to(device)
    net.load_state_dict(torch.load(out / "init.pt", map_location=device, weights_only=True))
    p = net.parameters_flat()
    for h in (0.125, 0.0625):
        net.install(p)
        panel = Panel.exact(path, device).connect(h)
        ref = direction(net, panel)
        x, j, basis = net.evaluate(panel.union, True)
        assert j is not None and basis is not None
        w = panel.weight.sqrt()
        q = normed(x * w)
        j.mul_((w / (x * w).norm())[:, None])
        j.addr_(q, q @ j, alpha=-1)
        for trial in sorted(out.glob(f"trial-{h}-*.pt")):
            # v01 serialized the uncoupled energy as a NumPy float64.
            with torch.serialization.safe_globals(
                [import_module("numpy._core.multiarray").scalar, np.dtype, np.dtypes.Float64DType]
            ):
                data = torch.load(trial, map_location=device, weights_only=True)
            d = data.pop("d")
            net.install(data.pop("candidate"))
            n = len(basis)
            velocity = j @ torch.cat((basis.T @ d[:n], d[n:]))
            after, _, _, rho = measure(net, panel)
            good = bool(rho <= 0.004 and (after @ q).square() >= 0.90)
            data.update(
                truth=rho,
                delta2=data["estimate"] - rho * rho,
                velocity_error=float((velocity - ref.v).norm() / ref.v.norm()),
                finite_error=float((after - normed(q + ref.v)).norm()),
                good=good,
                false_accept=data["ok"] and not good,
                miss=good and not data["ok"],
            )
            print(json.dumps(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("target")
    parser.add_argument("out", type=Path)
    parser.add_argument("--judge", action="store_true")
    args = parser.parse_args()
    (rescore if args.judge else calibrate)(args.target, args.out, "cuda")
