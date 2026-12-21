"""Blind paired replay of the first accepted trial against its exact sparse anchor."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import torch
from scipy.stats import t

from nqs_torch.driver._ipi_path import stream_key
from nqs_torch.driver._ipi_trial import physical_frame
from tools.validation.ipi_phase1.common import fingerprint, save

from .endpoint import evaluate, pilot, realized, restore


def frames(pairs):
    f, g = (torch.cat(z, dim=1) / len(pairs) ** 0.5 for z in zip(*pairs, strict=True))
    fit = physical_frame(f[0], f[1], 0.0)
    test = physical_frame(g[0], g[1], 0.0)

    def outside(x, q):
        return ((x[1] @ q.rotation) - (x[0] @ q.rotation) * q.energies).abs().square().sum(1)

    return torch.cat((outside(g, fit), outside(f, test))) * 0.5


def delta(before, after):
    old = frames(before)
    new = frames(after)
    return torch.stack((old.sum(), new.sum(), (new - old).sum(), (new - old).abs().max()))


def audit(rows, old, new, lam):
    def panels(raw):
        x, hx, diag = raw
        return realized(rows[0], rows[1], torch.stack([x, lam * hx + (1 - lam) * diag]))

    a, b = panels(old), panels(new)
    n = len(a)
    estimate = delta(a, b)
    leave = torch.stack([delta(a[:i] + a[i + 1 :], b[:i] + b[i + 1 :]) for i in range(n)])
    err = ((n - 1) * (leave - leave.mean(0)).square().mean(0)).sqrt()
    half = err * float(t.ppf(1 - 0.025 / 4, n - 1))
    return dict(
        lam=lam,
        before=estimate[0],
        after=estimate[1],
        change=estimate[2],
        max_absolute_row_change=estimate[3],
        se=err[2],
        lower=estimate[2] - half[2],
        upper=estimate[2] + half[2],
    )


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("inputs", type=Path)
    cli.add_argument("folders", nargs="+", type=Path)
    cli.add_argument("--out", type=Path, default=Path("out"))
    args = cli.parse_args()
    for folder in args.folders:
        start = perf_counter()
        root = args.out / os.environ["SLURM_JOB_ID"] / folder.name
        root.mkdir(parents=True, exist_ok=False)
        s, model, _, _, _ = restore(args.inputs, folder / "anchor.pt", "cuda")
        seal = json.loads((folder / "sealed.json").read_text())
        for file in ("events.jsonl", "trial.pt"):
            if fingerprint(folder / file) != seal["files"][file]:
                raise ValueError("broken replay seal")
        with (folder / "events.jsonl").open() as f:
            first = next(
                x for x in map(json.loads, f) if x["event"] == "step" and x["outcome"] == "accepted"
            )
        trial = torch.load(folder / "trial.pt", map_location="cpu", weights_only=True)
        if trial["attempt"] != first["attempt"] or trial["coordinate"] != 0:
            raise ValueError("expected first provisional update")
        model.load_state_dict(trial["model"])
        lam = first["lam"]
        h = s.path.final
        index = h.space.index
        states, v, loc, _ = s.path._source(s.core, s.coefficients)
        q = v.new_zeros(v.shape)
        q[loc] = s.coefficients
        d = s.path.diagonal(states)[:, None] * q
        keys, order = index.rank(states).sort()
        ref = physical_frame(q, d + lam * v, 0.0)
        meta = dict(
            attempt=first["attempt"],
            lam=lam,
            exact_anchor_square=ref.norm.square(),
            c_before=first["c_before"]["norm"],
            c_after=first["confirmation"]["norm"],
            source=seal["files"]["trial.pt"],
            panel_pairs=8,
            external_draws=64,
        )
        for j in range(2):
            key = stream_key(84281, "first-move/" + meta["source"], j)
            table, work = pilot(h, model, s.core.cuda(), stream_key(key, "pilot", 0), 64)
            samples = [
                table.indices(len(table.core) + 64, stream_key(key, "validation", i))
                for i in range(16)
            ]
            ids = torch.cat([x[0] for x in samples]).unique()
            x = index.unrank(ids)
            pos = torch.searchsorted(keys, ids).clamp_max(len(keys) - 1)
            old = torch.stack((q, d + v, d))[:, order[pos]]
            old[:, ids != keys[pos]] = 0
            raw, c, cost = evaluate(h, model, x.cuda())
            new = torch.stack((raw[0], raw[1] + c * raw[0], s.path.diagonal(x)[:, None] * raw[0]))
            torch.save(dict(samples=samples, ids=ids, old=old, new=new), root / f"rows-{j}.pt")
            report = dict(
                **meta,
                replicate=j,
                key=key,
                work={**work, **cost},
                trial=audit((samples, ids), old, new, lam),
                h1=audit((samples, ids), old, new, 1.0),
                elapsed=perf_counter() - start,
            )
            save(root / f"move-{j}.json", report)
            print(folder, j, report["trial"], flush=True)


if __name__ == "__main__":
    main()
