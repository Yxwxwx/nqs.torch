"""Independent post-seal H(1) evaluation. No training sampler state or reference labels."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import torch

from nqs_torch.checkpoint import load_model_state
from nqs_torch.driver._ipi_path import stream_key
from nqs_torch.estimator import SpinSquaredOperator
from nqs_torch.gradient._grassmann import whiten
from nqs_torch.hamiltonian._local_rows import split_constant
from nqs_torch.local_energy._one_hop import OneHop
from nqs_torch.sampler._edge_panel import EdgePanel
from nqs_torch.sampler.rules import UniformExcitationRule
from tools.nes_sa_nnbf import build_states
from tools.validation.ipi_phase1.common import fingerprint, save

from .assessment import summarize
from .problem import build, prepare


def restore(directory, file, device):
    folder = file.parent
    header = json.loads((folder / "header.json").read_text())
    spec = header["spec"]
    case = spec["case"]
    s, original = prepare(directory, case)
    if spec["npz_sha256"] != original["npz_sha256"]:
        raise ValueError("endpoint input mismatch")
    sha = fingerprint(file)
    if file.suffix == ".chk":
        step = int(file.stem.split("-")[-1])
        mark = json.loads((folder / f"commit-{step}.json").read_text())
        if mark["sha"] != sha or mark["step"] != step:
            raise ValueError("uncommitted milestone")
        state = load_model_state(file)
        coord = 1.0
    else:
        seal = json.loads((folder / "sealed.json").read_text())
        saved = torch.load(file, map_location="cpu", weights_only=True)
        if "args" in header:
            if seal["files"][file.name] != sha or not file.stem.startswith(
                ("terminal", "commit-", "anchor")
            ):
                raise ValueError("unsealed physical frame")
            coord = saved["coordinate"]
        else:
            if saved["elapsed"] > seal["budget"] or saved["step"] > seal["step"]:
                raise ValueError("over budget")
            if "files" in seal and seal["files"][file.name] != sha:
                raise ValueError("broken seal")
            coord = 1.0
        state = saved["model"]
    if "args" in header:
        a = header["args"]
        model = build(s, spec, a["seed"], a["n"], device, a["guard"]).state.model
    else:
        model = build_states(s.path.space, header["cfg"], spec, device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return s, model, spec, coord, sha


def amplitude(model, x):
    return torch.cat([model.amplitude(z) for z in x.split(4096)])


def pilot(h, model, start, seed, limit):
    """Find support by blind ascent. Freeze the proposal before drawing either fold."""
    index = h.space.index
    device = start.device
    rng = torch.Generator(device=device).manual_seed(seed)
    ids = torch.randint(index.dimension, (512,), device=device, generator=rng)
    x = torch.cat((start, index.unrank(ids)))
    f = amplitude(model, x)
    heads = torch.arange(len(x), device=device) % f.shape[1]
    order = torch.arange(len(x), device=device)
    history = [index.rank(x)]
    moves = [UniformExcitationRule(include_doubles=i) for i in (False, True)]
    for i in range(96):
        trial, _ = moves[i % 2](h.space, x, generator=rng)
        g = amplitude(model, trial)
        keep = g[order, heads].abs() > f[order, heads].abs()
        x = torch.where(keep[:, None], trial, x)
        f = torch.where(keep[:, None], g, f)
        history.append(index.rank(x))
    ids = torch.cat(history).unique()
    work = 97 * len(x)
    expansion = 0
    for n in (16, limit):
        rows = index.unrank(ids)
        psi = amplitude(model, rows)
        work += len(rows)
        q = psi @ whiten(psi, rtol=1e-8)[0]
        mass = q.abs().square().sum(1)
        chosen = mass.argsort(descending=True)[:n]
        parents = rows[chosen]
        if n != limit:
            _, _, neighbors, _ = h.connections(parents)
            expansion += len(neighbors)
            ids = torch.cat((ids, index.rank(neighbors))).unique()
    core = index.rank(parents)
    frame = psi[chosen] @ whiten(psi[chosen], rtol=1e-8)[0]
    panel = EdgePanel.build(h, parents, frame, core.cpu())
    mass[chosen] = 0
    mass = mass.double().cpu()
    if mass.sum() > 0:
        active = mass > 0
        keys, inv = torch.cat((panel.keys, ids.cpu()[active])).unique(return_inverse=True)
        weights = torch.cat((panel.mass, mass[active] / mass.sum()))
        panel.keys = keys
        panel.mass = weights.new_zeros(len(keys)).index_add_(0, inv, weights) / weights.sum()
    return panel, dict(pilot_rows=work, pilot_edges=panel.edges + expansion, table=len(panel.keys))


def action(operator, model, x):
    w = torch.ones(len(x), device=x.device, dtype=torch.float64)
    op = OneHop.build(operator, x, w)
    a, b = op.apply(amplitude(model, op.states))
    return a, -b, len(op.states), len(op.values)


def evaluate(h, model, x):
    op, c = split_constant(h)
    spin = SpinSquaredOperator(h.space)
    pieces = []
    kets = edges = spin_rows = 0
    for rows in x.split(32):
        psi, hx, n, m = action(op, model, rows)
        _, sx, u, _ = action(spin, model, rows)
        kets += n
        edges += m
        spin_rows += u
        pieces.append(torch.stack((psi, hx, sx)).cpu())
    return (
        torch.cat(pieces, dim=1),
        c,
        dict(kets=kets, edges=edges, spin_rows=spin_rows, centers=len(x)),
    )


def realized(samples, ids, raw):
    folds = []
    for ranks, weights, _ in samples:
        folds.append(raw[:, torch.searchsorted(ids, ranks)] * weights.sqrt()[None, :, None])
    return list(zip(folds[::2], folds[1::2], strict=True))


def tails(pairs, core, constant):
    from nqs_torch.driver._ipi_trial import physical_frame

    rows = torch.cat([z for pair in pairs for z in pair], dim=1)
    frame = physical_frame(rows[0], rows[1], constant)
    q = rows[0] @ frame.rotation
    hq = rows[1] @ frame.rotation
    residual = hq - q * (frame.energies - constant)
    torch.testing.assert_close(residual.norm(dim=0), frame.residuals)
    mask = torch.cat([torch.arange(z.shape[1]) >= core for pair in pairs for z in pair])
    result = {}
    for label, data in [("mass", q), ("residual", residual)]:
        all_mass = data.abs().square().sum(0)
        weights = data[mask].abs().square()
        total = weights.sum(0)
        result[label] = dict(
            fraction=total / all_mass.clamp_min(1e-300),
            max_share=weights.amax(0) / total.clamp_min(1e-300),
            effective_rows=total.square() / weights.square().sum(0).clamp_min(1e-300),
        )
    return result


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("inputs", type=Path)
    cli.add_argument("frames", nargs="+", type=Path)
    cli.add_argument("--out", type=Path, default=Path("out"))
    cli.add_argument("--seed", default=74119, type=int)
    cli.add_argument("--pairs", default=8, type=int)
    cli.add_argument("--draws", default=64, type=int)
    cli.add_argument("--core", default=64, type=int)
    cli.add_argument("--device", default="cuda")
    args = cli.parse_args()
    device = torch.device(args.device)
    for file in args.frames:
        root = args.out / os.environ["SLURM_JOB_ID"] / file.parent.name / file.stem
        root.mkdir(parents=True, exist_ok=False)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        s, model, spec, coord, sha = restore(args.inputs, file, device)
        h = s.path.final
        meta = dict(
            source=file,
            sha256=sha,
            input_sha=spec["npz_sha256"],
            coordinate=coord,
            options=vars(args),
            physical_candidate=coord == 1,
            identity="unresolved",
            job=os.environ["SLURM_JOB_ID"],
        )
        save(root / "source.json", meta)
        spin = spec["two_s"] / 2
        for repeat in range(2):
            tic = perf_counter()
            key = stream_key(args.seed, "F/" + sha, repeat)
            panel, counts = pilot(
                h, model, s.core.to(device), stream_key(key, "pilot", 0), args.core
            )
            work: dict[str, float] = dict(counts)
            samples = [
                panel.indices(len(panel.core) + args.draws, stream_key(key, "draw", i))
                for i in range(2 * args.pairs)
            ]
            ids = torch.cat([sample[0] for sample in samples]).unique()
            work["proposal_seconds"] = perf_counter() - tic
            raw, c, cost = evaluate(h, model, h.space.index.unrank(ids.to(device)))
            work.update(cost)
            work["action_seconds"] = perf_counter() - tic - work["proposal_seconds"]
            torch.save(
                dict(
                    ids=ids,
                    raw=raw,
                    constant=c,
                    samples=samples,
                    core=panel.core,
                    keys=panel.keys,
                    mass=panel.mass,
                    eta=panel.eta,
                    dimension=panel.dimension,
                ),
                root / f"F-{repeat}.pt",
            )
            pairs = realized(samples, ids, raw)
            try:
                report = summarize(pairs, c, spin * (spin + 1))
                report["tails"] = tails(pairs, len(panel.core), c)
                report["status"] = "diagnostic_only" if coord < 1 else "candidate"
            except ArithmeticError as exc:
                report = dict(status="unresolved", reason=str(exc))
            report = dict(report, work=work, seconds=perf_counter() - tic, repeat=repeat, key=key)
            save(root / f"F-{repeat}.json", report)
            print(file, repeat, report["status"], work, flush=True)
        meta.update(
            elapsed=perf_counter() - start,
            peak=torch.cuda.max_memory_allocated() if device.type == "cuda" else 0,
        )
        save(root / "complete.json", meta)


if __name__ == "__main__":
    main()
