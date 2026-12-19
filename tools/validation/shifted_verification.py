"""Isolated adjudication of sealed Phase XI candidates. No training imports reference data."""

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import shifted_campaign as train
import torch
from _st_endpoint import restricted_overlap_bound
from torch import nn

from nqs_torch.checkpoint import load_model_state
from nqs_torch.estimator import SpinSquaredOperator
from nqs_torch.local_energy._one_hop import OneHop
from nqs_torch.sampler.rules import CompositeRule, UniformExcitationRule
from tools.nes_sa_nnbf import balanced_component_weights, build_states


def read(path):
    return json.loads(path.read_text())


def check_files(inputs, source, i):
    cfg = read(source / "config.json")
    case = cfg["case"]
    lock = read(inputs / (case + ".lock.json"))
    seal = read(source / f"seal-{i}.json")
    ck = source / f"state-{i}.chk"
    if (
        seal["step"] != i
        or train.sha(ck) != seal["checkpoint_sha"]
        or any(lock[k] != cfg[k] for k in ("integral_sha", "sector_sha", "orbital_order_sha"))
    ):
        raise ValueError("invalid physics or checkpoint identity")
    return cfg, seal, ck


class ResponseColumn(nn.Module):
    def __init__(self, real, imag):
        super().__init__()
        self.real = real
        self.imag = imag

    def forward(self, x):
        return torch.complex(self.real.amplitude(x), self.imag.amplitude(x)).log()


class Readout(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.states = [
            ResponseColumn(x, y) for x, y in zip(net.real.states, net.imag.states, strict=True)
        ]
        self.n_states = len(self.states)

    def forward(self, x):
        return self.net(x).log()

    def amplitude(self, x):
        return self.net(x)


def restore(inputs, source, i, device):
    cfg, seal, ck = check_files(inputs, source, i)
    a = argparse.Namespace(**cfg, inputs=inputs)
    h, spec, recipe = train.inputs(a)

    def make(offset):
        return train.family(
            h, 16 * a.seed + offset, a.width, a.heads, sets=a.sets, device=device, execution="auto"
        )

    if a.arm == train.B:
        net = train.ComplexResponse(make(0), make(8))
        net.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True)["response"])
        model = Readout(net)
    else:
        model = build_states(h.space, recipe, spec, torch.device(device)) if recipe else make(0)
        model.load_state_dict(load_model_state(ck))
    if train.param_sha(model) != seal["parameter_sha"]:
        raise ValueError("endpoint parameter replay failed")
    return h, model.eval(), cfg, seal


@torch.no_grad()
def ceiling(h, model, case, refs, integral_sha, device):
    ref = read(refs / (case + ".json"))
    archive = refs / (case + ".npz")
    if ref["integral_sha"] != integral_sha or train.sha(archive) != ref["amp_sha"]:
        raise ValueError("reference mismatch")
    with np.load(archive) as data:
        rows = h.space.check(torch.as_tensor(data["x"], device=device, dtype=torch.long))
        u = data["v"]
    b = torch.cat([model.amplitude(block) for block in rows.split(2048)]).cpu().numpy()
    target = u[:, 1:-1]
    upper = restricted_overlap_bound(b, target)
    q = np.linalg.qr(b, mode="reduced")[0]
    lost = target - q @ (q.conj().T @ target)
    return dict(
        ref_sha=ref["ref_sha"],
        energies=ref["ref"],
        weakest_upper=upper,
        individual_upper=(1 - np.linalg.norm(lost, axis=0) ** 2).tolist(),
        lower_guard_leakage_lower=0.0,
        upper_guard_leakage_lower=0.0,
        guard_upper=1.0,
        weakest_lower=0.0,
        coverage=ref["coverage"],
    )


@torch.no_grad()
def draw(h, model, seed, chains, sweeps, burn, device):
    def sample(seed, length, **kwargs):
        sampler = train.GuidedMixture(
            mode="metropolis",
            guide=h.space.constrained_proposal,
            rule=CompositeRule(
                (UniformExcitationRule(include_doubles=False), UniformExcitationRule())
            ),
            n_chains=chains,
            n_discard=burn,
            guide_strength=0.001,
            sweep_size=2,
            **kwargs,
        )
        batch, _ = sampler.sample_measure(
            h.space,
            model,
            n_samples=length * chains,
            generator=torch.Generator(device=device).manual_seed(seed),
        )
        return batch, sampler.diagnostics

    pilot, diag = sample(seed, max(16, sweeps))
    scales = diag["component_log_scales"]
    weights, ess = balanced_component_weights(model, pilot, scales, train.SampleParallel(), 4096)
    if weights is None:
        raise ArithmeticError("unresolved pilot normalization")
    panels, accept = [], []
    for k in range(8):
        b, info = sample(
            seed + 1 + k, 2 * sweeps, component_weights=weights, fixed_component_log_scales=scales
        )
        assert b.counts is None and b.weights is None
        panels.append(b)
        accept.append(info["acceptance_rate"])
    return dict(
        x=torch.cat([b.configurations for b in panels]),
        log_u=torch.cat([b.log_measure for b in panels]),
        chain=torch.cat([b.chain_ids for b in panels]),
        index=torch.cat([b.time_ids for b in panels]),
        batch=torch.arange(8, device=device).repeat_interleave(chains * 2 * sweeps),
        pilot_ess=ess,
        anchors=scales,
        mixture=weights,
        acceptance=accept,
        seed=seed,
    )


@torch.no_grad()
def action(h, model, raw):
    """Apply physical H once per unique row, preserving all duplicate observations."""
    x, inverse = raw.unique(dim=0, return_inverse=True)
    spin = SpinSquaredOperator(h.space)
    values = []
    edges = kets = 0
    for tile in x.split(32):
        w = torch.ones(len(tile), device=x.device, dtype=torch.float64)
        op = OneHop.build(h, tile, w)
        fx, negative = op.apply(
            torch.cat([model.amplitude(block) for block in op.states.split(8192)])
        )
        edges += len(op.values)
        kets += len(op.states)
        diag, offset, y, val = spin.connections(tile)
        sx = fx * diag[:, None]
        if len(y):
            bra = torch.arange(len(tile), device=x.device).repeat_interleave(
                offset.diff(), output_size=len(y)
            )
            sx.index_add_(0, bra, model.amplitude(y) * val[:, None])
        values.append(torch.stack([fx, -negative, sx]))
    return torch.cat(values, dim=1)[:, inverse].cpu().numpy(), dict(
        unique=len(x), edges=edges, kets=kets
    )


def solve(panel, mask, two_s):
    logw = -panel["log_u"][mask]
    w = np.exp(logw - logw.max())
    x, hx, sx = panel["data"][:, mask] * np.sqrt(w[:, None])
    q, s, vh = np.linalg.svd(x, full_matrices=False)
    if s[-1] <= 1e-12 * s[0]:
        raise ArithmeticError("physical Gram rank deficient")
    white = vh.conj().T / s
    k = q.conj().T @ (hx @ white)
    energy, c = np.linalg.eigh((k + k.conj().T) * 0.5)
    v = q @ c
    d = white @ c
    mass = np.abs(v) ** 2
    nr = np.linalg.norm(hx @ d - v * energy, axis=0)
    spin = (v.conj() * (sx @ d)).sum(0).real
    return dict(
        energy=energy,
        residual=nr,
        spin=spin,
        spin_error=abs(spin - two_s * (two_s + 2) / 4),
        ess=1 / (mass**2).sum(0),
        max_weight=mass.max(0),
        singular=s,
        skew=np.linalg.norm(k - k.conj().T, 2),
        spin_residual=np.linalg.norm(sx @ d - v * spin, axis=0),
    )


def assess(panel, two_s, n):
    mask = panel["index"] < n
    values = solve(panel, mask, two_s)
    leave = [solve(panel, mask & (panel["batch"] != i), two_s) for i in range(8)]
    result = {k: np.asarray(v).tolist() for k, v in values.items()}
    for k in ("energy", "spin", "residual"):
        x = np.array([r[k] for r in leave])
        result[k + "_se"] = (np.std(x, axis=0) * np.sqrt(7)).tolist()
    first = solve(panel, mask & (panel["index"] < n // 2), two_s)
    last = solve(panel, mask & (panel["index"] >= n // 2), two_s)
    result["drift"] = (last["energy"] - first["energy"]).tolist()
    result["distinct"] = len(np.unique(panel["x"][mask], axis=0))
    chains = panel["chain"][mask] + panel["batch"][mask] * (1 + panel["chain"].max())
    result["static"] = sum(
        len(np.unique(panel["x"][mask][chains == i], axis=0)) == 1 for i in np.unique(chains)
    )
    result["chains"] = len(np.unique(chains))
    result["draws"] = int(mask.sum())
    return result


def motion(panel, n):
    ix = panel["index"] < n
    chains = panel["chain"][ix]
    chains = chains + panel["batch"][ix] * (chains.max() + 1)
    signal = panel["log_u"][ix][np.lexsort((panel["index"][ix], chains))].reshape(-1, n)
    centered = signal - signal.mean(axis=1, keepdims=True)
    denom = np.sum(centered**2)
    ac = (
        [float(np.sum(centered[:, t:] * centered[:, :-t]) / denom) for t in range(1, n)]
        if denom > 0
        else []
    )
    tau = 1.0
    for i in range(0, len(ac) - 1, 2):
        if ac[i] + ac[i + 1] <= 0:
            break
        tau += 2 * sum(ac[i : i + 2])
    return dict(
        log_density_autocorrelation=ac,
        short_chain_ess=float(signal.size / tau) if ac else None,
        chain_mean_range=np.ptp(signal.mean(axis=1)).item(),
    )


def analyze(panel, spin, n, reference):
    try:
        res = assess(panel, spin, n)
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        return dict(status="signal_unresolved", reason=str(exc))
    res.update(motion(panel, n))
    # Ordered physical roots are descriptive until the independent identity gate holds.
    delta = np.array(res["energy"]) - np.array(reference)
    res.update(
        delta_mEh=(1e3 * delta).tolist(),
        energy_interval=(
            np.array(res["energy"])[:, None]
            + np.array([-1, 1]) * 6 * np.array(res["energy_se"])[:, None]
        ).tolist(),
    )
    issues = []
    if res["static"] == res["chains"]:
        issues.append("all_static")
    if min(res["ess"]) < 32 or max(res["max_weight"]) > 0.1:
        issues.append("concentrated_ritz_weights")
    if max(abs(np.array(res["drift"]))) > 0.001:
        issues.append("temporal_drift")
    if min(panel["pilot_ess"]) < 16:
        issues.append("pilot_unbalanced")
    if not np.isfinite(res["energy_se"]).all() or np.any(np.asarray(res["energy_se"]) == 0):
        issues.append("invalid_or_zero_jackknife")
    res.update(issues=issues, status="signal_unresolved" if issues else "diagnostics_clear")
    return res


@torch.no_grad()
def verify(args):
    source = args.source
    job = os.environ["SLURM_JOB_ID"]
    device = "cuda"
    start = time.perf_counter()
    h, model, cfg, seal = restore(args.inputs, source, args.step, device)
    case = cfg["case"]
    output = source / "verification" / str(args.step)
    output.mkdir(parents=True, exist_ok=True)
    bound = ceiling(h, model, case, args.refs, cfg["integral_sha"], device)
    ref = bound["energies"]
    spin = train.SYSTEMS[case][2]
    idx = 0 if cfg["arm"] == "nes" else 1
    truths = ref[idx:-1]
    reports: list[dict[str, Any]] = []
    panel: dict[str, Any]
    for k in range(2):
        seed = 9_000_000_000 + cfg["seed"] * 1000000 + 100 * args.step + k * 20
        path = output / f"pilot-{k}.npz"
        if path.exists():
            with np.load(path) as data:
                panel = {key: data[key] for key in data.files}
            if (
                str(panel["sha"]) != seal["checkpoint_sha"]
                or int(panel["seed"]) != seed
                or int(panel["sweeps"]) != args.sweeps
            ):
                raise ValueError("stale measurement panel")
        else:
            raw = draw(h, model, seed, args.chains, args.sweeps, args.burn, device)
            data, work = action(h, model, raw["x"])
            panel = {
                key: np.asarray(value.cpu() if isinstance(value, torch.Tensor) else value)
                for key, value in raw.items()
            }
            panel.update(data=data, sha=seal["checkpoint_sha"], sweeps=args.sweeps, job=job, **work)
            temp = path.with_suffix(".tmp.npz")
            np.savez(temp, **panel)
            temp.replace(path)
        row: dict[str, Any] = dict(
            seed=seed,
            work={k: int(panel[k]) for k in ("unique", "kets", "edges")},
            sha=train.sha(path),
            job=str(panel["job"]),
        )
        for factor in (1, 2):
            row[str(factor)] = analyze(panel, spin, args.sweeps * factor, truths)
        reports.append(row)
        print(case, source, args.step, k, row["2"]["status"], flush=True)
    torch.cuda.synchronize()
    # The archived reference is a finite normalized bank on a subset of rows.
    # This can reject for that reference. It cannot establish a positive identity.
    status = "fail" if bound["weakest_upper"] < 0.999 else "reference_limited"
    if status != "fail" and any(x["2"]["status"] == "signal_unresolved" for x in reports):
        status = "signal_unresolved"
    result = dict(
        case=case,
        arm=cfg["arm"],
        steps=args.step,
        seed=cfg["seed"],
        heads=cfg["heads"],
        roots=list(range(1, len(ref) - 1)),
        judge_job=job,
        gpu=torch.cuda.get_device_name(),
        panels=reports,
        seconds=time.perf_counter() - start,
        status=status,
        protocol=dict(burn=args.burn, chains=args.chains, sweeps=args.sweeps),
        reference_status="reference_limited",
        external_gap_lower=None,
        residual_gap_upper=None,
        ref_sha=bound["ref_sha"],
        bound=bound,
        checkpoint_sha=seal["checkpoint_sha"],
        steps_sha=seal["steps_sha"],
        **{k: cfg[k] for k in ("integral_sha", "sector_sha", "orbital_order_sha")},
    )
    if cfg["arm"] == train.B:
        result["accepted_outer"] = int(
            torch.load(source / f"state-{args.step}.chk", map_location="cpu", weights_only=True)[
                "accepted"
            ]
        )
    train.put(output / "result.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("refs", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("step", type=int)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--sweeps", type=int, default=8)
    parser.add_argument("--burn", type=int, default=32)
    torch.set_default_dtype(torch.float64)
    verify(parser.parse_args())
