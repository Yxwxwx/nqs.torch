"""B only, on frozen columns from a rescore/{pooled,original} directory.

The mixture samples q(x) proportional to X(x)^H X(x) summed over roots.
Unknown normalization cancels in the frozen-column quotients and subspace trace.
No B sorting, C residual estimate, reference data or identity certification.
Only trusted local checkpoints. One FP64 NWO or NES model on a single device.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from nqs_torch.estimator import QProjectedFamily, eval_split_panel_vy
from nqs_torch.estimator._nwo import _evaluate_model_amplitudes
from nqs_torch.local_energy import AnchorActionCache, apply_operator
from nqs_torch.sampler import MeasureBatch
from tools.validation.nwo_phase0.common import (
    atomic_write_json,
    file_sha256,
    model_parameter_digest,
    stream_seed,
)
from tools.validation.nwo_phase2.cases import build_case_spin_heads, load_case_bundle
from tools.validation.nwo_phase3.lock import load_and_verify_lock

from .rescore import _clean


def log_mass(x):
    if not torch.isfinite(x).all():
        raise ValueError("nonfinite physical amplitudes")
    return torch.logsumexp(2 * x.abs().log(), dim=-1)


class Independence:
    """Uniform sector plus normalized core and anchor distributions.

    Both NWO and NES use the same independent proposal. q0 enters only
    the independence MH acceptance probability, never the B weights.
    """

    def __init__(self, ref, z, *, amplitudes=None, chunk=1024, extra_keys=None):
        self.ref = ref
        self.dim = ref.space.index.dimension
        self.device = ref.device
        mass = z.values.abs().square().sum(-1).double()
        if not len(mass) or not mass.sum() > 0:
            raise ValueError("expected nonempty anchor support")
        self.keys = torch.cat((ref.core_keys, z.keys))
        self.prob = torch.cat(
            (
                mass.new_full((len(ref.core_keys),), 0.3 / len(ref.core_keys)),
                0.55 * mass / mass.sum(),
            )
        )
        self.keys, order = self.keys.sort()
        self.prob = self.prob[order]
        self.expected_share = None
        if amplitudes is not None:
            # Precompute a model-guided independence proposal only on the sparse
            # union of core and Z support. A full-sector floor keeps MH ergodic.
            if extra_keys is not None:
                self.keys = torch.unique(
                    torch.cat((self.keys, extra_keys.to(self.device))), sorted=True
                )
            logs = []
            for group in self.keys.cpu().split(chunk):
                cols = amplitudes(ref.space.index.unrank(group).to(self.device))
                if not torch.isfinite(cols).all():
                    raise ValueError("nonfinite guide")
                logs.append(2 * cols.abs().log())
            scores = torch.cat(logs)
            self.scores = scores
            total = torch.logsumexp(scores.flatten(), 0)
            if not torch.isfinite(total):
                raise ValueError("zero sparse support")
            relative = (scores - total).exp()
            self.expected_share = relative.sum(0).cpu().numpy()
            self.prob = 0.85 * relative.sum(1)
        self.cdf = self.prob.cumsum(0)
        self.uniform = 1 - float(self.cdf[-1])
        if self.uniform <= 0 or not (self.keys.diff() > 0).all():
            raise ValueError("support must be disjoint and uniform component positive")

    def log_prob(self, x):
        ids = self.ref.space.index.rank(x)
        i = torch.searchsorted(self.keys, ids).clamp_max(len(self.keys) - 1)
        return (self.uniform / self.dim + torch.where(self.keys[i] == ids, self.prob[i], 0.0)).log()

    def draw(self, n, generator):
        u = torch.rand(n, device=self.device, dtype=torch.float64, generator=generator)
        i = torch.searchsorted(self.cdf, u, right=True)
        j = torch.randint(self.dim, (n,), device=self.device, generator=generator)
        ids = torch.where(i < len(self.keys), self.keys[i.clamp_max(len(self.keys) - 1)], j)
        return self.ref.space.index.unrank(ids.cpu()).to(self.device)


def local_move(x, kind, generator):
    """Symmetric, fixed (Nalpha,Nbeta). Occupied-empty flip or opposite-spin exchange."""
    if kind == 3:
        lo, hi = x == 1, x == 2
    else:
        bit = 1 if kind == 1 else 2
        lo = (x & bit) != 0
        hi = ~lo

    def pick(mask):
        a = torch.rand(mask.shape, device=x.device, dtype=torch.float64, generator=generator)
        return a.masked_fill(~mask, -1).argmax(1, keepdim=True)

    ok = (lo.any(1) & hi.any(1)).to(x.dtype)[:, None]
    flip = torch.zeros_like(x).scatter_(1, pick(lo), ok * kind).scatter_(1, pick(hi), ok * kind)
    return x ^ flip


def chains(amplitudes, proposal, *, count, burn, samples, thin, generator):
    """Every fifth step is global, with exact Hastings ratio and full support."""
    x = proposal.draw(count, generator)
    logp = log_mass(amplitudes(x))
    for _ in range(64):
        if torch.isfinite(logp).all():
            break
        x = torch.where(torch.isfinite(logp)[:, None], x, proposal.draw(count, generator))
        logp = log_mass(amplitudes(x))
    if not torch.isfinite(logp).all():
        raise ValueError("cannot initialize on nonzero support")
    states = []
    moved = torch.zeros((2, count), device=x.device, dtype=torch.int64)
    attempts = [0, 0]
    cycle = (0, 1, 2, 3, 1, 0, 2, 1, 3, 2)
    n = burn + samples * thin
    pool = iter(proposal.draw(((n + 4) // 5) * count, generator).split(count))
    for step in range(n):
        kind = cycle[step % len(cycle)]
        if kind:
            y = local_move(x, kind, generator)
            hastings = 0.0
        else:
            y = next(pool)
            hastings = proposal.log_prob(x) - proposal.log_prob(y)
        logy = log_mass(amplitudes(y))
        u = torch.rand(count, device=x.device, dtype=torch.float64, generator=generator)
        switch = u.log() < logy - logp + hastings
        if step >= burn:
            moved[int(kind == 0)] += switch & (y != x).any(1)
            attempts[int(kind == 0)] += 1
        x = torch.where(switch[:, None], y, x)
        logp = torch.where(switch, logy, logp)
        if step >= burn and (step + 1 - burn) % thin == 0:
            states.append(x)
    return torch.stack(states, 1), moved.cpu().numpy(), attempts


def extend_support(prop, ref, z, amp, count, pilot, chunk, generator):
    """A separate warmup discovers off-anchor rows. Freeze proposal before sampling."""
    if not pilot:
        return prop
    x, _, _ = chains(amp, prop, count=count, burn=32, samples=pilot, thin=2, generator=generator)
    keys = torch.unique(ref.space.index.rank(x.flatten(0, 1)))
    pos = torch.searchsorted(prop.keys, keys).clamp_max(len(prop.keys) - 1)
    keys = keys[prop.keys[pos] != keys]
    if not len(keys):
        return prop
    # The original guided rows keep their exact pre-normalization log mass.
    observed = [prop.scores]
    for group in keys.cpu().split(chunk):
        u = amp(ref.space.index.unrank(group).to(prop.device))
        if not torch.isfinite(u).all():
            raise ValueError("invalid pilot guide")
        observed.append(2 * u.abs().log())
    prop.keys, order = torch.cat((prop.keys, keys)).sort()
    prop.scores = torch.cat(observed)[order]
    relative = (prop.scores - torch.logsumexp(prop.scores.flatten(), 0)).exp()
    prop.expected_share = relative.sum(0).cpu().numpy()
    prop.prob = 0.85 * relative.sum(1)
    prop.cdf = prop.prob.cumsum(0)
    prop.uniform = 1 - float(prop.cdf[-1])
    if prop.uniform <= 0 or not (prop.keys.diff() > 0).all():
        raise ValueError("pilot proposal lost support")
    return prop


def moments(x, hx):
    """Raw B moments per sample. Avoid dividing by an individual root at its nodes."""
    scale = x.abs().amax(-1, keepdim=True)
    if not (scale > 0).all():
        raise ValueError("common node in B draws")
    norm = scale * (x / scale).norm(dim=-1, keepdim=True)
    u = x / norm
    left = u.conj().unsqueeze(-1)
    return left * u.unsqueeze(-2), left * (hx / norm).unsqueeze(-2)


def _rhat(v):
    """Classical split-chain Rhat. Constant series return NaN, as a diagnostic."""
    m, n = v.shape[:2]
    h = n // 2
    a = v.reshape(2 * m, h, -1)
    w = a.var(1, ddof=1).mean(0)
    b = a.mean(1).var(0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sqrt((h - 1) / h + b / w)


def summarize(g, k, extras):
    """g,k are [independent chains,time,m,m] with the same samples for all columns."""
    c, t, m, _ = g.shape
    if c < 4 or t < 4 or t % 2:
        raise ValueError("require at least four chains and four even samples")
    if not np.isfinite(g).all() or not np.isfinite(k).all():
        raise ValueError("nonfinite B action")
    gc = g.mean(1)
    kc = k.mean(1)

    def scores(a, b):
        w = a.diagonal().real
        ev = np.linalg.eigvalsh(a)
        if ev[0] <= 1e-10 * ev[-1]:
            raise ValueError("unresolved chain Gram or leave-one-chain rank")
        e = b.diagonal().real / w
        tr = np.linalg.solve(a, b).trace().real
        return np.r_[e, e[1:] - e[0], tr]

    G, K = gc.mean(0), kc.mean(0)
    val = scores(G, K)
    loo = np.stack([scores(gc.sum(0) - a, kc.sum(0) - b) for a, b in zip(gc, kc, strict=True)])
    err = loo - loo.mean(0)
    cov = err.T @ err * ((c - 1) / c) * 1e6
    se = np.sqrt(cov.diagonal())
    den = g.diagonal(axis1=-2, axis2=-1).real
    num = k.diagonal(axis1=-2, axis2=-1).real
    influence = (num - den * val[:m]) / G.diagonal().real
    gaps = influence[..., 1:] - influence[..., 0:1]
    with np.errstate(divide="ignore", invalid="ignore"):
        ess = np.minimum(c * t, c * gaps.var(axis=(0, 1), ddof=1) / gaps.mean(1).var(0, ddof=1))
    monitors = dict(root_share=den, energy_influence=influence, gap_influence=gaps, **extras)
    rhat = {name: _rhat(a) for name, a in monitors.items()}
    flags = []
    for name, r in rhat.items():
        if np.any(r > 1.05):
            flags.append("split_rhat_" + name)
    if not np.all(np.isfinite(ess)) or np.any(ess < 100):
        flags.append("insufficient_gap_ess")
    if np.any(np.diff(val[:m]) < 0):
        flags.append("inverted_columns")
    if max(se[m:-1]) >= 5:
        flags.append("gap_se_ge_5mEh")
    return dict(
        B_energies_Eh=val[:m],
        B_gaps_mEh=1000 * val[m:-1],
        B_energy_se_mEh=se[:m],
        B_gap_se_mEh=se[m:-1],
        B_trace_Eh=val[-1],
        B_trace_se_mEh=se[-1],
        B_covariance_mEh2=cov,
        B_loo_max_delta_mEh=np.max(abs(loo - val), axis=0) * 1000,
        B_chain_mass_share=den.sum(1) / den.sum((0, 1)),
        B_gram_real=G.real,
        B_gram_imag=G.imag,
        B_gram_cond=float(np.linalg.cond(G)),
        B_K_real=K.real,
        B_K_imag=K.imag,
        split_rhat=rhat,
        gap_ess_chain_means=ess,
        flags=flags,
    )


@torch.no_grad()
def run(args):
    tic = perf_counter()
    dev = torch.device(args.device)
    audit = args.selection / "audit.json"
    raw = args.selection / "raw.npz"
    manifest = json.loads(audit.read_text())
    if manifest.get("raw_sha256") and manifest["raw_sha256"] != file_sha256(raw):
        raise ValueError("selection moments digest mismatch")
    arm = manifest["arm"]
    seed = manifest["seed"]
    if manifest["checkpoint_sha256"] != file_sha256(args.checkpoint) or manifest[
        "lock_sha256"
    ] != file_sha256(args.lock):
        raise ValueError("selection provenance mismatch")
    lock = load_and_verify_lock(args.lock, arm=arm, seed=seed)
    cfg = lock["resolved_config"]
    spec, _, H, ref, z, _ = load_case_bundle(Path(lock["input_manifest_path"]).parent, device=dev)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    nes = arm == "nes"
    expected = "nwo.phase3.nes_checkpoint.v1" if nes else "nwo.phase3.checkpoint.v1"
    if not nes and ck["schema"] == "nwo.repair.development.v1":
        expected = ck["schema"]
        if ck["summary"]["parent"]["lock"] != manifest["lock_sha256"]:
            raise ValueError("development lock mismatch")
    for key, value in dict(
        arm=arm,
        seed=seed,
        schema=expected,
        model_digest=manifest["model_digest"],
        case_id=spec.case_id,
        attempt=manifest["attempt"],
        width=cfg["model"]["width"],
        sets=cfg["model"]["sets"],
    ).items():
        if ck[key] != value:
            raise ValueError(f"checkpoint mismatch {key}")
    if not nes and (ck["reference_digest"], ck["anchor_digest"]) != (ref.digest, z.digest):
        raise ValueError("NWO anchor mismatch")
    n = spec.ncas
    if ref.space.index.dimension != math.prod(math.comb(n, i) for i in spec.nelec):
        raise ValueError("expected pure fixed spin-population sector")
    m = spec.n_roots
    with np.load(raw, allow_pickle=False) as archive:
        coeff = torch.as_tensor(archive["coeff_" + arm], device=dev)
    if coeff.shape != (m if nes else ref.p + 2 * m, m) or not torch.isfinite(coeff).all():
        raise ValueError("invalid column selection")
    ell = torch.tensor(manifest["log_scales"], device=dev, dtype=torch.float64)
    if not nes:
        torch.testing.assert_close(ell.cpu(), ck["log_scales"].cpu(), rtol=0, atol=0)
    fam = build_case_spin_heads(H.space, spec, seed, width=ck["width"], sets=ck["sets"], device=dev)
    fam.load_state_dict(ck["model_state_dict"])
    fam.eval()
    if model_parameter_digest(fam) != ck["model_digest"]:
        raise ValueError("model digest mismatch")
    q = fam if nes else QProjectedFamily(fam, ref)
    cache = (
        None if nes else AnchorActionCache.from_anchor(ref, z, pivot_row=spec.rhf_row, device=dev)
    )
    action = cfg["action"]
    chunk = int(action.get("forward_chunk", 1024))
    if action["method"] != "semistochastic" or action["threshold_Eh"] <= 0:
        raise ValueError("requires semistochastic action")

    def physical(v):
        dt = torch.promote_types(v.dtype, coeff.dtype)
        return v.to(dt) @ coeff.to(dt)

    def amp(x):
        f = _evaluate_model_amplitudes(q, x, ell, chunk_size=chunk)
        return physical(f if nes else torch.cat((ref.lookup_T(x), z.lookup(ref.space, x), f), 1))

    def generator(role, i=0):
        key = stream_seed(
            dict(
                stream="repair_born_v1",
                seed=seed,
                case=spec.case_id,
                arm=arm,
                model=ck["model_digest"],
                repeat=args.repeat,
                role=role,
                i=i,
            )
        )
        return torch.Generator(device=dev).manual_seed(key)

    args.out_dir.mkdir(parents=True, exist_ok=False)
    t0 = perf_counter()
    proposal = Independence(ref, z, amplitudes=amp if args.guide_support else None, chunk=chunk)
    proposal = extend_support(
        proposal, ref, z, amp, args.chains, args.pilot_draws, chunk, generator("pilot")
    )
    guide_seconds = perf_counter() - t0
    states, moved, attempts = chains(
        amp,
        proposal,
        count=args.chains,
        burn=args.burn_in,
        samples=args.samples,
        thin=args.thin,
        generator=generator("mh"),
    )

    def tick():
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        return perf_counter()

    mid = tick()
    groups = []
    extra = []
    rhf = torch.tensor(spec.rhf_row, device=dev)
    for i, x in enumerate(states):
        opts = dict(
            threshold=action["threshold_Eh"],
            n_draws=args.weak_draws,
            generator=generator("weak", i),
            chunk_size=chunk,
        )
        if nes:
            u = amp(x)
            hu = physical(
                apply_operator(
                    H, fam, x, log_scale=ell.reshape(1, -1), method="semistochastic", **opts
                )
            )
        else:
            bat = MeasureBatch(x, torch.zeros(len(x), device=dev, dtype=torch.float64))
            v, _, y, _, _ = eval_split_panel_vy(
                H,
                ref,
                q,
                ell,
                bat,
                anchor=z,
                anchor_cache=cache,
                action_method="semistochastic",
                **opts,
            )
            u, hu = physical(v), physical(y)
        diff = x ^ rhf
        ranks = ((diff & 1) + (diff >> 1)).sum(1) // 2
        extra.append(
            torch.stack(
                [
                    ranks,
                    ref.is_core_mask(x).long(),
                    (z.lookup(ref.space, x).abs().amax(1) > 0).long(),
                ],
                1,
            )
        )
        groups.append(torch.stack(moments(u, hu)))
    g, k = torch.stack(groups, 1).cpu().numpy()
    stats = dict(
        zip(
            ("excitation_rank", "core_hit", "anchor_hit"),
            torch.stack(extra).cpu().numpy().transpose(2, 0, 1),
            strict=True,
        )
    )
    np.savez_compressed(
        args.out_dir / "chain_moments.npz",
        gram=g.mean(1),
        action=k.mean(1),
        states=states.cpu().numpy(),
        **stats,
    )
    try:
        result = summarize(g, k, stats)
    except ValueError as err:
        result = {"flags": [str(err)]}
    if (moved.sum(0) == 0).any():
        result["flags"].append("frozen_chain")
    if not moved[1].sum():
        result["flags"].append("no_global_moves")
    base = manifest["result"]
    status = (base if nes else base["modes"][arm]).get("status")
    if status not in ("ok", "screen_only"):
        result["flags"].append("source_unresolved")
    result.update(
        scope="development B only; conditional on frozen columns. Gram and action share an unknown normalization. No residual or root certification.",
        schema="nwo.repair.born_b.v1",
        selection_status=status,
        pilot_draws=args.pilot_draws,
        diagnostic_status="review" if result["flags"] else "screen_only",
        case_id=spec.case_id,
        arm=arm,
        seed=seed,
        model_digest=ck["model_digest"],
        attempt=ck["attempt"],
        selection_sha256=file_sha256(audit),
        raw_sha256=file_sha256(raw),
        checkpoint_sha256=manifest["checkpoint_sha256"],
        lock_sha256=manifest["lock_sha256"],
        chains=args.chains,
        burn_in=args.burn_in,
        samples=args.samples,
        thin=args.thin,
        weak_draws=args.weak_draws,
        device=str(dev),
        repeat=args.repeat,
        moves_local_global=moved,
        attempts_per_chain=attempts,
        chain_summary={name: v.mean(1) for name, v in stats.items()},
        guide_support=args.guide_support,
        expected_root_share_on_guide=proposal.expected_share,
        guide_rows=len(proposal.keys),
        guide_seconds=guide_seconds,
        setup_mh_seconds=mid - tic,
        seconds=tick() - tic,
    )
    atomic_write_json(args.out_dir / "born.json", _clean(result))
    return _clean(result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--guide-support",
        action="store_true",
        help="Forward the frozen physical columns on core + anchor support for global MH moves",
    )
    for n in ("lock", "checkpoint", "selection", "out-dir"):
        p.add_argument("--" + n, type=Path, required=True)
    for n, v in [
        ("chains", 32),
        ("burn-in", 128),
        ("samples", 256),
        ("thin", 8),
        ("weak-draws", 256),
        ("repeat", 0),
        ("pilot-draws", 0),
    ]:
        p.add_argument("--" + n, type=int, default=v)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if (
        min(args.burn_in, args.repeat, args.pilot_draws) < 0
        or (args.pilot_draws and not args.guide_support)
        or min(args.thin, args.weak_draws) < 1
        or args.chains < 4
        or args.samples < 4
        or args.samples % 2
    ):
        p.error(
            "require >=4 chains, even samples>=4, positive thin and weak draws, nonnegative repeat and burn"
        )
    result = run(args)
    print(
        {
            k: result.get(k)
            for k in (
                "diagnostic_status",
                "flags",
                "B_energies_Eh",
                "B_gap_se_mEh",
                "B_trace_Eh",
                "seconds",
            )
        }
    )


if __name__ == "__main__":
    main()
