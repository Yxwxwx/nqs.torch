"""Frozen NWO A selector. Exact sparse anchor, multistate exterior MH and joint Ritz.

Produces the selection files consumed by born_audit. Never reads B, C or DMRG.
Real FP64 single-device development path. Fresh B and C remain necessary.
"""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from nqs_torch.estimator import (
    QProjectedFamily,
    build_sds_basis_map,
    eval_split_panel_vy,
    subspace_overlap_cos2,
)
from nqs_torch.local_energy import AnchorActionCache
from nqs_torch.sampler import MeasureBatch
from tools.validation.nwo_phase0.common import file_sha256, model_parameter_digest, stream_seed
from tools.validation.nwo_phase2.cases import build_case_spin_heads, load_case_bundle
from tools.validation.nwo_phase3.lock import load_and_verify_lock

from .blocks import contract
from .born_audit import Independence, _rhat, chains, extend_support
from .mode_audit import _ritz
from .rescore import _clean


def assemble(blocks, raw_s, raw_h, center):
    """raw matrices refer to D=[Z,R] divided by the same unknown MH norm.

    Normalize with sum_i ||Z_i||² / Szz_ii = m. R=F-ZL is orthogonal to Z.
    Z-R coupling comes from (HZ)^H R, which needs no stochastic HF for that block.
    """
    sz, kz = blocks["S_ZZ"], blocks["K_ZZ"]
    m = len(sz)
    p = len(blocks["A"])
    anchor_factor = float(np.mean(raw_s[:m, :m].diagonal().real / sz.diagonal().real))
    if not np.isfinite(anchor_factor) or anchor_factor <= 1e-14:
        raise ValueError("unresolved anchor normalizer")
    g = raw_s / anchor_factor
    h = raw_h / anchor_factor
    projection = np.linalg.solve(sz, blocks["S_ZF"])
    rot = np.eye(p + 2 * m, dtype=g.dtype)
    rot[p : p + m, p + m :] = -projection
    s = np.eye(p + 2 * m, dtype=g.dtype)
    k = np.zeros_like(s)
    s[p : p + m, p : p + m] = sz
    s[p + m :, p + m :] = g[m:, m:]
    k[:p, :p] = blocks["A"]
    k[:p, p:] = blocks["K_TD"] @ rot[p:, p:]
    k[p:, :p] = k[:p, p:].conj().T
    k[p : p + m, p : p + m] = kz
    k[p + m :, p : p + m] = h[m:, :m]
    k[p : p + m, p + m :] = h[m:, :m].conj().T
    k[p + m :, p + m :] = (h[m:, m:] + h[m:, m:].conj().T) / 2 + center * g[m:, m:]
    if not (np.isfinite(k).all() and np.isfinite(s).all()):
        raise ValueError("invalid moment")
    return s, k, rot, anchor_factor


def select(blocks, gs, hs, c, mode):
    p = len(blocks["A"])
    m = len(blocks["S_ZZ"])
    s, k, rot, mass = assemble(blocks, gs.mean(0), hs.mean(0), c)
    eps, u = np.linalg.eigh(blocks["A"])
    if mode == "full":
        lift = np.eye(len(s))
    else:
        bm = build_sds_basis_map(s, k, eps, u, m=m, mode=mode)
        if bm.status != "ok" or bm.L is None or bm.r_f != m:
            raise ValueError("unresolved contracted basis")
        lift = bm.L
    eig, r, cond = _ritz(lift.T @ s @ lift, lift.T @ k @ lift, "estimated Ritz")
    if len(eig) <= m or eig[m] - eig[m - 1] <= 1e-7:
        raise ValueError("unresolved boundary")
    return (
        s,
        k,
        lift @ r[:, : m + 1],
        rot,
        dict(
            p=p,
            dim=lift.shape[1],
            condition=cond,
            spectrum_with_guard_Eh=eig[: m + 1].tolist(),
            anchor_factor=mass,
        ),
    )


def assess(blocks, gs, hs, c, mode):
    s, k, v, rot, diag = select(blocks, gs, hs, c, mode)
    m = len(blocks["S_ZZ"])
    # Full-P [T,Z] is deterministic. Compare with each held target via a
    # generalized trace. This is a diagnostic and never picks an A replicate.
    anchor, _, _ = _ritz(s[:-m, :-m], k[:-m, :-m], "anchor")
    diag["anchor_only_Eh"] = anchor[:m].tolist()
    first, second = np.array_split(np.arange(len(gs)), 2)
    out = []
    for i, j in ((first, second), (second, first)):
        _, _, u, _, _ = select(blocks, gs[i], hs[i], c, mode)
        sh, kh, _, _ = assemble(blocks, gs[j].mean(0), hs[j].mean(0), c)
        g = u.T @ sh @ u
        h = u.T @ kh @ u
        e = h.diagonal() / g.diagonal()
        et, _, _ = _ritz(g[:-1, :-1], h[:-1, :-1], "held target")
        # R is orthogonal to both T and Z. This fraction excludes the
        # network's contribution parallel to Z.
        uf = u[-m:, :-1]
        outside = np.diag(uf.T @ sh[-m:, -m:] @ uf) / np.diag(g)[:-1]
        if not (g.diagonal() > 0).all() or not np.isfinite(e).all():
            raise ValueError("held Gram invalid")
        out.append(
            (
                u,
                dict(
                    held_Eh=e.tolist(),
                    held_target_trace_Eh=float(et.sum()),
                    held_gain_over_anchor_mEh=float(1000 * (anchor[:m].sum() - et.sum())),
                    independent_neural_fraction=outside.tolist(),
                    held_guard_minus_highest_mEh=float(1e3 * (e[-1] - max(e[:-1]))),
                ),
            )
        )
    x, y = out[0][0][:, :-1], out[1][0][:, :-1]
    diag.update(
        cross_fits=[q[1] for q in out],
        span_cos2=subspace_overlap_cos2(x, y, s),
        ground_cos2=subspace_overlap_cos2(x[:, :1], y[:, :1], s),
        excited_cos2=subspace_overlap_cos2(x[:, 1:], y[:, 1:], s),
    )
    return rot @ v[:, :-1], diag


@torch.no_grad()
def run(args):
    start = perf_counter()
    dev = torch.device(args.device)
    ck = torch.load(args.checkpoint, weights_only=False, map_location="cpu")
    arm, seed = ck["arm"], ck["seed"]
    if arm not in ("full", "sds") or ck["schema"] not in (
        "nwo.phase3.checkpoint.v1",
        "nwo.repair.development.v1",
    ):
        raise ValueError("NWO only")
    lock = load_and_verify_lock(args.lock, arm=arm, seed=seed)
    cfg = lock["resolved_config"]
    act = cfg["action"]
    if act["method"] != "semistochastic" or act["threshold_Eh"] <= 0:
        raise ValueError("requires semistochastic action")
    if ck["schema"] == "nwo.repair.development.v1" and ck["summary"]["parent"][
        "lock"
    ] != file_sha256(args.lock):
        raise ValueError("wrong parent")
    spec, _, H, ref, z, _ = load_case_bundle(Path(lock["input_manifest_path"]).parent, device=dev)
    if (ck["case_id"], ck["reference_digest"], ck["anchor_digest"], ck["width"], ck["sets"]) != (
        spec.case_id,
        ref.digest,
        z.digest,
        cfg["model"]["width"],
        cfg["model"]["sets"],
    ):
        raise ValueError("incompatible model or input")
    if ref.space.index.dimension != math.prod(math.comb(spec.ncas, i) for i in spec.nelec):
        raise ValueError("expected fixed spin populations only")
    fam = build_case_spin_heads(H.space, spec, seed, width=ck["width"], sets=ck["sets"], device=dev)
    fam.load_state_dict(ck["model_state_dict"])
    fam.eval()
    if model_parameter_digest(fam) != ck["model_digest"] or ref.dtype != torch.float64:
        raise ValueError("invalid model or dtype")
    q = QProjectedFamily(fam, ref)
    ell = ck["log_scales"].to(dev)
    chunk = int(act.get("forward_chunk", 1024))
    meta = json.loads((args.zz / "blocks.json").read_text())
    if (
        not meta["exact_zz"]
        or meta["anchor_digest"] != z.digest
        or meta["hamiltonian_digest"] != ref.hamiltonian_digest
        or meta["blocks_sha256"] != file_sha256(args.zz / "blocks.npz")
    ):
        raise ValueError("need matching verified exact Z block")
    # The streamed contraction visits HT in ascending order. Retain only its F
    # amplitudes for the two setup passes on the anchor support. No extra H call.
    retained = []

    class RecordingQ:
        def amplitude(self, x, *, log_scale):
            f = q.amplitude(x, log_scale=log_scale)
            retained.append(f)
            return f

    d, cost = contract(H, ref, z, RecordingQ(), ell, chunk=chunk)
    on_ht = torch.cat(retained)
    retained.clear()
    if on_ht.shape != (len(ref.ht_keys), spec.n_roots):
        raise ValueError("HT table size mismatch")
    cost["retained_amplitude_bytes"] = on_ht.numel() * on_ht.element_size()

    with np.load(args.zz / "blocks.npz", allow_pickle=False) as old:
        np.testing.assert_allclose(old["S_ZZ"], d["S_ZZ"], rtol=1e-10, atol=1e-11)
        d["K_ZZ"] = old["K_ZZ"]
    m = spec.n_roots
    if np.linalg.cond(d["S_ZZ"]) > 1e10:
        raise ValueError("singular anchor")
    proj = torch.as_tensor(np.linalg.solve(d["S_ZZ"], d["S_ZF"]), device=dev)
    center = float(np.linalg.eigvalsh(d["A"])[0])

    def external(x):
        zz = z.lookup(ref.space, x)
        f = q.amplitude(x, log_scale=ell[None, :])
        return torch.cat((zz, f - zz @ proj), 1)

    # This is a balance heuristic only. The estimator knows the exact S_ZZ.
    support = torch.zeros(2 * m, device=dev, dtype=torch.float64)
    for first in range(0, len(z.keys), chunk):
        sl = slice(first, first + chunk)
        zz = z.values[sl]
        f = on_ht[torch.searchsorted(ref.ht_keys, z.keys[sl])]
        support += torch.cat((zz, f - zz @ proj), 1).square().sum(0)
    scale = support.sqrt().clamp_min(1e-12)

    def guide(x):
        return external(x) / scale

    def gen(role, i=0):
        key = stream_seed(
            dict(
                stream="balanced_ritz_v1",
                seed=seed,
                arm=arm,
                case=spec.case_id,
                model=ck["model_digest"],
                repeat=args.repeat,
                role=role,
                i=i,
            )
        )
        return torch.Generator(device=dev).manual_seed(key)

    def cached_guide(x):
        # T-only rows have zero projected F even when absent from HT.
        ids = ref.space.index.rank(x)
        idx = torch.searchsorted(ref.ht_keys, ids).clamp_max(len(on_ht) - 1)
        zz = z.lookup(ref.space, x)
        f = torch.where((ref.ht_keys[idx] == ids)[:, None], on_ht[idx], 0.0)
        return torch.cat((zz, f - zz @ proj), 1) / scale

    prop = Independence(ref, z, amplitudes=cached_guide, chunk=chunk)
    on_ht = None
    prop = extend_support(prop, ref, z, guide, args.chains, args.pilot_draws, chunk, gen("pilot"))
    states, moves, _ = chains(
        guide,
        prop,
        count=args.chains,
        burn=args.burn_in,
        samples=args.samples,
        thin=args.thin,
        generator=gen("MH"),
    )
    cache = AnchorActionCache.from_anchor(ref, z, pivot_row=spec.rhf_row, device=dev)
    gs, hs, shares = [], [], []
    for i, x in enumerate(states):
        v, _, hv, _, _ = eval_split_panel_vy(
            H,
            ref,
            q,
            ell,
            MeasureBatch(x, torch.zeros(len(x), device=dev, dtype=torch.float64)),
            anchor=z,
            anchor_cache=cache,
            action_method="semistochastic",
            threshold=float(act["threshold_Eh"]),
            n_draws=args.weak_draws,
            generator=gen("edges", i),
            chunk_size=chunk,
        )

        def ext(a):
            zz = a[:, ref.p : ref.p + m]
            return torch.cat((zz, a[:, -m:] - zz @ proj), 1)

        y = ext(v)
        hy = ext(hv) - center * y
        mass = (y / scale).square()
        w = mass.sum(1, keepdim=True).reciprocal()
        shares.append(mass * w)
        gs.append((w * y).T @ y / len(y))
        hs.append((w * y).T @ hy / len(y))
    g, h, share = (torch.stack(a).cpu().numpy() for a in (gs, hs, shares))
    rhat = _rhat(share)
    mode = args.readout or arm
    coeff, diag = assess(d, g, h, center, mode)
    flags = []
    if not np.isfinite(rhat).all() or max(rhat) > 1.05:
        flags.append("mixing")
    if (moves.sum(0) == 0).any() or moves[1].sum() == 0:
        flags.append("chain_moves")
    if min(diag[k] for k in ("span_cos2", "ground_cos2", "excited_cos2")) < 0.95:
        flags.append("cross_fit_overlap")
    if min(a["held_guard_minus_highest_mEh"] for a in diag["cross_fits"]) <= 0:
        flags.append("held_guard_crossing")
    result = dict(
        schema="nwo.repair.balanced_ritz.v1",
        scope="A only, conditional screen. No B, C, identity or DMRG assignment.",
        arm=arm,
        readout=mode,
        seed=seed,
        case_id=spec.case_id,
        attempt=ck["attempt"],
        model_digest=ck["model_digest"],
        checkpoint_sha256=file_sha256(args.checkpoint),
        lock_sha256=file_sha256(args.lock),
        log_scales=ell.tolist(),
        kzz_sha256=meta["blocks_sha256"],
        cost=cost,
        seconds=perf_counter() - start,
        flags=flags,
        result={"modes": {arm: {"status": "unresolved" if flags else "screen_only"}}},
        diagnostics=diag,
        split_rhat=rhat,
        pilot_draws=args.pilot_draws,
        guide_rows=len(prop.keys),
        scale=scale.tolist(),
        moves=moves,
        repeat=args.repeat,
        chains=args.chains,
        burn=args.burn_in,
        samples=args.samples,
        thin=args.thin,
        weak_draws=args.weak_draws,
    )
    args.out_dir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        args.out_dir / "raw.npz", **{"coeff_" + arm: coeff}, gram=g, action_centered=h, **d
    )
    result["raw_sha256"] = file_sha256(args.out_dir / "raw.npz")
    torch.save(
        {"coefficients_raw": torch.tensor(coeff), "model_digest": ck["model_digest"]},
        args.out_dir / "columns.pt",
    )
    (args.out_dir / "audit.json").write_text(json.dumps(_clean(result), allow_nan=False, indent=2))
    print(diag, flags)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "checkpoint", "zz", "out-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--readout", choices=("sds", "full"), default=None)
    for name, v in (
        ("chains", 32),
        ("samples", 128),
        ("burn-in", 64),
        ("thin", 4),
        ("weak-draws", 128),
        ("repeat", 0),
        ("pilot-draws", 0),
    ):
        p.add_argument("--" + name, type=int, default=v)
    a = p.parse_args()
    if (
        min(a.burn_in, a.repeat, a.pilot_draws) < 0
        or a.thin < 1
        or a.weak_draws < 1
        or a.samples < 4
        or a.samples % 2
        or a.chains < 4
    ):
        p.error("invalid budget")
    if a.out_dir.exists() or a.out_dir.is_symlink():
        raise FileExistsError(a.out_dir)
    run(a)


if __name__ == "__main__":
    main()
