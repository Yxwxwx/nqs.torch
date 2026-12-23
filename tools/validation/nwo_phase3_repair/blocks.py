"""Independent fixed-snapshot controls for the [T,Z0,F] blocks. Diagnostic only.

Stream HT support rather than the sector. At most one Q-network pass on this
support. Computing exact Kzz is optional and separately priced. Preserves raw
groups, candidate energy and both witness directions. Never enables a refresh.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.linalg import eigh

from nqs_torch.estimator import QProjectedFamily
from nqs_torch.local_energy import anchor_action_on_rows
from tools.validation.nwo_phase0.common import model_parameter_digest
from tools.validation.nwo_phase2.cases import build_case_spin_heads, load_case_bundle

from .diagnose import _energies, _sha


@torch.no_grad()
def contract(H, ref, anchor, q, ell, *, chunk=512, exact_zz=False):
    dev = ref.device

    def clock():
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        return perf_counter()

    start = clock()
    ids = ref.ht_keys
    if not torch.isin(anchor.keys, ids, assume_unique=True).all():
        raise ValueError("anchor support outside HT")
    m = anchor.n_roots
    ktd = ref.A.new_zeros((ref.p, 2 * m))
    szf = ref.A.new_zeros((m, m))
    for i, keys in enumerate(ids.split(chunk)):
        x = ref.space.index.unrank(keys.cpu()).to(dev)
        z = anchor.lookup(ref.space, x)
        f = q.amplitude(x, log_scale=ell.reshape(1, m))
        ktd += ref.B[i * chunk : i * chunk + len(keys)].mH @ torch.cat((z, f), 1)
        szf += z.mH @ f
    szz = anchor.values.mH @ anchor.values
    data = {"K_TD": ktd, "S_ZF": szf, "S_ZZ": szz, "A": ref.A}
    split = clock()
    if exact_zz:
        kzz = torch.zeros_like(szz)
        for i, keys in enumerate(anchor.keys.split(chunk)):
            x = ref.space.index.unrank(keys.cpu()).to(dev)
            hz, _ = anchor_action_on_rows(
                H, anchor.keys, anchor.values, x, chunk_size=min(chunk, 128)
            )
            kzz += anchor.values[i * chunk : i * chunk + len(keys)].mH @ hz
        torch.testing.assert_close(kzz, kzz.mH, atol=1e-9, rtol=1e-10)
        data["K_ZZ"] = kzz
    return {k: v.cpu().numpy() for k, v in data.items()}, dict(
        support_rows=len(ids),
        anchor_rows=len(anchor.keys),
        forward_seconds=split - start,
        kzz_seconds=clock() - split,
    )


def replace(s, k, d, c, mode):
    """Keep K-cS coupled whenever only the exact overlap is available."""
    p, m = len(d["A"]), len(d["S_ZZ"])
    if mode == "orthogonal":
        # R=F-Z L.  Keep the empirical R-R Gram, center the energy in
        # this gauge, and impose exact Z^H R=0. The new Gram is PSD.
        projection = np.linalg.solve(d["S_ZZ"], d["S_ZF"])
        rot = np.eye(p + 2 * m, dtype=s.dtype)
        rot[p : p + m, p + m :] = -projection
        inv = np.eye(p + 2 * m, dtype=s.dtype)
        inv[p : p + m, p + m :] = projection
        dd = {**d, "S_ZF": np.zeros_like(projection), "K_TD": d["K_TD"] @ rot[p:, p:]}
        sg, kg = replace(rot.conj().T @ s @ rot, rot.conj().T @ k @ rot, dd, c, "combined")
        return inv.conj().T @ sg @ inv, inv.conj().T @ kg @ inv
    s = s.copy()
    h = k - c * s
    z, f = slice(p, p + m), slice(p + m, None)
    if mode in ("overlap", "anchor", "combined"):
        s[:, z, z] = d["S_ZZ"]
        if "K_ZZ" in d:
            h[:, z, z] = d["K_ZZ"] - c * d["S_ZZ"]
    if mode == "combined":
        s[:, z, f] = d["S_ZF"]
        s[:, f, z] = d["S_ZF"].conj().T
        h[:, :p, p:] = d["K_TD"]
        h[:, p:, :p] = d["K_TD"].conj().T
    return s, h + c * s


def independent_projection(s, k, p, worst, shifts):
    """No selection on these panels. Require a stable Gram on all retained groups."""

    def score(sl):
        g = s[sl, p:, p:].mean(0)
        h = k[sl, p:, p:].mean(0)
        g = (g + g.conj().T) / 2
        ev = np.linalg.eigvalsh(g)
        if ev[0] <= 1e-10 * ev[-1]:
            return None
        return float(
            eigh((h + h.conj().T) / 2, g, eigvals_only=True, subset_by_index=(0, 0))[0] - worst
        )

    base = score(slice(None))
    idx = np.arange(len(s))
    halves = [score(slice(None, len(idx) // 2)), score(slice(len(idx) // 2, None))]
    loo = [score(idx != i) for i in idx]
    if base is None or None in halves + loo:
        return {"status": "unresolved_gram", "half_unshifted": halves}
    se = float(np.std(loo) * np.sqrt(len(loo) - 1))
    return {
        "status": "estimated",
        "conditional_jackknife_se_Eh": se,
        "unshifted_margin_Eh": base,
        "half_unshifted_Eh": halves,
        "unshifted_loo_Eh": loo,
        "candidate_margins_Eh": [base + t for t in shifts],
        "min_over_half_and_loo_Eh": [min(halves + loo) + t for t in shifts],
    }


def analyze(raw, d, shifts, role="A2"):
    p = len(d["A"])
    c = float(raw["E_old"].mean())
    worst = float(raw["E_proposed"].max())
    out = {}
    for mode in ("original", "overlap", "anchor", "combined", "orthogonal"):
        if mode == "orthogonal" and np.linalg.cond(d["S_ZZ"]) > 1e10:
            out[mode] = {"status": "singular_anchor"}
            continue
        if mode == "overlap":
            ctrl = {k: v for k, v in d.items() if k != "K_ZZ"}
        else:
            ctrl = d
        if mode == "anchor" and "K_ZZ" not in d:
            continue
        s, k = replace(raw["S_" + role], raw["K_" + role], ctrl, c, mode)
        report = {}
        for half, sl in (("half1", slice(None, len(s) // 2)), ("half2", slice(len(s) // 2, None))):
            w = raw["direction_" + half]
            sub = sl if role == "A2" else slice(None)
            sv, kv = s[sub, p:, p:], k[sub, p:, p:]
            g = sv.mean(0)
            ev = np.linalg.eigvalsh((g + g.conj().T) / 2)
            val = _energies(sv, kv, w)
            val["gram_min"] = float(ev[0])
            if ev[0] <= 1e-10 * ev[-1]:
                val["status"] = "unresolved_gram"
            elif role == "A2":
                mk = kv.mean(0)
                e, basis = eigh(
                    (mk + mk.conj().T) / 2, (g + g.conj().T) / 2, subset_by_index=(0, 0)
                )
                val["refit_margin_Eh"] = [float(e[0] - worst + t) for t in shifts]
                new_sv, new_kv = replace(raw["S_V"], raw["K_V"], ctrl, c, mode)
                witness = _energies(new_sv[:, p:, p:], new_kv[:, p:, p:], basis)
                val["refit_V"] = witness
                if "energies_Eh" in witness:
                    val["refit_V_margin_Eh"] = [
                        witness["energies_Eh"][0] - worst + t for t in shifts
                    ]
            if "energies_Eh" in val:
                val["margin_Eh"] = [val["energies_Eh"][0] - worst + t for t in shifts]
            report[half] = val
        if role == "V":
            report["independent_projection"] = independent_projection(s, k, p, worst, shifts)
        if "columns_joint" in raw:
            report["joint_fixed"] = _energies(s, k, raw["columns_joint"])
        out[mode] = report
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("inputs", "checkpoint", "diagnostic", "out-dir"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--exact-zz", action="store_true", help="Extra sparse HZ work on all anchor keys"
    )
    p.add_argument(
        "--reuse-zz",
        type=Path,
        help="Prior blocks output directory with identical anchor and input digests",
    )
    args = p.parse_args()
    if args.exact_zz and args.reuse_zz:
        p.error("choose --exact-zz or --reuse-zz")
    if args.chunk <= 0 or args.out_dir.exists() or args.out_dir.is_symlink():
        raise ValueError("Need positive chunk and a fresh output path")
    info = json.loads((args.diagnostic / "diagnose.json").read_text())
    if info["identity"]["checkpoint_sha256"] != _sha(args.checkpoint):
        raise ValueError("wrong checkpoint")
    with np.load(args.diagnostic / "raw_moments.npz", allow_pickle=False) as f:
        raw = dict(f)
    if not {"direction_half1", "direction_half2", "E_proposed"} <= raw.keys():
        raise ValueError("requires two identified directions and proposed energies")
    dev = torch.device(args.device)
    spec, _, h, ref, z, _ = load_case_bundle(args.inputs, device=dev)
    data = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if (data["reference_digest"], data["anchor_digest"]) != (ref.digest, z.digest):
        raise ValueError("wrong reference")
    fam = build_case_spin_heads(
        h.space, spec, data["seed"], width=data["width"], sets=data["sets"], device=dev
    )
    fam.load_state_dict(data["model_state_dict"])
    fam.eval()
    if model_parameter_digest(fam) != info["identity"]["model_digest"]:
        raise ValueError("wrong model")
    d, cost = contract(
        h,
        ref,
        z,
        QProjectedFamily(fam, ref),
        data["log_scales"].to(dev),
        chunk=args.chunk,
        exact_zz=args.exact_zz,
    )
    if args.reuse_zz:
        src = json.loads((args.reuse_zz / "blocks.json").read_text())
        if (
            src["anchor_digest"] != z.digest
            or src["hamiltonian_digest"] != ref.hamiltonian_digest
            or not src["exact_zz"]
            or src["blocks_sha256"] != _sha(args.reuse_zz / "blocks.npz")
        ):
            raise ValueError("Kzz provenance mismatch")
        with np.load(args.reuse_zz / "blocks.npz", allow_pickle=False) as other:
            np.testing.assert_allclose(other["S_ZZ"], d["S_ZZ"], rtol=1e-9, atol=1e-11)
            d["K_ZZ"] = other["K_ZZ"]
        cost["reused_sha256"] = src["blocks_sha256"]
    result = {
        "scope": "original directions plus A2 refit checked on V, no gate override",
        "identity": info["identity"],
        "raw_moments_sha256": _sha(args.diagnostic / "raw_moments.npz"),
        "compute_device": str(dev),
        "cost": cost,
        "exact_zz": "K_ZZ" in d,
        "anchor_digest": z.digest,
        "hamiltonian_digest": ref.hamiltonian_digest,
        "candidate_shifts_Eh": info["candidate_shifts_Eh"],
    }
    for role in ("A2", "V"):
        result[role] = analyze(raw, d, info["candidate_shifts_Eh"], role=role)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.out_dir / "blocks.npz", **d)
    result["blocks_sha256"] = _sha(args.out_dir / "blocks.npz")
    (args.out_dir / "blocks.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
