"""Exact repository H-action on W9 only. Check saved direction and optional trial weights."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import eigh

from nqs_torch.estimator import QProjectedFamily
from nqs_torch.local_energy._one_hop import OneHop
from tools.validation.nwo_phase0.common import model_parameter_digest
from tools.validation.nwo_phase2.cases import build_case_spin_heads, load_case_bundle


@torch.no_grad()
def validate(inputs, checkpoint, diagnostic=None, coeff=None):
    spec, _, H, ref, z, _ = load_case_bundle(inputs, device="cpu")
    if spec.case_id != "W9" or ref.space.index.dimension != 15876 or spec.non_enumerative_required:
        raise ValueError("offline W9 only")
    data = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if (data["reference_digest"], data["anchor_digest"]) != (ref.digest, z.digest):
        raise ValueError("wrong reference")
    f = build_case_spin_heads(H.space, spec, data["seed"], width=data["width"], sets=data["sets"])
    f.load_state_dict(data["model_state_dict"])
    if model_parameter_digest(f) != data["model_digest"]:
        raise ValueError("wrong model")
    q = QProjectedFamily(f, ref)
    rows = ref.space.index.unrank(torch.arange(15876, dtype=torch.int64))
    v = torch.cat(
        (
            ref.lookup_T(rows),
            z.lookup(ref.space, rows),
            torch.cat(
                [q.amplitude(x, log_scale=data["log_scales"][None, :]) for x in rows.split(512)]
            ),
        ),
        1,
    )
    # OneHop returns local-unique kets. Explicitly map them to Hilbert ranks.
    acts = []
    for part in rows.split(512):
        op = OneHop.build(H, part, torch.ones(len(part), dtype=torch.float64))
        vx, mhv = op.apply(v[ref.space.index.rank(op.states)], 0.0)
        torch.testing.assert_close(vx, v[ref.space.index.rank(part)])
        acts.append(-mhv)
    hv = torch.cat(acts)
    s = (v.T @ v).numpy()
    k = (v.T @ hv).numpy()
    np.testing.assert_allclose(k, k.T, atol=2e-9, rtol=0)
    np.testing.assert_allclose(k[: ref.p, : ref.p], ref.A.numpy(), atol=1e-9)
    m = spec.n_roots
    summary = {"scope": "W9 offline exact split action only", "model_digest": data["model_digest"]}

    def score(c):
        g = c.T @ s @ c
        eng = c.T @ k @ c
        e = eng.diagonal() / g.diagonal()
        r = (hv.numpy() @ c - v.numpy() @ c * e) / np.sqrt(g.diagonal())
        return {
            "trace_Eh": float(np.linalg.solve(g, eng).trace()),
            "energies_Eh": e.tolist(),
            "residual_mEh": (1000 * np.linalg.norm(r, axis=0)).tolist(),
        }

    _, raw = eigh((k + k.T) / 2, s, subset_by_index=(0, m - 1))
    summary["full_ritz"] = score(raw)
    if coeff is not None:
        summary["frozen_coeff"] = score(
            torch.load(coeff, weights_only=False, map_location="cpu")["coefficients_raw"].numpy()
        )
    if diagnostic:
        report = json.loads((diagnostic / "diagnose.json").read_text())
        if report["identity"]["model_digest"] != data["model_digest"]:
            raise ValueError("wrong diagnostic")
        with np.load(diagnostic / "raw_moments.npz", allow_pickle=False) as zf:
            emax = float(zf["E_proposed"].max())
            ss = s[ref.p :, ref.p :]
            kk = k[ref.p :, ref.p :]
            eig = eigh((kk + kk.T) / 2, ss, eigvals_only=True)
            summary["exact_external_subspace_min_Eh"] = float(eig[0])
            summary["worst_new_energy_Eh"] = emax
            summary["margin_full_projected_Eh"] = [
                float(eig[0] - emax + x) for x in report["candidate_shifts_Eh"]
            ]
            for name in ["half1", "half2"]:
                w = zf["direction_" + name]
                val = (w.T @ kk @ w / (w.T @ ss @ w)).item()
                summary[name] = {
                    "exact_rayleigh_Eh": val,
                    "margin_Eh": [val - emax + x for x in report["candidate_shifts_Eh"]],
                }
            for key in ("columns_tracked", "columns_joint"):
                if key in zf:
                    summary[key] = score(zf[key])
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("inputs", "checkpoint", "diagnostic", "coeff"):
        ap.add_argument("--" + k, type=Path, required=k in {"inputs", "checkpoint"})
    print(json.dumps(validate(**vars(ap.parse_args())), indent=2, allow_nan=False))
