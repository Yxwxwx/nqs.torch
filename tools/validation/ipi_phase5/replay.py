"""Post-seal analysis of full-space residuals, branch ablations and retraction error."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .judge import Reconstruction, Reference, load, verify
from .model import Vibronic
from .path import Panel
from .step import coordinates, distance, gram_eigen, lift, normed, signed


@torch.no_grad()
def replay(folder, ref, device):
    row = verify(folder)
    reconstruction = Reconstruction(folder, row)
    path = reconstruction.path
    assert isinstance(reconstruction.net, Vibronic)
    net = reconstruction.net.to(device)
    rejected = load(folder / "blocked.pt")
    prev = rejected["start"]
    dest = min(1.0, prev["tau"] + prev["h"])
    start = load(folder / "initial.pt")["p"]
    for label, p, tau in [
        ("anchor", start, 0.125),
        ("before", prev["p"], dest),
        ("blocked", rejected["trial"], dest),
    ]:
        net.install(p.to(device))
        panel = Panel.exact(path, device).connect(tau)
        assert np.array_equal(panel.union, panel.ids)
        _, roots, s = ref.intermediate(path.sign, True, tau)
        sample = (s.Z @ roots[:, path.k].reshape(s.shape)).ravel()[panel.ids]
        sw = panel.weight.sqrt()
        truth = sw * torch.as_tensor(sample, device=device)
        x, j, basis = net.evaluate(panel.ids, True)
        assert j is not None and basis is not None
        q = normed(x * sw)
        if q @ truth < 0:
            truth = -truth
        chord = truth - q * (truth @ q)
        j.mul_((sw / (x * sw).norm())[:, None])
        j.addr_(q, q @ j, alpha=-1)

        def apply(y):
            w = sw if y.ndim == 1 else sw[:, None]
            return w * panel.action(y / w)

        h = apply(q)
        e = q @ h
        r = h - e * q
        b = apply(j) - e * j
        a = basis.size(1)
        cols = torch.arange(j.size(1), device=device)
        for drop, keep in [
            ("none", cols),
            ("G", cols[a:]),
            ("F", torch.cat((cols[:a], cols[-497:]))),
            ("scalar", cols[:-497]),
        ]:
            t = j[:, keep]
            action = b[:, keep]
            val, vec, rowwise = gram_eigen(t)
            v, sing = coordinates(t, val, vec, rowwise, 1e-5)
            right = v / sing
            target = right.T @ (t.T @ chord)
            capture = float((target @ target) / (chord @ chord))
            d, _, info = signed(t, action, r, True, 1e-5)
            z = normed(q + t @ d)
            hz = apply(z)
            pre_dp = torch.zeros(j.size(1), device=device, dtype=q.dtype)
            pre_dp[keep] = d
            update = lift(basis, pre_dp)
            proj = right @ (target / (q @ truth))
            fit = normed(q + t @ proj)
            hfit = apply(fit)
            info.update(
                id=row["id"],
                point=label,
                drop=drop,
                tau=tau,
                pre=float(r.norm()),
                displacement=float((t @ d).norm()),
                capture=capture,
                net_motion=float(update.norm()),
                tangent_rho=float((hz - z * (z @ hz)).norm()),
                chord_rho=float((hfit - fit * (fit @ hfit)).norm()),
                remaining=float(distance(truth, z)),
                F=float((q @ truth) ** 2),
            )
            if drop == "none":
                info["param_delta"] = {
                    k: float(torch.cat([p[lo:hi] - start[lo:hi]]).norm())
                    for k, lo, hi in [("G", 0, 2634), ("F", 2634, 5268), ("scalar", 5268, 5765)]
                }
                for shift in [1e-4, 1e-5, 1e-6]:
                    lim = val[-1] * shift**2
                    lift_step = vec @ ((vec.T @ (t.T @ (z - q))) / (val + lim))
                    info[f"ridge_{shift}"] = dict(
                        relative_error=float(
                            (t @ lift_step - (z - q * (q @ z))).norm() / distance(q, z)
                        ),
                        parameter_norm=float(lift_step.norm()),
                    )
            print(json.dumps(info), flush=True)
            del t, action, val, vec, v, sing, right
        del j, b


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", type=Path, nargs="+")
    args = ap.parse_args()
    for f in args.folders:
        verify(f)
    ref = Reference()
    for f in args.folders:
        replay(f, ref, "cuda")
