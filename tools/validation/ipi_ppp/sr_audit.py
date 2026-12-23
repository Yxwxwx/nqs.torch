"""Cluster-deletion audit of archived common-coordinate force and metric panels."""

import csv
import json
from functools import lru_cache
from itertools import permutations
from pathlib import Path

import torch

from tools.validation.ipi_phase6.seal import digest
from tools.validation.ipi_ppp.causal_forms import centered, whiten

ROOT = Path("logs/ipi_ppp_repair5")


def inverse(metric):
    f, _ = whiten(metric)
    return f @ f.T


def geometry(data, n):
    w = data["weights"]
    w = w / w.sum()
    j = data["features"]
    d = data["rows"]
    up, down = d.chunk(2, 1)
    q = (up + down).double() - 1
    gauge = torch.arange(j.shape[1], 0, -1, dtype=j.dtype).sqrt()
    gauge[1:] *= 2
    torch.testing.assert_close(j @ gauge, q.sum(1).square(), atol=1e-12, rtol=0)
    y = (j - w @ j) * w.sqrt()[:, None]
    _, sv, v = torch.linalg.svd(y, full_matrices=False)
    assert sv[-1] < sv[0] * 1e-12 and sv[-2] > sv[0] * 1e-6
    assert abs(float(v[-1] @ gauge / gauge.norm())) > 1 - 1e-10
    centered_v = data["coulomb"] - w @ data["coulomb"]
    fit = torch.linalg.lstsq(y, centered_v * w.sqrt(), driver="gelsd", rcond=1e-10).solution
    err = (y @ fit - centered_v * w.sqrt()).square().sum() / (w @ centered_v.square())
    s = data["s"]
    a, b = s[:n, :n], s[n:, n:]
    angles = torch.linalg.svdvals(whiten(a)[0].T @ s[:n, n:] @ whiten(b)[0])
    extra = b - s[n:, :n] @ inverse(a) @ s[:n, n:]
    return dict(
        gauge=gauge.tolist(),
        sv=sv.tolist(),
        coverage=float(1 - err),
        cos=angles.tolist(),
        new=int((torch.linalg.eigvalsh(extra) > 1e-6 * torch.linalg.eigvalsh(b)[-1]).sum()),
        ess=float(data["ess"]),
        largest=float(data["largest"]),
    )


def compare(data, idx):
    matrix = torch.stack([a["s"][idx][:, idx] for a in data])
    gradients = torch.stack([a["force"][idx] for a in data])
    gs = gradients[:8]
    ms = torch.stack([inverse(s) for s in matrix])
    direct = -(ms[:8] @ gs.unsqueeze(-1)).squeeze(-1)
    common = -gs @ ms[8].T
    checks = []
    for directions in direct, common:
        c = gs @ directions.T
        torch.testing.assert_close(c.mean(), gs.mean(0) @ directions.mean(0), atol=1e-10, rtol=1e-9)
        checks.append([float(c.diag().mean()), float((c.sum() - c.trace()) / 56), float(c.mean())])
    assert checks[-1][-1] <= 1e-10

    @lru_cache(None)
    def combine(pool):
        g = sum(data[x]["gram"] for x in pool)
        h = sum(data[x]["h"] for x in pool)
        s, f, _ = centered(g, h)
        return inverse(s[idx][:, idx]), f[idx]

    samples = {}

    def calc(ids):
        out = []
        for a, b, c in permutations(ids, 3):
            pool = tuple(i for i in ids if i not in (a, b, c))
            mp, gp = combine(pool)
            f = gs[a]
            d = torch.stack((-f, direct[a], -ms[b] @ f, -mp @ f, -ms[a] @ gp))
            rad = ((d @ matrix[8]) * d).sum(1).sqrt()
            if not (rad > 0).all():
                raise ArithmeticError("zero physical direction")
            slopes = d @ gs[c]
            out.append(
                torch.stack((slopes, slopes * 0.03 / rad, rad, (f @ mp @ gs[b]).expand_as(rad)))
            )
            if a == 0 and b == 1 and c == 2 and len(ids) == 8:
                samples.update(
                    d=d,
                    radius=rad,
                    metric=matrix[8],
                    calibrated=d * (0.03 / rad[:, None]),
                    test=gs[c],
                    idx=idx,
                )
        return torch.stack(out).mean(0)

    mean = calc(tuple(range(8)))
    jk = torch.stack([calc(tuple(i for i in range(8) if i != k)) for k in range(8)])
    se = (7 / 8 * (jk - jk.mean(0)).square().sum(0)).sqrt()
    return mean, se, checks, samples


def main():
    torch.set_num_threads(4)
    rows = []
    detail = {}
    for stage, job in [(0, "3874868"), (6, "3874869")]:
        folder = ROOT / "sai" / job / "out"
        log = json.loads((folder / "log.json").read_bytes())
        data = []
        for j, record in enumerate(log["events"]):
            path = folder / f"panel{j}.pt"
            assert digest(path) == record["sha"]
            data.append(torch.load(path, map_location="cpu", weights_only=True))
        n = len(data[0]["ray"]) - 1
        rays = torch.stack([d["ray"] for d in data[:8]])
        table = []
        for entry in data[:8]:
            s = entry["gram"][: n + 1, : n + 1]
            k = entry["k"]
            table.append((rays @ k * rays).sum(1) / (rays @ s * rays).sum(1) - k[0, 0] / s[0, 0])
        change = torch.stack(table)
        if stage == 0:
            ref = json.loads(Path("logs/ipi_ppp_repair4/sai/3874335/out/log.json").read_bytes())
            torch.testing.assert_close(
                change.T,
                torch.tensor([d["delta"] for d in ref["pool_tests"]], dtype=torch.double),
                rtol=1e-8,
                atol=1e-10,
            )
        detail[stage] = dict(replay=change.tolist(), geo=[geometry(d, n) for d in data[:8]])
        for key, idx in [
            ("old", torch.arange(n)),
            ("charge", torch.arange(n, n + 30)),
            ("joint", torch.arange(n + 30)),
        ]:
            mean, se, checks, sample = compare(data, idx)
            detail[stage][key] = checks
            print(stage, key, checks, mean[1].tolist(), flush=True)
            torch.save(sample, ROOT / f"d{stage}-{key}.pt")
            for j, method in enumerate(("force", "AA", "BA", "PA", "AP")):
                rows.append(
                    dict(
                        job=job,
                        stage=stage,
                        block=key,
                        direction=method,
                        slope_eV=float(mean[0, j]),
                        slope_se=float(se[0, j]),
                        matched_eV=float(mean[1, j]),
                        matched_se=float(se[1, j]),
                        raw_length=float(mean[2, j]),
                        cross_power=float(mean[3, j]),
                        cross_se=float(se[3, j]),
                    )
                )
    (ROOT / "geometry.json").write_text(json.dumps(detail, allow_nan=False))
    with (ROOT / "sr_cross.csv").open("w") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
