"""Fixed-ray derivative audit and paired minimum-residual controls, no parameter updates."""

import json

import torch

from tools.validation.ipi_phase6.seal import digest
from tools.validation.ipi_ppp.first_jet import ROOT, physical, project, residual


def raw(folder, name, sha):
    path = folder / f"{name}.pt"
    assert digest(path) == sha
    return torch.load(path, map_location="cpu", weights_only=True)


def historical(job):
    folder = ROOT / "sai" / job / "out"
    events = json.loads((folder / "log.json").read_bytes())["events"]
    panels = [raw(folder, f"panel{i}", r["sha"]) for i, r in enumerate(events[:8])]
    directions = []
    for d in panels:
        v = d["ray"]
        s = d["gram"][0, : len(v)]
        ray = v / (s @ v / s[0])
        ray[0] -= 1
        directions.append(ray)
    cols = torch.stack(directions)
    rows = []
    for d in panels:
        k = d["k"]
        s = d["gram"][: len(k), : len(k)]
        a = (k - s * (k[0, 0] / s[0, 0])) / s[0, 0]
        vmc = 2 * cols @ a[:, 0]
        slope = cols @ (a[:, 0] + a[0])
        curvature = ((cols @ a) * cols).sum(1)
        norm = 1 + 2 * (cols @ s[0]) / s[0, 0] + ((cols @ s) * cols).sum(1) / s[0, 0]
        rows.append(torch.stack([vmc, slope, curvature, (slope + curvature) / norm]))
    data = torch.stack(rows, dim=2)
    torch.testing.assert_close(
        data[3].T,
        torch.tensor(
            json.loads((ROOT / "geometry.json").read_bytes())["0" if job == "3874868" else "6"][
                "replay"
            ],
            dtype=data.dtype,
        ),
        atol=1e-9,
        rtol=1e-8,
    )

    def average(mask):
        return data[:, mask].mean(1)

    eye = torch.eye(8, dtype=torch.bool)
    off = average(~eye)
    jk = torch.stack(
        [
            average(~eye & (torch.arange(8) != i)[:, None] & (torch.arange(8) != i)[None, :])
            for i in range(8)
        ]
    )
    return dict(
        train=average(eye).tolist(),
        held=off.tolist(),
        se=((7 / 8) * (jk - jk.mean(0)).square().sum(0)).sqrt().tolist(),
        components=["vmc", "symmetric_slope", "quadratic", "finite"],
        values=data.tolist(),
    )


def frozen():
    folder = ROOT / "sai/3874878/out"
    d = {
        r["key"]: raw(folder, r["key"], r["sha"])
        for r in json.loads((folder / "log.json").read_bytes())["events"]
    }
    result = {}
    for arm, entry in json.loads((ROOT / "frozen.json").read_bytes()).items():
        columns = [0] + [x + 1 for x in entry["indices"]]
        q, h = (d["train"][z][:, columns] for z in ("q", "h"))
        r, a = residual(q, h)
        delta, rank = project(a, -r)
        mu = q[:, 0] @ q[:, 1:] / q[:, 0].square().sum()
        mr = torch.cat(((1 - mu @ delta).view(1), delta))
        signed = q.new_tensor(entry["coeff"])
        signed = signed / (signed[0] + mu @ signed[1:])
        item = {"mr_coeff": mr.tolist(), "rank": rank}
        for key, panel in d.items():
            u, v = (panel[z][:, columns] for z in ("q", "h"))
            rr, aa = residual(u, v)
            item[key] = {"parent": float(rr.norm())}
            for name, c in (("signed", signed), ("mr", mr)):
                val = physical(u @ c, v @ c, panel["x"])
                val["linear"] = float((rr + aa @ c[1:]).norm())
                item[key][name] = val
        result[arm] = item
    return result


if __name__ == "__main__":
    torch.set_num_threads(4)
    for job in ("3874868", "3874869"):
        val = historical(job)
        (ROOT / f"{job}-terms.json").write_text(json.dumps(val))
        print(job, val["train"], val["held"], val["se"])
    (ROOT / "rays.json").write_text(json.dumps(frozen(), allow_nan=False))
