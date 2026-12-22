"""One archived failed attempt, nested neural directions and shadow half steps."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..ipi_phase5.confirm import witness
from ..ipi_phase5.judge import Reconstruction, load, verify
from ..ipi_phase5.model import Vibronic
from ..ipi_phase5.path import Panel
from ..ipi_phase5.run import sha
from ..ipi_phase5.step import coordinates, distance, gram_eigen, measure, normed
from ..ipi_phase5.transport import Settings, Transport
from .features import choose, displacements, image, remove, split


def extra(path, net, residual, arm):
    from importlib import import_module

    head = import_module("plan.ipi-phase5-repair.backflow").ActiveNet
    s = path.sector
    f = net.phonon.cpu().numpy()
    D, K, err = displacements(f, s.hp, 6, 3)
    rng = np.random.default_rng(52737)
    random = np.random.default_rng(int(arm) if arm.isnumeric() else 0)
    cols = []
    eig, U = np.linalg.eigh(s.J.toarray())
    for p in (1, -1):
        original = image(split(s, np.column_stack([f, path.Y]), p))
        d = choose(split(s, D, p), original, residual, 6)
        fixed = image(split(s, D, p))
        k = choose(split(s, K, p), fixed, residual, 6)
        if arm.isnumeric():
            k = np.linalg.qr(remove(fixed, split(s, random.normal(size=k.shape), p)))[0]
        B = U[:, eig * p * s.sign > 0]
        for j, y in enumerate(np.column_stack([d, k]).T):
            model = head(s, rng, 4, True)
            if arm == "old" or (arm == "D" and j >= d.shape[1]):
                continue
            # Orthogonal coordinates of the 93-parameter linearization, no free CSF columns.
            left = image(B.T @ model.j0)
            cols.append((s.Z @ (B @ left), y))
    return cols, err


class Augment:
    def __init__(self, net, cols):
        self.net = net
        self.n = len(net.parameters_flat())
        self.b = net.anchor.new_zeros(sum(u.shape[1] for u, v in cols))
        self.cols = [
            (torch.as_tensor(u, device=self.b.device), torch.as_tensor(v, device=self.b.device))
            for u, v in cols
        ]

    def parameters_flat(self):
        return torch.cat((self.net.parameters_flat(), self.b))

    def install(self, p):
        self.net.install(p[: self.n])
        self.b = p[self.n :]

    def evaluate(self, ids, jac=False):
        x, j, lift = self.net.evaluate(ids, jac)
        if self.cols:
            i, n = divmod(ids, len(self.net.phonon))
            a = torch.cat([u[i] * v[n, None] for u, v in self.cols], 1)
            x = x + a @ self.b
            if jac:
                j = torch.cat((j, a), 1)
        return x, j, lift


def setup(folder, arm):
    row = verify(folder)
    obj = Reconstruction(folder, row)
    path = obj.path
    start = load(folder / "blocked.pt")["start"]
    end = min(1.0, start["tau"] + start["h"])
    assert isinstance(obj.net, Vibronic)
    net = obj.net.to("cuda")
    net.install(start["p"].cuda())
    panel = Panel.exact(path, "cuda").connect(end)
    q, h, e, rho = measure(net, panel)
    inv = np.searchsorted(panel.ids, obj.rep)
    r = np.zeros(path.width)
    mask = obj.phase != 0
    r[mask] = ((h - e * q) / panel.weight.sqrt()).cpu().numpy()[inv[mask]] * obj.phase[mask]
    cols, err = extra(path, net, r.reshape(400, -1), arm)
    aug = Augment(net, cols)
    assert torch.equal(measure(aug, panel)[0], q)
    return (
        path,
        aug,
        start,
        end,
        panel,
        dict(start=start["tau"], end=end, rho=rho, anchor_error=err, added=len(aug.b)),
    )


@torch.no_grad()
def run(folder, arm, out):
    tick = perf_counter()
    path, net, start, end, panel, record = setup(folder, arm)
    p = net.parameters_flat()
    events = []
    tr = Transport(
        path,
        net,
        Settings(),
        12031,
        lambda event, **kw: events.append(dict(event=event, **kw)),
        lambda: None,
    )
    setattr(panel, "tau", end)
    tr.full = panel
    t = start["tau"]
    mid = (t + end) / 2
    states = [p]
    for name, x, a, b in [("coarse", p, t, end), ("half", p, t, mid), ("fine", None, mid, end)]:
        old = x if x is not None else states[-1]
        y, info = tr.segment(old, a, b)
        states.append(y)
        net.install(y)
        q, h, e, rho = measure(net, panel)
        test = witness(panel, q, h, e)
        record[name] = dict(**info, witness=test)
    z = q
    net.install(states[1])
    full = measure(net, panel)[0]
    net.install(p)
    q = measure(net, panel)[0]
    gap = float(distance(z, full))
    agree = gap <= 0.01 and float((z @ q) ** 2) >= 0.9
    check = start["risk"] or record["coarse"].get("overlap", 0) < 0.97
    ok = record["coarse"]["ok"] and (
        not check or (agree and record["half"]["ok"] and record["fine"]["ok"])
    )
    torch.cuda.synchronize()
    record.update(
        arm=arm,
        id=folder.name,
        risk=check,
        accepted=ok,
        distance=gap,
        events=events,
        cost=tr.cost,
        seconds=perf_counter() - tick,
        peak=torch.cuda.max_memory_allocated(),
    )
    torch.save([v.cpu() for v in states], out / "states.pt")
    (out / "fork.json").write_text(json.dumps(record))
    (out / "seal.json").write_text(json.dumps({f.name: sha(f) for f in out.iterdir()}))
    print(folder.name, arm, record["coarse"], ok, flush=True)


@torch.no_grad()
def post(folder, arm, out):
    for key, value in json.loads((out / "seal.json").read_text()).items():
        assert sha(out / key) == value
    from ..ipi_phase5.judge import Reference

    path, net, start, end, panel, record = setup(folder, arm)
    ref = Reference()
    _, roots, s = ref.intermediate(path.sign, True, end)
    sw = panel.weight.sqrt()
    truth = sw * torch.as_tensor(
        (s.Z @ roots[:, path.k].reshape(s.shape)).ravel()[panel.ids], device="cuda"
    )
    x, j, _ = net.evaluate(panel.ids, True)
    q = normed(x * sw)
    chord = truth - q * (truth @ q)
    j.mul_((sw / (sw * x).norm())[:, None])
    j.addr_(q, q @ j, alpha=-1)

    def projection(mat):
        v, sing = coordinates(mat, *gram_eigen(mat), 1e-5)
        return mat @ (v / sing)

    n = len(net.b)
    if n:
        a = j[:, -n:]
        prev = projection(j[:, :-n])
        loss = float((a - prev @ (prev.T @ a)).square().sum() / a.square().sum())
        del prev
    else:
        loss = 0.0
    u = projection(j)
    capture = float((u.T @ chord).square().sum() / (chord @ chord))
    del u, j
    from ..ipi_phase5.step import direction

    step = direction(net, panel)
    z = normed(q + min(1.0, 0.15 / step.info["move"]) * step.v)
    h = sw * panel.action(z / sw)
    info = dict(capture=capture, novel=loss, ideal=float((h - z * (z @ h)).norm()))
    for key, index in [("full", 1), ("fine", 3)]:
        net.install(load(out / "states.pt")[index].cuda())
        z = measure(net, panel)[0]
        info[key + "_F"] = float((truth @ z) ** 2)
    (out / "audit.json").write_text(json.dumps(info))
    print(info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("arm")
    parser.add_argument("out", type=Path)
    parser.add_argument("--judge", action="store_true")
    args = parser.parse_args()
    (post if args.judge else run)(args.folder, args.arm, args.out)
