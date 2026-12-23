"""Read-only checkpoint validation with new physical rows and explicit symmetry checks."""

import json
import os
import sys
from importlib import import_module
from pathlib import Path

import torch

from nqs_torch.sampler.vibronic import ProductPanels
from tools.validation.ipi_phase6.seal import digest
from tools.validation.ipi_ppp.continuation import latest
from tools.validation.ipi_ppp.lift import WithHeads, resume
from tools.validation.ipi_ppp.trial import clock


def stats(numer, denom):
    # Each entry is an independent determinant with a conditional tail draw.
    groups = 8
    n = numer.reshape(groups, -1).sum(1)
    d = denom.reshape(groups, -1).sum(1)
    keep = ~torch.eye(groups, device=n.device, dtype=torch.bool)
    jk = n.expand(groups, -1)[keep].view(groups, -1).sum(1) / d.expand(groups, -1)[keep].view(
        groups, -1
    ).sum(1)
    if not torch.isfinite(jk).all():
        raise ArithmeticError("unresolved support")
    return n.sum() / d.sum(), jk.std(correction=0) * (groups - 1) ** 0.5


def measured(op, m, p, core, tau, energy=None):
    (d, le), (y, lv) = p.pools()
    terms = []
    for e, v in zip(d.split(512), y.split(512), strict=True):
        words = torch.cat((core, v))
        unique, idx = torch.unique(words, dim=0, return_inverse=True)
        a, b, el, vib = m.factor_values(e, unique)

        def pair(A, B, idx=idx):
            fixed, tail = B[idx].split((len(core), len(A)))
            return torch.cat((A @ fixed.T, (A * tail).sum(1, keepdim=True)), 1)

        q = pair(a, b)
        h = torch.zeros_like(q)
        for w, A, B in op.factor_actions(e, unique, a, b, el, vib, tau):
            h.add_(pair(A, B), alpha=w)
        image = h * q if energy is None else (h - energy * q).square()
        terms.append(torch.stack([image, q.square()], 2))
    table = torch.cat(terms)
    tail = table[:, -1] * torch.where(y.sum(1) > 2, (-lv).exp(), 0)[:, None]
    return (table[:, :-1].sum(1) + tail) * (-le).exp()[:, None]


def symmetry(op, m, p, tau, sign):
    x = p.joint()[0][:512]
    n = op.n
    x[:128, 2 * n :] = 0
    up, dn, y = x.split(n, 1)
    amp = m.amplitude(x)

    def error(b):
        return float((amp - b).norm() / amp.norm())

    inv = error(
        m.amplitude(torch.cat([up.flip(1), dn.flip(1), y.flip(1)], 1))
        * sign
        * (1 - 2 * (y.sum(1) % 2))
    )
    ph = error(m.amplitude(torch.cat([1 - up, 1 - dn, y], 1)) * sign)
    # Sample bra rows of S+ in the adjacent magnetization sector.
    valid = dn > up
    bra = x[valid.any(1)].clone()
    site = valid.long().argmax(1)[valid.any(1)]
    row = torch.arange(len(site), device=x.device)
    bra[row, site] = 1
    bra[row, n + site] = 0
    rows, i = torch.where(bra[:, :n] > bra[:, n : 2 * n])
    kets = bra[rows]
    ids = torch.arange(len(rows), device=x.device)
    kets[ids, i] = 0
    kets[ids, n + i] = 1
    cum = kets[:, : 2 * n].cumsum(1)
    phase = 1 - 2 * ((cum[ids, n + i - 1] - cum[ids, i]) % 2)
    vals = torch.cat([m.amplitude(z) for z in kets.split(512)])
    spin = float(amp.new_zeros(len(bra)).index_add_(0, rows, vals * phase).norm() / vals.norm())
    # Direct bra rows, no factor contraction, including the phonon boundary.
    x = x[::8]
    diagonal, offsets, kets, values = op.connections(x, tau)
    owners = torch.arange(len(x), device=x.device).repeat_interleave(offsets.diff())
    actual = diagonal * m.amplitude(x)
    actual.index_add_(0, owners, values * torch.cat([m.amplitude(z) for z in kets.split(512)]))
    a, b, el, vib = m.factor_values(x[:, : 2 * n], x[:, 2 * n :])
    pred = torch.zeros_like(actual)
    for w, A, B in op.factor_actions(x[:, : 2 * n], x[:, 2 * n :], a, b, el, vib, tau):
        pred.add_((A * B).sum(1), alpha=w)
    return dict(
        inversion=inv,
        charge=ph,
        spin_raise=spin,
        rows=len(x),
        spin_rows=len(bra),
        action=float((actual - pred).norm() / actual.norm()),
    )


@torch.no_grad()
def main(case, job, seed, index=None, count="8192"):
    t = clock()
    cfg, op, m, _, sampler, _, origin = latest(case)
    folder = Path("runs/ipi_ppp_repair/validation") / job
    log = json.loads((folder / "log.json").read_bytes())
    if index == "last":
        index = None
    if "sha" in log["origin"]:
        m, _, origin = resume(m, origin, log["origin"]["parent"])
    assert log["origin"] == origin and job == log["job"]
    last = (
        max(i for i, ev in enumerate(log["events"]) if "checkpoint" in ev)
        if index is None
        else int(index)
    )
    ev = log["events"][last]
    if index is not None and not ev["accepted"]:
        raise ValueError("paired intermediate comparison requires an accepted segment")
    path = folder / f"step{last}.pt"
    assert digest(path) == ev["checkpoint"]
    state = torch.load(path, weights_only=True, map_location="cuda")
    core = m.profiles.new.y
    tau = state["tau"]
    assert state["cursor"] == ev["next_cursor"] and state["seed"] == log["seed"]
    if "beta" in state:
        import_module("restart").rebind(m, state["beta"], state["theta"])
    else:
        assert digest(folder / "before.pt") == log["initial"]
        before = torch.load(folder / "before.pt", weights_only=True, map_location="cuda")
        if log.get("arm") != "fixed":
            m = WithHeads(m, before["left"], before["right"])
        torch.testing.assert_close(before["theta"], m.theta)
        m.theta.copy_(state["theta"])
    n = int(count)
    if n < 8 or n % 8:
        raise ValueError("expected eight equal observation groups")
    p = ProductPanels(sampler.electronic, sampler.vibration, n, int(seed))
    defects = symmetry(op, m, p, tau, 1 if cfg["target"] == "gs" else -1)
    print(tau, defects, flush=True)
    first = measured(op, m, p, core, tau)
    e, se = stats(*first.T)
    second = measured(op, m, p, core, tau, e)
    r, err = stats(*second.T)
    ess = second.sum(0).square() / second.square().sum(0)
    upper = float((r + 3 * err).sqrt())
    torch.save((first, second), "out/groups.pt")
    data = dict(
        parent=job,
        index=last,
        observations=n,
        job=os.environ["SLURM_JOB_ID"],
        hash=digest(path),
        seed=int(seed),
        tau=tau,
        target=cfg["target"],
        defects=defects,
        energy=float(e),
        se=float(se),
        rho=float(r.sqrt()),
        rho2_per_site=float(r / op.n),
        upper=upper,
        ess=ess.tolist(),
        local_pass=bool(
            upper <= 0.004
            and ess.min() >= 32
            and max(defects[k] for k in ("charge", "inversion", "spin_raise", "action")) < 1e-8
        ),
        seconds=clock() - t,
        peak=torch.cuda.max_memory_allocated(),
    )
    Path("out/log.json").write_text(json.dumps(data, allow_nan=False))
    print(data, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
