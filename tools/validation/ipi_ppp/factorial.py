"""Matched optical factorial. R denotes two NEW maps, keeping the accepted head."""

import sys

import torch
from torch import nn

from tools.validation.ipi_phase6.seal import digest
from tools.validation.ipi_ppp.causal import ROOT, initial, panels, protocol, save, snapshot
from tools.validation.ipi_ppp.continuation import latest
from tools.validation.ipi_ppp.ground_charge import ChargeFactors
from tools.validation.ipi_ppp.lift import WithHeads, resume
from tools.validation.ipi_ppp.trial import clock


class Joint(ChargeFactors, nn.Module):
    def __init__(self, base):
        super().__init__()
        self.source = base
        self.n_electronic = base.n_electronic
        self.size = len(base.theta)
        self.theta = nn.Parameter(
            torch.cat((base.theta.detach(), base.theta.new_zeros(self.n_electronic // 2)))
        )
        base.requires_grad_(False)

    def coefficients(self):
        return self.theta[self.size :]

    def amplitude(self, x, theta=None):
        t = self.theta if theta is None else theta
        f = self.features(x[:, : self.n_electronic])
        return self.source.amplitude(x, t[: self.size]) * (f @ t[self.size :]).exp()

    def factor_values(self, d, y):
        self.source.theta.copy_(self.theta[: self.size])
        return super().factor_values(d, y)

    def chart(self, indices=None):
        self.source.theta.copy_(self.theta[: self.size])
        return Jet(self, indices)


class Jet:
    def __init__(self, m, indices):
        self.m = m
        self.theta = m.theta.detach().clone()
        self.indices = (
            torch.arange(len(self.theta), device=self.theta.device) if indices is None else indices
        )
        self.base = m.source.chart()
        self.eta = self.theta[m.size :]

    def __call__(self, x):
        d, y = x.split((self.m.n_electronic, x.shape[1] - self.m.n_electronic), 1)
        j = self.m.features(d)
        a = self.base(x) * (j @ self.eta).exp()[:, None]
        val = torch.cat((a, a[:, :1] * j), 1)
        return torch.cat((val[:, :1], val[:, 1:][:, self.indices]), 1)


def load_parent(cfg):
    config, op, source, _, old, _, origin = latest("opt")
    base, state, origin = resume(source, origin, "3872545")
    assert (
        origin["sha"] == cfg["parents"]["optical"]
        and state["tau"] == cfg["physics"]["optical_start"]
    )
    path = ROOT / "inputs/new_heads.pt"
    assert digest(path) == cfg["parents"]["R"]
    new = torch.load(path, map_location="cuda", weights_only=True)
    x = panels(old, cfg["optical"]["pilot"], 512).joint()[0]
    reference = base.amplitude(x)
    model = WithHeads(base, new["left"], new["right"])
    model.share_features = True
    torch.testing.assert_close(model.theta, new["theta"])
    m = Joint(model)
    torch.testing.assert_close(reference, m.amplitude(x), rtol=1e-11, atol=1e-14)
    jac = m.chart()(x)
    torch.testing.assert_close(reference, jac[:, 0], rtol=1e-11, atol=1e-14)
    assert (jac[:, m.size - 1 : m.size + 1].norm(dim=0) > 0).all()
    return config, op, m, old


def indices(m, arm):
    i = torch.arange(len(m.theta), device=m.theta.device)
    return i[
        (i < m.size - 2) | ((arm[2] == "1") & (i < m.size)) | ((arm[1] == "1") & (i >= m.size))
    ]


def compressed(jet, z):
    d, y = z[:, : jet.m.n_electronic], z[:, jet.m.n_electronic :]
    e, ei = torch.unique(d, dim=0, return_inverse=True)
    v, vi = torch.unique(y, dim=0, return_inverse=True)
    f = jet.m.features(e)
    u = torch.cat([jet.base.left(b) for b in e.split(4096)]) * (f @ jet.eta).exp()[:, None]
    w = torch.cat([jet.base.right(b) for b in v.split(4096)])
    result = []
    for i, j in zip(ei.split(4096), vi.split(4096), strict=True):
        q = (u[i] * w[j]) @ jet.base.mix
        a = torch.cat([q, q[:, :1] * f[i]], 1)
        result.append(torch.cat((a[:, :1], a[:, 1:][:, jet.indices]), 1))
    return torch.cat(result)


def actions(op, jet, x, tau):
    parts = []
    for b in x.split(512):
        diag, off, z, h = op.connections(b, tau)
        vals = compressed(jet, torch.cat((b, z)))
        q = vals[: len(b)]
        owner = torch.arange(len(b), device=x.device).repeat_interleave(
            off.diff(), output_size=len(z)
        )
        hq = (diag[:, None] * q).index_add_(0, owner, h[:, None] * vals[len(b) :])
        parts.append((q, hq))
    return tuple(torch.cat(a) for a in zip(*parts, strict=True))


@torch.no_grad()
def freeze(case):
    assert case == "opt"
    cfg = protocol()
    log, t = initial(cfg, "opt-common")
    config, op, m, old = load_parent(cfg)
    tau = cfg["physics"]["trial"]
    jet = m.chart()
    for key in ["train", "selection", "held"]:
        seed = cfg["optical"][key]
        p = panels(old, seed)
        x, lp = p.joint()
        tick = clock()
        q, h = actions(op, jet, x, tau)
        torch.testing.assert_close(q[:256], jet(x[:256]), atol=1e-13, rtol=1e-9)
        w = (-lp / 2).exp() / len(x) ** 0.5
        sha = snapshot(
            key + ".pt",
            q=q * w[:, None],
            h=h * w[:, None],
            x=x,
            lp=lp,
            seed=seed,
            theta=m.theta,
            rtol=config["gram_rtol"],
        )
        row = dict(key=key, sha=sha, seed=seed, seconds=clock() - tick)
        print(row, flush=True)
        log["events"].append(row)
        save(log, t)


if __name__ == "__main__":
    freeze(sys.argv[1])
