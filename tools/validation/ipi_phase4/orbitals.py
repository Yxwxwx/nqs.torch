"""Independent rank-one orbital branches and a signed scalar, with optional H0 response."""

from itertools import combinations

import numpy as np
import torch
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch.gradient._ipi import IPILinearSystem
from nqs_torch.models import SpinAdaptedNNBF
from nqs_torch.models.spin import Couple, Spin
from nqs_torch.optimizer import IPISolver

from .common import Record, measure, reference
from .polymer import CFG, TARGETS


class Modulated(nn.Module):
    """Shared spatial orbitals. Spin exchange leaves both inputs invariant."""

    update: torch.Tensor
    z: torch.Tensor

    def __init__(self, base, update):
        super().__init__()
        self.base = base
        self.register_buffer("update", update)
        self.register_buffer("z", torch.zeros((), device=update.device, dtype=update.dtype))

    def forward(self, d):
        return self.base(d) + self.z[..., None, None] * self.update


@torch.no_grad()
def coefficients(seed, pairs, device):
    """For each *separate* rank-one branch the determinant is quadratic in z."""
    torch.manual_seed(seed)
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(6, target=driver.Q(6, 0))
    space = driver.get_qc_hamiltonian(h1e=np.eye(6), g2e=np.zeros((6,) * 4)).space
    model = SpinAdaptedNNBF(
        space,
        two_s=0,
        spin_tree=Couple(Spin(3), Spin(3), 0),
        hidden_sizes=(8,),
        decomposition="real_interpolation",
    ).to(device)
    strings = np.array([[int(i in a) for i in range(6)] for a in combinations(range(6), 3)])
    a, b = np.repeat(strings, len(strings), axis=0), np.tile(strings, (len(strings), 1))
    phase = torch.as_tensor((-1) ** ((np.cumsum(b, axis=1) - b) * a).sum(1), device=device)
    x = torch.as_tensor(a + 2 * b, device=device)
    d = torch.as_tensor(a + b - 1.0, device=device)
    backbone = model.backbone
    rng = np.random.default_rng(seed)
    linear, quadratic = [], []
    spin = torch.as_tensor(reference("polyene").spin_raising(), device=device)
    checks = []
    for _ in range(pairs):
        update = rng.normal(size=(6, 1)) @ rng.normal(size=(1, 6)) / 6
        adapter = Modulated(backbone, torch.as_tensor(update, device=device))
        model.backbone = adapter

        def evaluate(z, adapter=adapter):
            adapter.z = torch.as_tensor(z, device=device, dtype=torch.float64)
            return phase * model.amplitude(x).real

        zero, minus, plus = evaluate(0.0), evaluate(-1.0), evaluate(1.0)
        lin, quad = (plus - minus) / 2, (plus + minus) / 2 - zero
        z = (d @ torch.as_tensor(rng.normal(size=6), device=device) + 0.34).tanh()
        full = evaluate(z)
        err = (full - zero - lin * z - quad * z.square()).norm() / full.norm()
        s = (spin @ full).norm() / full.norm()
        if max(s, err) > 1e-10:
            raise ArithmeticError("spin or interpolation error")
        checks.append([float(s), float(err)])
        linear.append(lin / lin.norm())
        quadratic.append(quad / lin.norm())
    return d, torch.stack(linear), torch.stack(quadratic), checks


def response(s, q):
    """One fixed perturbative feature only, via the two uncoupled factors."""
    h = s.action(q, 0.0)
    e = q @ h
    r = s.action(q, 1.0) - h
    r -= q * (q @ r)
    ep, V = np.linalg.eigh(s.hp.toarray())
    denom = s.ee[:, None] + ep[None, :] - e
    mask = np.abs(denom) > 1e-10
    if (~mask).sum() != 1:
        raise ArithmeticError("unresolved H0 response")
    source = s.U.T @ r.reshape(s.shape) @ V
    c = np.divide(-source, denom, out=np.zeros_like(source), where=mask)
    chi = s.sym(s.U @ c @ V.T).ravel()
    defect = s.action(chi, 0.0) - e * chi + r
    if np.linalg.norm(defect) > 1e-8:
        raise ArithmeticError("uncoupled resolvent failed")
    return chi / np.linalg.norm(chi)


class Conditioned:
    def __init__(self, s, arm, seed, k, device):
        self.s = s
        self.device = device

        def tensor(x):
            return torch.as_tensor(x, device=device, dtype=torch.float64)

        q = s.start(k)
        self.q = tensor(q)
        self.chi = tensor(response(s, q)) if arm != "orbital" else None
        self.h = tensor(s.h.toarray())
        self.hp = tensor(s.hp.toarray())
        self.vib = [
            (tensor(a.toarray()), tensor(b.toarray())) for a, b in zip(s.bonds, s.vib, strict=True)
        ]
        self.calls = self.hj = 0
        self.learn = arm != "response"
        self.checks = []
        if self.learn:
            d, lin, quad, self.checks = coefficients(seed, CFG["orbital_pairs"], device)
            self.d = d
            self.n = tensor(np.indices((3,) * 6).reshape(6, -1))
            self.env = (-0.56 * self.n.sum(0)).exp()
            # A separate signed scalar multiplies the unperturbed electronic vector.
            self.lin = torch.cat((lin, tensor(s.Z @ s.U[:, 0])[None, :]))
            self.quad = torch.cat((quad, torch.zeros_like(lin[:1])))
            self.z = tensor(s.Z.toarray().T)
            self.inv = tensor(s.J.toarray())
            self.rp = torch.as_tensor(s.rp.copy(), device=device)
            self.phase = tensor(s.phase)
            self.initial = tensor(
                np.random.default_rng(seed + 3).normal(size=(len(self.lin), 13)) * 0.27
            )
            self.anchor = self.polynomial(self.initial, False)[0]
            self.p = self.initial.flatten()
        else:
            self.p = tensor([])
        if self.chi is not None:
            self.p = torch.cat([self.p, tensor([0.0])])

    def project(self, a):
        # A coordinate transform only. No coupled CSF correction is fitted or solved here.
        v = self.z @ a.reshape(len(self.d), -1)
        partner = self.inv @ v
        return (
            0.5
            * (
                v.reshape(*self.s.shape, -1)
                + self.s.sign
                * partner.reshape(*self.s.shape, -1)[:, self.rp]
                * self.phase[None, :, None]
            )
        ).flatten(0, 1)

    def polynomial(self, w, jac):
        z = (
            (w[:, :6] @ self.d.T + w[:, 12:])[:, :, None] + (w[:, 6:12] @ self.n)[:, None, :]
        ).tanh()
        f = self.env * (self.lin[:, :, None] * z + self.quad[:, :, None] * z.square()).sum(0)
        value = self.project(f).flatten()
        if not jac:
            return value, None
        slope = self.env * (self.lin[:, :, None] + 2 * self.quad[:, :, None] * z) * (1 - z.square())
        # Feature axis is (spin-free occupation, phonons, bias), never occupation alone.
        g = slope.permute(1, 2, 0)[..., None]
        deriv = torch.cat([g * self.d[:, None, None, :], g * self.n.T[None, :, None, :], g], dim=3)
        return value, self.project(deriv)

    def state(self, p, jac=False):
        val = self.q
        j = None
        if self.learn:
            correction, j = self.polynomial(p[: self.initial.numel()].view_as(self.initial), jac)
            val = val + (correction - self.anchor)
        if self.chi is not None:
            val = val + self.chi * p[-1]
            if jac:
                column = self.chi[:, None]
                j = column if j is None else torch.cat([j, column], 1)
        norm = val.norm()
        q = val / norm
        if jac:
            assert j is not None
            j = (j - torch.outer(q, q @ j)) / norm
        return q, j

    def action(self, x, tau):
        self.calls += 1
        self.hj += int(x.ndim == 2)
        a = x.reshape(*self.s.shape, -1)

        def apply(op, v):
            return (op @ v.flatten(1)).reshape_as(v)

        y = apply(self.h, a) + apply(self.hp, a.transpose(0, 1)).transpose(0, 1)
        for t, vib in self.vib:
            y.add_(apply(vib, apply(t, a).transpose(0, 1)).transpose(0, 1), alpha=tau)
        return y.reshape_as(x)

    def residual(self, q, tau):
        h = self.action(q, tau)
        e = q @ h
        return e, h - e * q


@torch.no_grad()
def train(folder, seed, arm, tag, sign, k):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    rec = Record(folder, "ppp", seed, arm, tag)
    sector = reference("ppp4").Sector(2, sign)
    net = Conditioned(sector, arm, seed, k, "cuda")
    p = net.p
    x, j = net.state(p, True)
    assert j is not None
    fd_dir = torch.arange(len(p), device=p.device, dtype=p.dtype).cos()
    fd = (net.state(p + 1e-6 * fd_dir)[0] - net.state(p - 1e-6 * fd_dir)[0]) / 2.0e-6
    fd_error = float((fd - j @ fd_dir).norm() / fd.norm())
    if fd_error > 1e-6 or not torch.isfinite(fd).all():
        raise ArithmeticError("conditional Jacobian")
    parity_error = float(
        (net.action(x, 0.125) - x.new_tensor(sector.action(sector.start(k), 0.125))).norm()
    )
    if parity_error > 1e-10:
        raise ArithmeticError("GPU one-hop")
    tau, delta = 0.0, 0.125
    solver = IPISolver(rcond=1.0e-9)
    for _ in range(CFG["max_attempts"]):
        nxt = min(1.0, tau + delta)
        old = p.clone()
        x0 = net.state(old)[0]
        steps = []
        progress = False
        for _ in range(CFG["orbital_inner"]):
            x, j = net.state(p, True)
            assert j is not None
            e, r = net.residual(x, nxt)
            if r.norm() < 1e-9:
                progress = True
                break
            b = net.action(j, nxt) - e * j
            result = solver.solve(IPILinearSystem(j, b, r, True))
            d = -result.direction
            y = b @ d
            motion = j @ d
            info: dict = dict(
                defect=result.residual,
                rank=result.diagnostics["effective_rank"],
                derivative=float(2 * r @ y),
                motion=float(motion.norm()),
                pre=float(r.norm()),
                tests=[],
                negative=int(result.diagnostics.get("negative_curvatures", 0)),
            )
            steps.append(info)
            alpha = min(1.0, 0.25 / max(info["motion"], 1e-14))
            for _ in range(15):
                u = net.state(p + alpha * d)[0]
                rho = float(net.residual(u, nxt)[1].norm())
                overlap = float((x0 @ u).square())
                info["tests"].append([alpha, rho, overlap])
                if rho < info["pre"] and overlap > 0.9:
                    info["finite_error"] = float((u - x - alpha * motion).norm())
                    p = p + alpha * d
                    progress = True
                    break
                alpha *= 0.5
            else:
                break
        if progress:
            tau = nxt
            delta = min(0.125, 2 * delta)
        else:
            p = old
            delta /= 2
        q = net.state(p)[0].cpu().numpy()
        rec.snapshot(q=q, tau=tau, parameters=p.cpu().numpy(), previous=old.cpu().numpy())
        rec.log(
            tau=tau,
            attempted_tau=nxt,
            accepted=progress,
            steps=steps,
            current=measure(q, sector.action(q, tau)),
            physical=measure(q, sector.action(q, 1.0)),
        )
        if tau == 1 or delta < 1 / 128:
            break
    torch.cuda.synchronize()
    if net.calls + sector.calls + net.hj * (len(p) - 1) > CFG["max_actions_per_state"]:
        raise ArithmeticError("operator budget")
    np.save(rec.path / "frame.npy", sector.Z.toarray())
    rec.finish(
        tau,
        k=k,
        sign=sign,
        solver_calls=sum(len(z["steps"]) for z in rec.events),
        parameters=len(p),
        full_actions=net.calls - net.hj + sector.calls,
        hj_actions=net.hj,
        hj_columns=len(p) * net.hj,
        fd_error=fd_error,
        action_error=parity_error,
        orbital_checks=net.checks,
        device=torch.cuda.get_device_name(),
        peak_bytes=torch.cuda.max_memory_allocated(),
        reserved_bytes=torch.cuda.max_memory_reserved(),
    )


def suite(folder, seed):
    for arm in ("response", "orbital", "joint"):
        for args in TARGETS:
            train(folder, seed, arm, *args)
