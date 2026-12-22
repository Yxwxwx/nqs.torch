"""Independent single-column ExcitedVMC integration on real mixed-site Hamiltonians."""

from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import ExcitedVMC
from nqs_torch.objective import BlockIPI
from nqs_torch.optimizer import IPISolver
from nqs_torch.sampler import ExactSum, MeasureBatch
from nqs_torch.vqs import MultiState

from .common import dump, reference
from .dimer import Anchored
from .orbitals import Conditioned
from .pyrazine import coordinates, integrate


def scale(value, log_scale):
    return value * torch.exp(-torch.as_tensor(log_scale, device=value.device, dtype=value.dtype))


class Signed(nn.Module):
    real_amplitudes = True

    def amplitude(self, x, *, log_scale=0.0):
        raise NotImplementedError

    def forward(self, x):
        return self.amplitude(x).to(torch.complex128).log()


class DimerState(Signed):
    def __init__(self, sector, seed):
        super().__init__()
        self.sector = sector
        self.network = Anchored((24, 24), 10, seed, [0, 0], 0.37)

    def amplitude(self, x, *, log_scale=0.0):
        occ = x[:, 2:]
        phase = torch.where(x[:, 0] == 3, 1, -self.sector * (1 - 2 * (occ.sum(1) % 2)))
        return phase * self.network.amplitude(occ, log_scale=log_scale) / 2**0.5


class DisplacedCore(Signed):
    """Single column in the orthonormal frame L c, with full signed amplitudes."""

    ids: torch.Tensor
    factor: torch.Tensor
    offset: torch.Tensor

    def __init__(self, n, core, L, p, initial):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(p.reshape(-1, 12)))
        ids = n[core].copy()
        offset = 0
        for i in range(4):
            values, rank = np.unique(ids[:, i], return_inverse=True)
            ids[:, i] = rank + offset
            offset += len(values)
        self.register_buffer("ids", torch.tensor(ids))
        self.register_buffer("factor", torch.tensor(L))
        self.register_buffer("offset", torch.tensor(initial) - self.embedding().detach())

    def embedding(self):
        return self.p[1:][self.ids].sum(1).tanh() @ self.p[0]

    def amplitude(self, x, *, log_scale=0.0):
        return scale(self.factor[x[:, 0]] @ (self.embedding() + self.offset), log_scale)


def core_problem(seed, k, tau):
    ref = reference("pyra4")
    n, h, v = ref.operators(16)
    core, p, eval_p = coordinates(n, h, k, seed, "full")
    q, j = eval_p(p)
    H = h + tau * v
    shift = q @ (H[core][:, core] @ q)
    W = ref.embed(H, core, shift, 46)
    L, F, _ = integrate(H, W, core, shift, None, None)
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1")
    driver.initialize_system(1, target=driver.Q(0))
    driver.ghamil = driver.get_custom_hamiltonian(
        [[(driver.Q(0), len(F))]], [{"": np.eye(len(F)), "X": F}]
    )
    builder = driver.expr_builder()
    builder.add_term("X", [0], 1.0)
    op = driver.get_hamiltonian(builder.finalize())
    return op, DisplacedCore(n, core, L, p, q), (L @ q, L @ j, F)


class PhononBackflow(Signed):
    """Evaluate requested determinant and oscillator rows without a coupled CSF solve."""

    lin: torch.Tensor
    quad: torch.Tensor
    initial: torch.Tensor
    d: torch.Tensor
    anchor: torch.Tensor
    response: torch.Tensor
    reverse: torch.Tensor
    ph: torch.Tensor
    bits: torch.Tensor
    keys: torch.Tensor
    lookup: torch.Tensor

    def __init__(self, net):
        super().__init__()
        self.p = nn.Parameter(net.p.clone())
        self.sign = net.s.sign
        for name in ("lin", "quad", "initial", "d"):
            self.register_buffer(name, getattr(net, name))
        self.register_buffer("anchor", (net.z.T @ net.q.view(net.s.shape)))
        self.register_buffer("response", (net.z.T @ net.chi.view(net.s.shape)))
        self.register_buffer("reverse", torch.as_tensor(net.s.rev.copy()))
        self.register_buffer("ph", torch.as_tensor(reference("polyene").electrons()[2]))
        self.register_buffer("bits", 2 ** torch.arange(6))
        self.register_buffer("keys", 3 ** torch.arange(5, -1, -1))
        lookup = torch.full((64,), -1, dtype=torch.long)
        for i, a in enumerate(combinations(range(6), 3)):
            lookup[sum(1 << j for j in a)] = i
        self.register_buffer("lookup", lookup)

    def indices(self, x):
        a, b = x[:, :6] & 1, x[:, :6] >> 1
        el = self.lookup[(a * self.bits).sum(1)] * 20 + self.lookup[(b * self.bits).sum(1)]
        phase = 1 - 2 * (((b.cumsum(1) - b) * a).sum(1) % 2)
        return el, (x[:, 6:] * self.keys).sum(1), phase

    def correction(self, i, n):
        inputs = torch.cat(
            (self.d[i], n.double(), torch.ones_like(n[:, :1], dtype=torch.float64)), 1
        )
        z = (inputs @ self.p[:-1].view_as(self.initial).T).tanh()
        ref = (inputs @ self.initial.T).tanh()
        return ((z - ref) * (self.lin.T[i] + (z + ref) * self.quad.T[i])).sum(1)

    def amplitude(self, x, *, log_scale=0.0):
        i, j, phase = self.indices(x)
        n = x[:, 6:]
        count = n.sum(1)

        def project(idx, modes):
            return (
                self.correction(idx, modes) + self.sign * self.correction(self.ph[idx], modes)
            ) / 2

        g = (
            project(i, n) + self.sign * (1 - 2 * (count % 2)) * project(self.reverse[i], n.flip(1))
        ) / 2
        q = (
            self.anchor[i, j]
            + self.p[-1] * self.response[i, j]
            + (-0.56 * count.double()).exp() * g
        )
        return scale(q * phase, log_scale)


def make_driver(op, model, seed, rows=None, cutoff=1e-9):
    state = MultiState(
        op.space, model=model, sampling=ExactSum(), seed=seed, chunk_size=1024, memory=None
    )
    if rows is not None:
        state.set_fixed_batch(
            MeasureBatch(rows, torch.zeros(len(rows), device=rows.device, dtype=torch.float64))
        )
    return ExcitedVMC(
        op,
        state=state,
        objective=BlockIPI(),
        preconditioner=IPISolver(rcond=cutoff),
        optimizer=torch.optim.SGD(model.parameters(), lr=1.0),
    )


def step(vmc):
    torch.cuda.synchronize()
    start = perf_counter()
    vmc.step()
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    post = vmc.objective.evaluate(vmc.H, vmc.state, need_tangent=False)
    return dict(
        step_seconds=elapsed,
        post_loss=float(post.loss),
        energy=float(post.physical_energy),
        centers=post.diagnostics["observations"],
        kets=post.diagnostics["kets"],
        peak_bytes=torch.cuda.max_memory_allocated(),
    )


def verify_driver(seed=12031):
    torch.cuda.reset_peak_memory_stats()
    native = reference("native_models")
    ans = {}
    for sign in (1, -1):
        model = DimerState(sign, seed).cuda()
        op = native.bedt(tau=0.125, hop=0.37 - 0.07 * 0.125)
        vmc = make_driver(op, model, seed, cutoff=1e-6)
        row = step(vmc)
        assert row["post_loss"] < (0.125**2) * (0.14**2 + 0.07**2) / 2
        ans[f"bedt_{sign}"] = row
    for k in (0, 6, 9, 18):
        op, core, (value, grad, F) = core_problem(seed, k, 1 / 12)
        vmc = make_driver(op, core.cuda(), seed)
        out = vmc.objective.evaluate(op, vmc.state)
        q = value / np.linalg.norm(value)
        j = (grad - np.outer(q, q @ grad)) / np.linalg.norm(value)
        e = q @ F @ q
        force_error = np.linalg.norm(out.force.cpu().numpy() - j.T @ (F @ q - e * q))
        if force_error >= 1e-9:
            raise ArithmeticError("core force")
        ans[f"core_{k}"] = dict(force_error=force_error, **step(vmc))
    for sign, k in [(1, 0), (-1, 0), (-1, 1)]:
        s = reference("ppp4").Sector(2, sign)
        net = Conditioned(s, "joint", seed, k, "cuda")
        model = PhononBackflow(net).cuda()
        op = native.ppp(2, tau=0.125)
        # Fixed quadrature for implementation agreement only. Includes exact nodes.
        strings = torch.tensor(
            [[int(i in c) for i in range(6)] for c in combinations(range(6), 3)], device="cuda"
        )
        vib = torch.as_tensor(np.indices((3,) * 6).reshape(6, -1).T.copy(), device="cuda")
        rows = torch.cat(
            (strings.repeat_interleave(20, dim=0) + 2 * strings.repeat((20, 1)), vib[:400]), 1
        )
        vmc = make_driver(op, model, seed, rows)
        out = vmc.objective.evaluate(op, vmc.state)
        i, j, phase = model.indices(rows)

        def select(v):
            return (net.z.T @ v.reshape(s.shape))[i, j] * phase

        q, t = net.state(net.p, True)
        assert t is not None
        v = select(q)
        hv = select(net.action(q, 0.125))
        z = v.norm()
        e = v @ hv / z.square()
        r = (hv - e * v) / z
        J = torch.stack([select(col) for col in t.T], 1) / z
        J = J - torch.outer(v / z, (v / z) @ J)
        diff = float((out.force - J.T @ r).norm())
        if diff >= 1e-8:
            raise ArithmeticError(f"force discrepancy {diff}")
        row = step(vmc)
        other = select(net.state(model.p.detach())[0])
        trial = model.amplitude(rows).detach()
        err = float((other / other.norm() - trial / trial.norm()).norm())
        if err >= 1e-8:
            raise ArithmeticError(f"orbital projection {err}")
        ans[f"ppp_{sign}_{k}"] = dict(force_error=diff, projected_error=err, **row)
    return ans


if __name__ == "__main__":
    result = verify_driver()
    print(result)
    dump(Path("out/integration.json"), result)
