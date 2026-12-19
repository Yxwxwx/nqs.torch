"""Label-free molecular path, amplitude anchors and finite-step controls."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import torch
from _st_direct import _affine_design, family
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch.gradient._amplitude import RealParameterLayout, call_functional
from nqs_torch.gradient._grassmann import whiten
from nqs_torch.hamiltonian._local_rows import split_constant
from nqs_torch.local_energy._one_hop import OneHop
from nqs_torch.models import SharedBackboneStates
from nqs_torch.objective import BlockIPI
from nqs_torch.sampler import MeasureBatch


class Molecule:
    def __init__(self, root, suite):
        details = json.loads((root / f"{suite}.json").read_text())
        file = root / f"{suite}.npz"
        self.digest = hashlib.sha256(file.read_bytes()).hexdigest()
        assert self.digest == details["sha256"]
        self.inputs = details
        with np.load(file) as data:
            self.eps, self.h, self.g = data["eps"], data["h"], data["g"]
            self.ne = tuple(map(int, data["ne"]))
            self.c, self.e0, self.ecore = map(float, [data["c0"], data["ehf"], data["ecore"]])
        driver = HamiltonianDriver()
        driver.set_symmetry_groups("U1Fermi", "U1")
        driver.initialize_system(
            len(self.h), target=driver.Q(sum(self.ne), self.ne[0] - self.ne[1])
        )
        self.driver = driver
        self.final = self.at(1.0)
        self.space = self.final.space
        self.hf = torch.tensor(
            [(i < self.ne[0]) + 2 * (i < self.ne[1]) for i in range(len(self.h))], dtype=torch.long
        )
        self.core, self.anchor, self.guard, self.slopes = self._anchors()

    def at(self, lam):
        return self.driver.get_qc_hamiltonian(
            h1e=(1 - lam) * np.diag(self.eps) + lam * self.h,
            g2e=self.g * lam,
            ecore=(1 - lam) * self.c + lam * self.ecore,
        )

    def _anchors(self):
        if self.ne == (1, 1):
            # The second determinant has one odd alpha/beta interchange.
            return (
                torch.tensor([[1, 2, 0, 0], [2, 1, 0, 0]]),
                torch.tensor([[1.0], [-1.0]], dtype=torch.float64) / 2**0.5,
                None,
                None,
            )
        a, b = self.ne
        pairs = [(i, j) for i in range(b) for j in range(b, a)]
        gaps = np.array([self.eps[j] - self.eps[i] for i, j in pairs])
        shell = []
        for (i, j), gap in zip(pairs, gaps, strict=True):
            if gap - gaps.min() < 1e-9:
                row = self.hf.clone()
                row[i] -= 2
                row[j] += 2
                shell.append(row)
        if len(shell) != 4:
            raise ValueError("unresolved initial spin shell")
        core = torch.stack(shell)
        action = OneHop.build(self.final, core, torch.ones(len(core), dtype=torch.float64))
        eye = (action.states[:, None] == core).all(-1).double()
        slopes, rot = torch.linalg.eigh(-action.apply(eye, self.e0 + gaps.min())[1])
        if slopes[-1] - slopes[-2] < 1e-8:
            raise ArithmeticError("identity_unresolved")
        return core, rot[:, :3], rot[:, 3], slopes


def generator(seed, offset, device):
    return torch.Generator(device=device).manual_seed(seed * 10000 + offset)


def panel(mol, rng):
    """Sample unordered complement indices. Only selected centers are unpacked."""
    core = mol.core.to(rng.device)
    index = mol.space.index
    exclude = index.rank(core).sort().values
    size = index.dimension - len(core)
    ids = torch.randperm(size, generator=rng, device=rng.device)[:28]
    for each in exclude:
        ids = ids + (ids >= each)
    tail = index.unrank(ids)
    x = torch.cat((core, tail))
    weight = torch.ones(len(x), dtype=torch.float64, device=x.device)
    weight[len(core) :] = size / len(tail)
    return MeasureBatch(x, -weight.log(), guide_identity="shell+srswor")


class Anchored(nn.Module):
    amplitude_supports_matrix_scale = True
    real_amplitudes = True
    core: torch.Tensor
    targets: torch.Tensor
    beta: torch.Tensor

    def __init__(self, live, core, targets, beta):
        super().__init__()
        self.live = live
        self.initial = deepcopy(live).requires_grad_(False)
        self.register_buffer("core", core)
        self.register_buffer("targets", targets)
        self.register_buffer("beta", beta)

    def amplitude(self, x, *, log_scale=0.0):
        weights = (x[:, None] == self.core).all(-1).double() @ self.targets
        correction = self.live.amplitude(x) - self.initial.amplitude(x)
        scale = torch.as_tensor(log_scale, dtype=torch.float64, device=x.device)
        return (weights + self.beta * correction) * (-scale).exp()

    def forward(self, x):
        f = self.amplitude(x)
        return torch.complex(f.abs().log(), (f < 0).double() * torch.pi)


@torch.no_grad()
def build_model(mol, seed, device, *, method="ipi_path"):
    guided = method == "nes_guided"
    born = method == "nes_born"
    n = 4 if guided or born else mol.anchor.shape[1]
    live = family(mol.final, seed * 1000, 32, n, shared=not born, sets=3, device=device)
    if born:
        return live
    core, target = mol.core.to(device), mol.anchor.to(device)
    if guided:
        target = torch.block_diag(target, target.new_ones(1, 1))
        core = torch.cat([core, mol.hf.to(device)[None]])
    index = mol.space.index
    ids = torch.randint(index.dimension, (16,), generator=generator(seed, 1, device), device=device)
    sample = torch.cat((core, index.unrank(ids)))
    beta = live.amplitude(sample).square().mean().sqrt().clamp_min(1e-12).reciprocal()
    net = Anchored(live, core, target, beta)
    if not torch.equal(net.amplitude(sample)[: len(core)], target):
        raise RuntimeError("nonzero initial correction")
    return SharedBackboneStates(net, n_states=n, space=mol.space).eval()


class Physical:
    """A physical candidate measurement, without derivative graphs or inverse matrices."""

    def __init__(self, h, x, weights, *, stencil=None):
        h0, self.sigma = split_constant(h)
        self.op = stencil if stencil is not None else OneHop.build(h0, x, weights)
        self.x = x
        self.calls = 0

    def __call__(self, model):
        self.calls += 1
        x, y = self.op.apply(model.amplitude(self.op.states))
        z, s = whiten(x, rtol=1e-8)
        q = x @ z
        hq = -y @ z
        small = q.T @ hq
        res = hq - q @ small
        energy = self.sigma + torch.linalg.eigvalsh(0.5 * (small + small.T))
        return SimpleNamespace(x=x, q=q, norm=res.norm(), energy=energy, rank_ratio=s[-1] / s[0])


class Reject(ArithmeticError):
    """Reject a direction without committing any physical state."""


@dataclass(frozen=True)
class Trial(BlockIPI):
    """Keep all trial-specific work local to this single-rank validation adapter."""

    method: str = "ipi_path"
    selection: Physical | None = None
    data: dict = field(default_factory=dict, compare=False)

    def _jacobian(self, rows, block):
        # All trainable parameters live in the original shared SA-NNBF.
        anchor = rows.layout.model.module
        layout = RealParameterLayout(anchor.live)
        assert layout.names and layout.parameters == rows.layout.parameters
        x = block.states
        m = anchor.live.n_states
        fake = SimpleNamespace(
            layout=layout,
            stats={},
            scale=rows.scale,
            chunk=rows.chunk,
            weights=rows.scale.new_ones(len(x)),
            _inputs=lambda physical: [(None, x)],
        )
        jac = _affine_design(fake, rows.scale.new_empty(len(x), m), True)
        self.data.update(rows=rows, op=block)
        return (jac * anchor.beta).flatten(1)

    @torch.no_grad()
    def prepare(self, evaluation, step):
        system = evaluation.ipi
        layout = evaluation.layout
        rows = self.data["rows"]
        stencil = self.data["op"]
        if len(stencil.order) != len(rows.x) or rows.parallel.size != 1:
            raise ValueError("validation needs one complete local stencil")
        physical = Physical(rows.h, rows.x, rows.weights.square(), stencil=stencil)
        old = physical(layout.model)
        # Restore the exact column gauge used by BlockRows.
        scale = (-rows.scale).exp()
        z, q = system.whitening, system.basis
        check = physical if self.selection is None else self.selection
        previous = old if check is physical else check(layout.model)
        d = -step.direction
        if self.method == "sr_corrected" and step.fit is not None:
            d = -(step.fit @ system.r)
        # Report the chosen raw direction separately from the shared signed
        # solve, which is a curvature diagnostic only for the SR ablation.
        defect = system.t.T @ (system.b @ d + system.r)
        self.data.update(
            summary=dict(
                proposed_defect_abs=defect.norm(),
                proposed_linear_step=(system.t @ d).norm(),
                used_signed_step=self.method != "sr_corrected",
                omega_spectrum=evaluation.diagnostics["ritz_energies"],
                pre_residual=float(old.norm),
                selection_pre=float(previous.norm),
                direction=float(d.norm()),
                trials=[],
                **step.diagnostics,
            )
        )
        return system, layout, rows, check, previous, z, scale, q, d

    @torch.no_grad()
    def select_step(self, evaluation, step):
        system, layout, rows, check, previous, z, scale, q, d = self.prepare(evaluation, step)
        info = self.data["summary"]
        if step.fit is None or not d.norm() > 0:
            raise Reject("stationary_unverified")
        predicted = (system.t @ d).reshape_as(q)

        def at(p, fn):
            params = {
                name: base + delta
                for name, base, delta in zip(
                    layout.names, layout.parameters, layout.unflatten(p), strict=True
                )
            }
            return call_functional(layout.model, params, fn)

        def centers(m):
            return (m.amplitude(rows.x) * rows.weights[:, None] * scale) @ z

        corrected = self.method.endswith("_corrected")
        for j in range(8 if self.selection is None else 3):
            alpha = 0.5**j
            p = d * alpha
            trial = dict(alpha=alpha, correction="none")
            info["trials"].append(trial)
            if corrected:
                trial["correction"] = "attempted"
                yc = at(p, centers)
                c = q.T @ yc
                s = torch.linalg.svdvals(c)
                if s[-1] <= 1e-8 * s[0].clamp_min(1.0):
                    trial["reason"] = "condition"
                    continue
                defect = (q + alpha * predicted) @ c - yc
                correction = step.fit @ defect.flatten()
                ratio = float(correction.norm() / p.norm())
                trial.update(correction_ratio=ratio, linearization_error=float(defect.norm()))
                if ratio <= 0.5:
                    p = p + correction
                    trial["correction"] = "applied"
                else:
                    trial["correction"] = "too_large"
            try:
                candidate = at(p, check)
            except ArithmeticError:
                trial["reason"] = "rank"
                continue
            keep = torch.linalg.svdvals(previous.q.T @ candidate.q)[-1].square()
            displacement = (candidate.q - previous.q @ (previous.q.T @ candidate.q)).norm()
            trial.update(
                retained=float(keep),
                rank_ratio=float(candidate.rank_ratio),
                residual=float(candidate.norm),
                physical_displacement=float(displacement),
            )
            if keep >= 0.95 and candidate.norm < previous.norm:
                trial["reason"] = "accepted"
                return -p
            trial["reason"] = "identity" if keep < 0.95 else "residual"
        raise Reject("no_acceptable_step")
