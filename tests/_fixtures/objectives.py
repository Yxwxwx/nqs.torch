"""Dense differentiable reference objectives for single and sharded samples."""

from typing import Literal

import torch

from nqs_torch.models import StateCollection
from nqs_torch.objective import (
    NES,
    JointPenalty,
)
from nqs_torch.optimizer import MinSR, solve_natural_gradient
from nqs_torch.sampler import ExactSum, GuidedMixture, MeasureBatch, NESMetropolis, TupleBatch
from nqs_torch.vqs import MultiState
from tests._fixtures.excited import Dense, Head, fixture


def check(device, parallel):
    space, h, f = fixture(device)
    w = h.real.new_tensor([2.0, 0.75])
    objective = NES(root_weights=w.tolist(), energy_reduction="mean")
    for node in (False, True):
        if node:
            f[1] = f[0]
        model = StateCollection([Head(v) for v in f.T])
        ids = torch.arange(4, device=device)
        q = torch.linalg.qr(model.amplitude(ids[:, None])).Q
        roots = torch.linalg.eigvalsh(q.mH @ h @ q)
        value = roots @ w / 2
        expected = torch.cat(
            [v.flatten() for v in torch.autograd.grad(value, tuple(model.parameters()))]
        )
        for mode in ["exact", "guided"] if node else ["exact", "born", "guided"]:
            assert mode in ("exact", "born", "guided")
            state = MultiState(
                space,
                model=model,
                sampling=ExactSum() if mode == "exact" else NESMetropolis(mode=mode),
                n_samples=16,
                parallel=parallel,
            )
            if mode != "exact":
                pairs = torch.cartesian_prod(ids, ids)
                mass = (
                    torch.linalg.det(f[pairs]).abs().square()
                    if mode == "born"
                    else 1.0 + ids.double()[pairs[:, 0]]
                )
                keep = mass > 1e-22
                if parallel.rank:
                    keep[:] = False
                state.set_fixed_batch(
                    TupleBatch(pairs[keep, :, None], mass[keep].log(), weights=mass[keep])
                )
            ev = objective.evaluate(Dense(space, h), state, need_tangent=True, diagnostics=False)
            torch.testing.assert_close(ev.loss, value, atol=1e-11, rtol=1e-11)
            torch.testing.assert_close(ev.force, expected, atol=1e-9, rtol=1e-9)
            assert ev.tangent is not None and ev.target is not None
            x = ev.tangent.design_matrix()
            torch.testing.assert_close(
                parallel.sum_(x.T @ ev.target), expected, atol=1e-9, rtol=1e-9
            )
            torch.testing.assert_close(
                ev.tangent.adjoint_euclidean(ev.target), expected, atol=1e-9, rtol=1e-9
            )
            if parallel.size == 1:
                direction = solve_natural_gradient(
                    MinSR(diag_shift=0.03), force=ev.force, tangent=ev.tangent, target=ev.target
                ).direction
                torch.testing.assert_close(
                    direction,
                    torch.linalg.solve(
                        x.T @ x + 0.03 * torch.eye(x.shape[1], dtype=x.dtype, device=device),
                        expected,
                    ),
                    atol=1e-9,
                    rtol=1e-9,
                )


def _oracle(device, parallel):
    space, h, f = fixture(device)
    f[1, 0] = 0
    spin = h @ h
    ids = torch.arange(4, device=device)
    modes: list[tuple[Literal["one", "both"], bool]] = [
        ("one", False),
        ("both", False),
        ("both", True),
    ]
    for sides, subspace in modes:
        family = StateCollection([Head(v) for v in f.T])
        table = family.amplitude(ids[:, None])
        frozen = f[:, 0] / f[:, 0].norm()

        def reference(t):
            u = t / t.norm(dim=0)
            lower = frozen if sides == "one" else u[:, 0]
            ov = torch.vdot(lower, u[:, 1]).abs().square()
            if subspace:
                q = torch.linalg.qr(t).Q
                energy = torch.trace(q.mH @ h @ q).real
            else:
                energy = (u.mH @ h @ u).diagonal().real @ h.real.new_tensor([1.7, 0.6])
            return energy + 2.3 * ov + 0.2 * torch.trace(u.mH @ spin @ u).real

        value = reference(table)
        force = torch.cat(
            [g.flatten() for g in torch.autograd.grad(value, tuple(family.parameters()))]
        )
        delta = h[:, :2]
        fd = (reference(f + 1e-6 * delta) - reference(f - 1e-6 * delta)) / 2e-6
        direction = torch.view_as_real(delta.T).flatten()
        torch.testing.assert_close(force @ direction, fd, atol=1e-7, rtol=1e-7)
        obj = JointPenalty(
            energy_weights=None if subspace else [1.7, 0.6],
            alpha=2.3,
            beta=0.2,
            spin_operator=Dense(space, spin),
            energy_mode="subspace" if subspace else "diagonal",
            sides=sides,
        )
        for exact in (True, False):
            state = MultiState(
                space,
                model=family,
                sampling=ExactSum() if exact else GuidedMixture(),
                n_samples=4,
                parallel=parallel,
            )
            if not exact:
                rows = ids[:0] if parallel.rank else ids
                mass = 1.0 + rows.double()
                state.set_fixed_batch(MeasureBatch(rows[:, None], mass.log(), weights=mass))
            ev = obj.evaluate(Dense(space, h), state, need_tangent=True)
            torch.testing.assert_close(ev.loss, value, atol=1e-11, rtol=1e-11)
            torch.testing.assert_close(ev.force, force, atol=1e-10, rtol=1e-10)
            assert ev.tangent is not None and ev.target is not None
            x = ev.tangent.design_matrix()
            torch.testing.assert_close(
                parallel.sum_(x.T @ ev.target), force, atol=1e-10, rtol=1e-10
            )
