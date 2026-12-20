"""Development only. Compare observed coordinate lifts on frozen SA-NNBFs."""

import json
import os
import sys
from pathlib import Path
from time import perf_counter

import torch

from nqs_torch._precision.failure import NumericalSolverError
from nqs_torch.driver._ipi_path import stream_key
from nqs_torch.driver._ipi_trial import PhysicalPanel, Trial, displaced, physical_frame
from nqs_torch.gradient._amplitude import RealParameterLayout
from nqs_torch.gradient._grassmann import whiten
from nqs_torch.gradient._ipi_guard import GuardDesign
from nqs_torch.optimizer._ipi_lift import guarded_lift
from nqs_torch.optimizer._ipi_solver import _svd
from nqs_torch.sampler import MeasureBatch
from tools.validation.ipi_phase1.common import json_line, read_problem, tensor_identity


def now():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return perf_counter()


def accepted(initial, frame):
    return bool(
        frame.norm < initial.norm
        and frame.worst <= 1.2 * initial.worst
        and initial.retained(frame) >= 0.95
    )


class Check:
    def __init__(self, panel, layout):
        self.panel = panel
        self.layout = layout
        self.old = panel(layout.model)
        self.x, self.y = panel._local(layout.model)
        self.z = whiten(self.x)[0]
        self.q = self.x @ self.z
        self.hq = -self.y @ self.z
        self.small = self.q.mH @ self.hq
        self.r = self.hq - self.q @ self.small

    def derivative(self, d, a):
        h = 1.0e-5 / max(1.0, float(d.norm()))
        dx, dy = (
            displaced(self.layout, h * d, self.panel._local)
            - displaced(self.layout, -h * d, self.panel._local)
        ) / (2 * h)
        c = self.q.mH @ (dx @ self.z)
        t = dx @ self.z - self.q @ c
        image = -dy @ self.z - self.hq @ c
        b = image - t @ self.small
        b = b - self.q @ (self.q.mH @ b)
        g = -(self.r.conj() * b).real.sum()
        frame = physical_frame(self.q + a * t, self.hq + a * image, 0.0)
        return dict(
            g=float(g),
            a_lin=float(g.clamp_min(0) / b.square().sum().clamp_min(1e-100)),
            tangent=float((self.r + a * b).norm() / self.old.norm),
            linear_wave=float(frame.norm / self.old.norm),
        )

    def step(self, d, a):
        f = displaced(self.layout, a * d, self.panel)
        return dict(
            alpha=a,
            ratio=float(f.norm / self.old.norm),
            keep=self.old.retained(f),
            ok=accepted(self.old, f),
            worst=float(f.worst / self.old.worst),
        )


def diagnose(panels, system, d, truth, full, centers):
    t = system.t
    a0 = min(1.0, 0.19 / max(1e-100, float((t @ d).norm())), 1.0 / max(1e-100, float(d.norm())))
    g = full
    h = 1.0e-5 / max(1.0, float(d.norm()))

    def values(model):
        return model.amplitude(g.x, log_scale=g.rows.scale)

    change = (
        (displaced(system.layout, h * d, values) - displaced(system.layout, -h * d, values))
        @ g.z
        / (2 * h)
    )
    change -= g.q @ (d @ g.c.flatten(1)).reshape(g.m, g.m)
    mass = change.square().sum(1)
    center_mask = torch.zeros(len(g.x), dtype=torch.bool, device=t.device)
    center_mask[centers] = True
    out: dict = dict(
        alpha=a0,
        d=float(d.norm()),
        observed=float((t @ d).norm()),
        outside=float(mass[~center_mask].sum() / mass.sum()),
        linear_mass=float(mass.sum()),
    )
    for key, p in panels.items():
        out[key] = dict(norm=float(p.old.norm), **p.derivative(d, a0), **p.step(d, a0))
    b, c = panels["B"], panels["C"]
    if truth:
        out["exact"] = dict(
            norm=float(truth.old.norm), **truth.derivative(d, a0), **truth.step(d, a0)
        )
    for mode, base, count in [("old", 1.0, 3), ("limited", a0, 8)]:
        sel = []
        for j in range(count):
            a = base * 2 ** (-j)
            r = b.step(d, a)
            sel.append(r)
            if (r["keep"] >= 0.95 and r["ratio"] < 1.0) if mode == "old" else r["ok"]:
                r["C"] = c.step(d, a)
                if truth:
                    r["exact"] = truth.step(d, a)
                break
        out[mode] = sel
    return out


def signed(u, b, w, r):
    k = u.T @ (b @ w)
    left, s, vh = _svd(k)
    rhs = u.T @ r
    tau = max(1e-9, 1e-7 * float(s[0]))
    z = -vh.T @ ((s / (s.square() + tau**2)) * (left.T @ rhs))
    return (
        z,
        k,
        dict(
            k_min=float(s[-1]),
            k_max=float(s[0]),
            skew=float((k - k.T).norm() / k.norm()),
            tau=tau,
            defect=float((k @ z + rhs).norm() / rhs.norm()),
        ),
    )


@torch.no_grad()
def run(suite, seed, n, count, offset=0, *, point=None, device="cuda", audit_sector=False):
    single = suite == "DI"
    inputs = Path("runs/ipi_phase2/p02/integrals")
    path, target, (_, k, _, cap) = read_problem(inputs, suite)
    sup = path.prepare(target)
    sam = sup.sampling(n, first=k, capacity=cap)
    rho = 1.0e-6 if single else 1.0e-3
    drv = sup.driver(
        sam, seed=seed, device=device, floor=0.02 if single else 0.0001, rcond=rho, lift="ket"
    )
    state = drv.state
    lam = 1 / 16 if single else 1 / 4
    label = ""
    if point is not None:
        folder, run_id, mark = point
        label = f"-{run_id}-{mark}"
        info = json.loads((folder / f"{run_id}.json").read_text())
        snap = next(item for item in info["snapshots"] if item["label"] == mark)
        lam = snap["lam"]
        if info["header"]["seed"] != seed or info["header"]["path"] != path.fingerprint:
            raise ValueError("wrong historical inputs")
        state.model.load_state_dict(
            torch.load(folder / f"{run_id}.pt", map_location=device, weights_only=True)
        )
        layout = RealParameterLayout(state.model)
        theta = torch.load(folder / f"{run_id}-{mark}.pt", map_location=device, weights_only=True)
        if tensor_identity(theta) != snap["metadata"]["theta"]:
            raise ValueError("historical frame mismatch")
        for param, value in zip(layout.parameters, layout.unflatten(theta), strict=True):
            param.copy_(value)
    H = path(lam)
    # Offline only. These panels never enter the lift or either step selector.
    oracle = {}
    if audit_sector:
        if suite not in {"DI", "D6", "D9"}:
            raise ValueError("only unblinded development data may be enumerated")
        index = path.space.index
        x = index.unrank(torch.arange(index.dimension, device=device))
        batch = MeasureBatch(x, torch.zeros(len(x), dtype=torch.float64, device=device))
        layout = RealParameterLayout(state.model)
        for name, h in (("exact", H), ("H1", path(1.0))):
            oracle[name] = Check(PhysicalPanel(h, state, batch), layout)
    folder = Path(os.getenv("P2_OUT", "logs/ipi_phase2/p02/frozen"))
    job = os.environ["SLURM_JOB_ID"]
    f = (folder / f"{suite}-{seed}-{n}-{offset}-{job}{label}.jsonl").open("x")

    def one(i):
        def draw(stream):
            return sam.draw(path.space, stream_key(seed, "freeze/" + stream, i), device=device)

        a = draw("A")
        state.set_fixed_batch(a)
        tic = now()
        obj = Trial(guard_seed=stream_key(seed, "guard", i)).evaluate(H, state, retain_kets=True)
        sy = obj.ipi
        assert sy is not None and sy.layout is not None and callable(sy.guard)
        t, b, r = sy.t, sy.b, sy.r
        design = now() - tic
        u, s, vh = _svd(t)
        keep = s > rho * s[0]
        u, s, v = u[:, keep], s[keep], vh[keep].T
        w0 = v / s
        z0, _, stat0 = signed(u, b, w0, r)
        cost = now() - tic
        panels = {
            name: Check(PhysicalPanel(H, state, batch), sy.layout)
            for name, batch in zip("ABC", (a, draw("B"), draw("C")), strict=True)
        }
        full = sy.guard(None, None)
        assert isinstance(full, GuardDesign)
        centers = full.rows.cache.centers
        truth = oracle.get("exact")
        if truth is None and suite != "D9":
            assert len(full.x) == path.space.index.dimension
            truth = Check(
                PhysicalPanel(H, state, MeasureBatch(full.x, t.new_zeros(len(full.x)))), sy.layout
            )
        base = dict(
            suite=suite,
            seed=seed,
            n=n,
            lam=lam,
            i=i,
            job=job,
            hardware=torch.cuda.get_device_name() if device == "cuda" else "cpu",
            snapshot=label,
            rank=len(s),
            kets=len(full.x),
            fit=tensor_identity(a.configurations),
            B_id=tensor_identity(panels["B"].panel.x),
            C_id=tensor_identity(panels["C"].panel.x),
            design=design,
            baseline=cost,
            force=float(sy.force.norm()),
            initial=tensor_identity(sy.layout.pack_parameters()),
        )

        def emit(kind, d, info):
            state_info = diagnose(panels, sy, d, truth, full, centers) if d is not None else {}
            if d is not None and oracle:
                h1 = oracle["H1"]
                state_info["H1"] = dict(norm=float(h1.old.norm), **h1.step(d, state_info["alpha"]))
            if d is not None and point is not None and i == 0:
                checks = dict(panels)
                if truth:
                    checks["exact"] = truth
                state_info["small_steps"] = [
                    {k: panel.step(d, 2.0 ** (-j)) for k, panel in checks.items()}
                    for j in range(13)
                ]
            f.write(json_line(dict(**base, arm=kind, **info, **state_info)) + "\n")
            f.flush()

        emit("old", w0 @ z0, stat0)
        variants = [
            (None, 0.01),
            (None, 0.003),
            (None, 0.03),
            (n // 2, 0.01),
            (2 * n, 0.01),
            (8 * n, 0.01),
        ]
        if point is not None or audit_sector:
            variants = [(None, 0.003 if single else 0.03)]
        for limit, xi in variants:
            tag = "full" if limit is None else str(limit)
            tic = now()
            gd = full if limit is None else sy.guard(limit, None)
            assert isinstance(gd, GuardDesign)
            info: dict = dict(rows=gd.stats["guard_kets"], xi=xi, limit=tag)
            mu = xi * t.norm() / len(t) ** 0.5
            try:
                w = guarded_lift(v, s, gd, mu, info)
            except NumericalSolverError as e:
                info.update(failure=str(e), elapsed=now() - tic)
                emit("resolved", None, info)
                continue
            z, kern, stats = signed(u, b, w, r)
            info.update(elapsed=now() - tic, **stats)
            if limit is None and (xi == 0.01 or point is not None or audit_sector):
                rhs = u.T @ r
                emit(
                    "fixed", w @ z0, dict(info, defect=float((kern @ z0 + rhs).norm() / rhs.norm()))
                )
            emit("resolved", w @ z, info)
        print(suite, seed, n, i, torch.cuda.max_memory_allocated(), flush=True)

    for i in range(offset, offset + count):
        one(i)
        import gc

        gc.collect()
        print("live", torch.cuda.memory_allocated(), flush=True)
    f.close()


if __name__ == "__main__":
    run(sys.argv[1], *map(int, sys.argv[2:]))
