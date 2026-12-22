"""One state per trajectory. Physical solve and neural realization have separate contracts."""

from time import perf_counter

import numpy as np
from numpy.linalg import norm

from .frame import enrich, initial
from .network import Channels
from .tangent import Compressed, Tangent, correction, dense_step


def overlap(a, b):
    return np.sum((a.u.T @ b.u) * (a.v.T @ b.v))


def inertia(sys, state, t, e, V, signs, op):
    # For one-dimensional electronic blocks the full retained frame is the witness.
    if all(b.shape[1] == 1 for b in sys.electronic.values()):
        rows = np.stack([sys.electronic[p][:, 0] for p in signs])
        h = sum((rows @ (a @ rows.T)) * b for a, b in op.blocks)
        q = (state.coeff(V) * rows.T).sum(0)
        u = np.linalg.qr(q[:, None], mode="complete")[0][:, 1:]
        eig = np.linalg.eigvalsh(u.T @ h @ u) - e
        return int((eig < 0).sum()), float(np.min(abs(eig))), 0
    cols = []
    for j, w in enumerate(sys.witnesses.T):
        if j != sys.index:
            cols.append(np.outer(sys.u, w).ravel())
    q = (state.u @ state.v.T).ravel()
    W = np.column_stack(cols)
    W -= np.outer(q, q @ W)
    W, r = np.linalg.qr(W)
    if np.linalg.svd(r, compute_uv=False)[-1] < 1e-7:
        return -1, 0.0, 0
    hw = np.column_stack([sys.path.sector.action(w, t) for w in W.T])
    eig = np.linalg.eigvalsh(W.T @ hw) - e
    return int(sum(eig < 0)), float(min(abs(eig))), len(cols)


class Controller:
    def __init__(self, sys, seed, adaptive=True, width=4, linear=False, budget=640):
        self.sys = sys
        self.adaptive = adaptive
        self.budget = budget
        self.net = Channels(sys, seed, width=width, linear=linear)
        self.logs = []
        self.cost = dict(hq=0, hj=0, expansions=0, rejected=0, backtracks=0, gn=0, peak_columns=0)
        self.history = []
        self.V, self.signs = initial(sys, seed)
        self.start = perf_counter()

    def observe(self, x, t):
        self.cost["hq"] += 1
        return self.sys.observe(x.u, x.v, t)

    def segment(self, old, V, signs, t):
        sys = self.sys
        x = old
        e, rho, A, B = self.observe(x, t)
        events = []
        self.logs.append(dict(end=t, initial=rho, events=events))
        small = all(b.shape[1] == 1 for b in sys.electronic.values())
        goal = sys.tolerance * (0.25 if small else 1)
        for it in range(12):
            projected = norm(A @ (B.T @ V))
            if rho <= goal and (not small or projected < 1e-8):
                break
            tic = perf_counter()
            old_width = len(signs)
            if (self.adaptive and rho > goal) or (len(self.history) == 1 and it == 0):
                V, signs = enrich(sys, V, signs, x, A, B, self.budget)
            self.cost["peak_columns"] = max(V.shape[1], self.cost["peak_columns"])
            self.cost["expansions"] += int(len(signs) > old_width)
            op = Compressed(sys, V, t)
            r = A @ (B.T @ V)
            P = Tangent(sys, self.net, x, V, signs, r)
            if not small:
                assert sys.path is not None
                s = sys.path.sector
                diag = (
                    0.16
                    + (s.ee - s.ee[0])[:, None]
                    + np.maximum(0, (V * (s.hp @ V)).sum(0) - s.ep[0])[None, :]
                )

                def pre(y, s=s, diag=diag):
                    return s.U @ ((s.U.T @ y) / diag)

                d, defect, calls = correction(P, op, r, e, pre)
            else:
                d, defect, calls = dense_step(P, op, signs, sys)
                self.cost["hq"] += 1

            self.cost["hj"] += calls
            info: dict = dict(
                it=it,
                pre=rho,
                columns=len(signs),
                rank=P.rank,
                active_rank=P.active_rank,
                new_columns=len(signs) - old_width,
                growth=P.growth,
                frame_bytes=V.nbytes,
                projected_bytes=sum(b.nbytes for a, b in op.blocks),
                union_rows=0,
                full=P.full,
                defect=defect,
                move=norm(d),
                hj=calls,
                inside=norm(r),
                solve=perf_counter() - tic,
                trials=[],
            )
            events.append(info)
            if defect > 1e-4 or norm(d) < 1e-12:
                break
            for ia in range(8):
                alpha = min(1.0, 0.15 / norm(d)) * 2**-ia
                target = P.q + alpha * d
                target /= norm(target)
                projected_target = op(target)
                self.cost["hq"] += 1
                ideal = norm(projected_target - target * np.vdot(projected_target, target))
                tic = perf_counter()
                y = self.net.fit(x, target, V, signs)
                fit_time = perf_counter() - tic
                yy = y.coeff(V)
                ratio = norm(yy - np.vdot(yy, target) * target) / norm(
                    P.q - np.vdot(P.q, target) * target
                )
                en, rhon, an, bn = self.observe(y, t)
                ok = rhon < rho and ratio <= 0.10 and overlap(x, y) ** 2 > 0.90
                info["trials"].append(
                    dict(
                        alpha=alpha,
                        ratio=ratio,
                        rho=rhon,
                        ideal_compressed=ideal,
                        fit_seconds=fit_time,
                        accepted=ok,
                    )
                )
                if ok:
                    x, e, rho, A, B = y, en, rhon, an, bn
                    break
                self.cost["backtracks"] += 1
            else:
                break
        op = Compressed(sys, V, t)
        neg, gap, calls = inertia(sys, x, t, e, V, signs, op)
        self.cost["hq"] += calls
        F = overlap(old, x) ** 2
        ok = rho <= sys.tolerance and neg == sys.index and gap > 1e-5 and F >= 0.9
        self.logs[-1].update(
            rho=rho, energy=e, neg=neg, gap=gap, F=F, ok=ok, elapsed=perf_counter() - self.start
        )
        return x, V, signs, ok, rho, F, len(events)

    def snapshot(self, t, x, V):
        self.history.append((t, x, V.shape[1]))
        self.last_frame = V

    def run(self):
        x = self.net.initial
        t, h, risk, streak = 0.0, 0.125, True, 0
        V, signs = self.V, self.signs
        self.snapshot(t, x, V)
        for attempt in range(180):
            if t >= 1 or h < 1 / 32768:
                break
            end = min(1.0, t + h)
            y, W, p, ok, rho, F, n = self.segment(x, V, signs, end)
            mid, U = 0.0, V
            half = None
            if ok and (risk or F < 0.97):
                mid = (t + end) / 2
                half, U, q, ok, r1, _, n1 = self.segment(x, V, signs, mid)
                if ok:
                    z, W, p, ok, r2, _, n2 = self.segment(half, U, q, end)
                    gap = np.sqrt(max(0, 1 - overlap(y, z) ** 2))
                    self.logs[-1]["distance"] = gap
                    ok = ok and gap <= 0.01 and overlap(x, z) ** 2 >= 0.90
                    y, rho, n = z, max(r1, r2), n1 + n2
            self.logs[-1].update(commit=ok, attempt=attempt)
            if ok:
                if half is not None:
                    self.snapshot(mid, half, U)
                small_move = overlap(x, y) ** 2 > 0.99
                x, V, signs, t = y, W, p, end
                self.snapshot(t, x, V)
                streak = streak + 1 if rho < self.sys.tolerance / 2 and n <= 6 and small_move else 0
                risk = streak >= 2 and h < 0.5
                if risk:
                    streak = 0
                    h *= 2
            else:
                self.cost["rejected"] += 1
                risk = True
                h /= 2
        self.cost["gn"] = self.net.fits
        return t
