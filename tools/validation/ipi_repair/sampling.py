"""Factor proposals and independent paired estimates without joint probability tables."""

from dataclasses import dataclass

import numpy as np
from numpy.linalg import norm


def marginal(a, b, rng):
    test = rng.choice([-1.0, 1.0], (len(b), 32))
    power = np.sum((a @ (b.T @ test)) ** 2, axis=1)
    return power / power.sum() if power.sum() > 0 else np.full(len(a), 1 / len(a))


def entries(a, b, i, j):
    return np.einsum("ij,ij->i", a[i], b[j])


def action(system, u, v, t):
    left, right = [], []
    for a, b, weight in system.operators(t):
        left.append(weight * (a @ u))
        right.append(b @ v)
    return np.column_stack(left), np.column_stack(right)


def mixture(path, A, B, rng, kind):
    a = np.full(len(path.u), 1 / len(path.u))
    b = np.full(len(path.f), 1 / len(path.f))
    if kind == "balanced":
        return [
            (0.1, a, b),
            (0.45, path.u**2, path.f**2),
            (0.45, marginal(A, B, rng), marginal(B, A, rng)),
        ]
    if kind != "factor":
        raise ValueError(kind)
    if not hasattr(path, "source"):
        # No electronic bond guide on the two-surface representation.
        return [(0.5, a, b), (0.5, path.u**2, path.f**2)]
    ell = (path.Z**2).sum(1) / path.Z.shape[1]
    parts = [
        (0.1, a, b),
        (0.1, path.u**2, path.f**2),
        (0.1, ell, path.f**2),
        (0.2, ell, (path.Y**2).mean(1)),
    ]
    for x, y in zip(path.source.T, path.Y.T, strict=True):
        parts.append((0.1, x**2 / (x @ x), y**2) if x @ x > 0 else (0.1, a, b))
    return parts


@dataclass
class Draw:
    i: np.ndarray
    j: np.ndarray
    w: np.ndarray

    def measure(self, x, h):
        value = entries(x[0], x[1], self.i, self.j)
        y = entries(h[0], h[1], self.i, self.j)
        norm2 = self.w @ value**2
        if not np.isfinite(norm2) or norm2 <= 0:
            raise ArithmeticError("sampled state has zero or nonfinite weight")
        e = (self.w * value) @ y / norm2
        return e, np.sqrt(self.w @ (y - e * value) ** 2 / norm2)

    def check(self, x, h, e):
        v = entries(x[0], x[1], self.i, self.j)
        r = entries(h[0], h[1], self.i, self.j) - e * v
        top = (self.w * r**2).reshape(8, -1).sum(1)
        bot = (self.w * v**2).reshape(8, -1).sum(1)
        if not np.all(np.isfinite(top + bot)) or np.any(bot.sum() - bot <= 0):
            raise ArithmeticError("unresolved delete-group sample norm")
        mean = top.sum() / bot.sum()
        ratios = (top.sum() - top) / (bot.sum() - bot)
        se = np.sqrt(7 * np.var(ratios))
        return dict(
            rho=np.sqrt(mean),
            upper=np.sqrt(mean + 3 * se),
            se2=se,
            ess=top.sum() ** 2 / np.sum((self.w * r**2) ** 2) if top.sum() > 0 else None,
        )


def draw(parts, n, rng):
    g = rng.choice(len(parts), size=n, p=[w for w, a, b in parts])
    i, j = np.empty_like(g), np.empty_like(g)
    for k, (_, a, b) in enumerate(parts):
        mask = g == k
        i[mask] = rng.choice(len(a), mask.sum(), p=a)
        j[mask] = rng.choice(len(b), mask.sum(), p=b)
    prob = sum(w * a[i] * b[j] for w, a, b in parts)
    return Draw(i, j, 1 / (n * prob))


def portable(sys, folder, seed):
    from .network import Channels

    net = Channels(sys, seed)
    data = np.load(folder / f"comm-{seed}" / "opt1_portable.npz")
    # Fix the independent eigensolver sign before evaluating the anchored column.
    sys.u = sys.path.Z.T @ data["u"]
    x = net.decode(list(data["p"]), data["parity"], data["G"])
    return x.u, x.v


def calibrate(folder, out):
    from time import perf_counter

    from ..ipi_phase4.judge import table
    from .factors import peierls

    sys = peierls("opt1")
    assert sys.path is not None
    Z = sys.path.Z
    base = folder / "run_one" / "comm-87121" / "opt1.npz"
    # Reproduce the pre-endpoint physical factor from the sealed replay, only for controls.
    old = Z.T @ np.load(base)["q"][-2]
    left, s, right = np.linalg.svd(old, full_matrices=False)
    mask = s > 1e-12
    records = []
    for seed in [87139, 87157]:
        u, v = portable(sys, out, seed)
        for back in [False, True]:
            if back:
                # Align the global sign for the physical 3% interpolation.
                old_u = left[:, mask] * s[mask]
                old_v = right[mask].T
                sign = np.sign(np.sum((old_u.T @ u) * (old_v.T @ v)))
                u = np.column_stack([0.97 * u, 0.03 * sign * old_u])
                v = np.column_stack([v, old_v])
                u /= norm(np.linalg.qr(u, mode="r") @ np.linalg.qr(v, mode="r").T)
            _, truth, _, _ = sys.observe(u, v, 1.0)
            assert (truth > 0.004) == back
            x = Z @ u, v
            a, b = action(sys, u, v, 1.0)
            h = Z @ a, b
            for kind in ["factor", "balanced"]:
                count = 0
                for r in range(128):
                    tic = perf_counter()
                    streams = [np.random.default_rng([seed, r, j]) for j in range(4)]
                    pilot = draw(mixture(sys.path, *x, streams[0], "factor"), 8192, streams[0])
                    e, _ = pilot.measure(x, h)
                    parts = mixture(
                        sys.path,
                        np.column_stack([h[0], -e * x[0]]),
                        np.column_stack([h[1], v]),
                        streams[1],
                        kind,
                    )
                    energy, _ = draw(parts, 8192, streams[2]).measure(x, h)
                    metrics = draw(parts, 8192, streams[3]).check(x, h, energy)
                    passed = metrics["upper"] <= 0.004
                    count += int(passed)
                    records.append(
                        dict(
                            seed=seed,
                            negative=back,
                            truth=truth,
                            kind=kind,
                            rep=r,
                            energy=energy,
                            passed=passed,
                            seconds=perf_counter() - tic,
                            **metrics,
                        )
                    )
                print(seed, back, truth, kind, count, flush=True)
    table(folder / "calibration.csv", records)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    calibrate(Path(sys.argv[1]), Path(sys.argv[2]))
