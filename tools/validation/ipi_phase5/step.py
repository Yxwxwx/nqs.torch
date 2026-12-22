"""Signed tangent correction and finite retraction on one frozen quadrature."""

from dataclasses import dataclass
from time import perf_counter

import torch

from nqs_torch.gradient._ipi import IPILinearSystem
from nqs_torch.optimizer import IPISolver


def lift(basis, d):
    if basis is None:
        return d
    return torch.cat((basis @ d[: basis.size(1)], d[basis.size(1) :]))


def normed(x):
    length = x.norm()
    if not torch.isfinite(length) or length == 0:
        raise ArithmeticError("non-finite or zero state")
    return x / length


def distance(x, y):
    return (x - y * (x @ y)).norm()


def sync(x):
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    return perf_counter()


@dataclass
class Direction:
    q: torch.Tensor
    v: torch.Tensor
    parameters: torch.Tensor
    direct: torch.Tensor
    fit: torch.Tensor
    info: dict


def gram_eigen(j):
    # The cutoffs used here are above the numerical resolution of J^T J.
    row = j.size(0) < j.size(1)
    values, vec = torch.linalg.eigh(j @ j.T if row else j.T @ j)
    if not values[-1] > 0:
        raise ArithmeticError("zero tangent")
    return values, vec, row


def coordinates(j, values, vec, row, cutoff):
    keep = values > values[-1] * cutoff**2
    s = values[keep].sqrt()
    v = vec[:, keep]
    if row:
        v = (j.T @ v) / s
    return v, s


def signed(j, b, r, exact, cutoff):
    """Whiten after weighting. Never commute W with H in a sampled equation."""
    val, vec, row = gram_eigen(j)
    v, s = coordinates(j, val, vec, row, cutoff)
    transform = v / s
    u = j @ transform
    k = u.T @ (b @ transform)
    rhs = u.T @ r
    skew = (k - k.T).norm() / k.norm()
    if exact:
        if skew > 1e-7:
            raise ArithmeticError("unexpected skew")
        eig, left = torch.linalg.eigh(0.5 * (k + k.T))
        right = left
    else:
        left, eig, vh = torch.linalg.svd(
            k, full_matrices=False, driver="gesvd" if k.is_cuda else None
        )
        right = vh.T
    delta = (1e-7 * eig.abs().amax()).clamp_min(1e-9)
    y = -right @ ((left.T @ rhs) * eig / (eig.square() + delta.square()))
    d = transform @ y
    fit = v @ (s * y / (s.square() + 1e-8 * val[-1]))
    err = b @ d + r
    projected = u @ rhs
    rest = r - projected
    defect = k @ y + rhs
    force = j.T @ r
    details: dict = dict(
        rank=len(s),
        smax=float(val[-1].sqrt()),
        smin=float(s.min()),
        smallest_curvature=float(eig.abs().min()),
        negative=int((eig < 0).sum()) if exact else None,
        skew=float(skew),
        retained_defect=float(defect.norm() / rhs.norm().clamp_min(1e-300)),
        abs_defect=float((j.T @ err).norm()),
        force=float(force.norm()),
        physical_defect=float(err.norm()),
        slope_half=float(r @ (b @ d)),
        inside=-float(projected @ projected),
        outside=float(rest @ (b @ d)),
        cross=float(projected @ err),
    )
    return d, fit, details


@torch.no_grad()
def direction(net, panel, *, mc=False, predict=None, cutoff=None):
    p = net.parameters_flat()
    start = sync(p)
    x, j, basis = net.evaluate(panel.union, True)
    assert j is not None
    t1 = sync(x)
    sw = panel.weight.sqrt()
    length = (sw * x[panel.index]).norm()
    if not length > 0:
        raise ArithmeticError("zero panel norm")
    x = x / length
    q = x[panel.index] * sw
    j.div_(length)
    horizontal = j[panel.index].T @ (q * sw)
    j.addr_(x, horizontal, alpha=-1)
    hq = panel.action(x) * sw
    e = q @ hq
    r = hq - e * q
    if predict is not None:
        # Both witness actions use identical centers, weights and states.
        y = net.evaluate(predict.union)[0] / length
        source = (predict.action(y) * sw - hq) / predict.delta
        source -= q * (q @ source)
    else:
        source = r
    b = panel.action(j)
    j = j[panel.index]
    b.sub_(j, alpha=float(e))
    b.mul_(sw[:, None])
    j.mul_(sw[:, None])
    t2 = sync(x)
    if basis is None:
        result = IPISolver(rcond=1e-9).solve(IPILinearSystem(j, b, source, not mc))
        d = -result.direction
        assert result.fit is not None
        fit = result.fit @ (j @ d)
        info = dict(
            rank=result.diagnostics["effective_rank"],
            abs_defect=float((j.T @ (b @ d + source)).norm()),
            slope_half=float(source @ (b @ d)),
        )
    else:
        threshold = cutoff if cutoff is not None else (1e-3 if mc else 1e-5)
        d, fit, info = signed(j, b, source, not mc, threshold)
    v = j @ d
    direct = lift(basis, d)
    fit = lift(basis, fit)
    info.update(
        energy=float(e),
        rho=float(r.norm()),
        move=float(v.norm()),
        param_move=float(d.norm()),
        j_seconds=t1 - start,
        h_seconds=t2 - t1,
        solve_seconds=sync(x) - t2,
        hq=1 + int(predict is not None),
        hj=j.size(1),
        columns=len(p),
        **panel.stats,
    )
    return Direction(q, v, p, direct, fit, info)


def refit_delta(j, err):
    gram = j.T @ j
    values = torch.linalg.eigvalsh(gram)
    gram.diagonal().add_(1e-8 * values[-1])
    return torch.cholesky_solve((j.T @ err)[:, None], torch.linalg.cholesky(gram))[:, 0]


@torch.no_grad()
def retract(net, panel, step, alpha, maxiter=6) -> tuple[torch.Tensor, dict]:
    """Fit a physical target proposed in the *current neural tangent* only."""
    tic = sync(step.q)
    sw = panel.weight.sqrt()
    target = normed(step.q + alpha * step.v)
    initial = distance(step.q, target)
    if initial < 1e-12:
        return step.parameters, dict(
            ratio=1.0, steps=0, reason="zero displacement", seconds=sync(target) - tic
        )
    p = step.parameters
    q = step.q
    net.install(p)
    rates = []
    trials = 0
    for it in range(maxiter):
        if distance(q, target) < min(1e-7, 0.01 * float(initial)):
            break
        if it == 0:
            update = alpha * (target @ step.q) * step.fit
        else:
            x, j, basis = net.evaluate(panel.ids, True)
            assert j is not None
            j.mul_((sw / (sw * x).norm())[:, None])
            j.addr_(q, q @ j, alpha=-1)
            update = lift(basis, refit_delta(j, target * (target @ q).sign() - q))
            del j
        for backtrack in range(7):
            trials += 1
            rate = 2.0 ** (-backtrack)
            net.install(p + rate * update)
            new = normed(sw * net.evaluate(panel.ids)[0])
            if distance(new, target) < distance(q, target):
                rates.append(rate)
                q = new
                p = p + rate * update
                break
        else:
            net.install(p)
            break
    return p, dict(
        steps=len(rates),
        rates=rates,
        trials=trials,
        ratio=float(distance(q, target) / initial),
        displacement=float(distance(q, step.q)),
        seconds=sync(q) - tic,
    )


@torch.no_grad()
def measure(net, panel):
    val = net.evaluate(panel.union)[0]
    sw = panel.weight.sqrt()
    x = val[panel.index] * sw
    y = panel.action(val) * sw / x.norm()
    q = normed(x)
    energy = q @ y
    return q, y, float(energy), float((y - energy * q).norm())
