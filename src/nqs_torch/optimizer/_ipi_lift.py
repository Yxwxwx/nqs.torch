"""Constrained lift in the null space of the observed tangent coordinates."""

from __future__ import annotations

import torch

from nqs_torch._precision.failure import NumericalSolverError


def _project(v, x):
    return x - v @ (v.T @ x)


def _correction(v, j, mu):
    """Factor only the projected guard rows, never a parameter-space projector."""
    f = _project(v, j.T).T.contiguous()
    gram = f @ f.T
    gram.diagonal().add_(mu.square())
    factor, status = torch.linalg.cholesky_ex(gram)
    if status.any():
        raise NumericalSolverError("guard_solve_unresolved: projected factor")

    def solve(rhs):
        return _project(v, f.T @ torch.cholesky_solve(rhs, factor))

    return f, solve


def _cg(v, normal, mu, b, *, precondition=lambda x: x, maxiter=64, rtol=1e-6):
    """Independent projected SPD solves, with a true residual check for every RHS."""

    def action(x):
        return _project(v, normal(_project(v, x))) + mu.square() * x

    tol = (rtol * b.norm(dim=0)).clamp_min(2e-12)
    x = torch.zeros_like(b)
    residual = b
    z = precondition(residual)
    p = z
    rz = (residual * z).sum(0)
    for i in range(1, maxiter + 1):
        active = residual.norm(dim=0) > tol * 0.25
        ap = action(p)
        denom = (p * ap).sum(0)
        alpha = torch.where(active, rz / denom, 0.0)
        x = x + p * alpha
        residual = residual - ap * alpha
        if i in (4, 8, 16, 32, maxiter):
            x = _project(v, x)
            error = b - action(x)
            if (error.norm(dim=0) <= tol).all():
                return x, i
            if i == 32:
                residual = error
                p = z = precondition(error)
                rz = (error * z).sum(0)
                continue
        z = precondition(residual)
        new = (residual * z).sum(0)
        p = z + p * torch.where(active, new / rz, 0.0)
        rz = new
    raise NumericalSolverError("guard_solve_unresolved: CG residual")


def _tiled_step(tiles, v, s, mu):
    """Dual Cholesky with explicit projection before forming each Gram contribution."""
    rhs = None
    for cols, j in tiles():
        if rhs is None:
            rhs = j.new_zeros((len(j), len(s)))
        rhs.addmm_(j, v[cols])
    assert rhs is not None
    gram = v.new_zeros((len(rhs), len(rhs)))
    for cols, j in tiles():
        f = j - rhs @ v[cols].T
        gram.addmm_(f, f.T)
    gram.diagonal().add_(mu.square())
    chol, status = torch.linalg.cholesky_ex(gram)
    if status.any():
        raise NumericalSolverError("guard_solve_unresolved: tiled projected factor")
    a = torch.cholesky_solve(rhs / s, chol)
    result = torch.empty_like(v)
    for cols, j in tiles():
        result[cols] = -(j - rhs @ v[cols].T).T @ a
    return result


def guarded_lift(v, s, guard, mu, info):
    """Map the retained coordinates to minimum regularized physical motion."""
    tiles = None
    w0 = v / s
    if isinstance(guard, torch.Tensor):
        if (
            guard.ndim != 2
            or guard.shape[1] != len(v)
            or guard.device != v.device
            or guard.dtype != torch.float64
            or not guard.isfinite().all()
        ):
            raise ValueError("invalid real guard matrix")
        j = guard

        def normal(x):
            return guard.T @ (guard @ x)
    else:
        info.update(guard.stats)
        j = guard.direct()
        normal = guard.normal
        if j is None:
            tiles = guard.projected_tiles()
    if j is not None:
        if not j.numel():
            return w0
        _, solve = _correction(v, j, mu)
        step = -solve(j @ w0)
        info.update(guard_method="projected_cholesky", guard_iterations=1)
    elif tiles is not None:
        step = _tiled_step(tiles, v, s, mu)
        info.update(guard_method="tiled_cholesky", guard_iterations=1)
    else:
        assert not isinstance(guard, torch.Tensor)
        leading = guard.leading()
        f, solve = _correction(v, leading, mu)

        def pre(x):
            return x - solve(f @ x)

        step, it = _cg(v, normal, mu, -_project(v, normal(w0)), precondition=pre)
        info.update(guard_method="projected_cg", guard_iterations=it)
    w = w0 + _project(v, step)
    defect = s[:, None] * (v.T @ w)
    defect.diagonal().sub_(1)
    err = defect.norm()
    stationarity = _project(v, normal(w)) + mu.square() * _project(v, w)
    kkt = stationarity.norm(dim=0)
    scale = _project(v, normal(w0)).norm(dim=0)
    info.update(
        guard_constraint=err,
        guard_ridge=mu,
        guard_projected_kkt=kkt.max(),
        guard_kkt_relative=(kkt / scale.clamp_min(2e-6)).max(),
    )
    if not isinstance(guard, torch.Tensor):
        info.update(guard.stats)
    if not ((err < 1e-8) & (kkt <= (scale * 1e-6).clamp_min(2e-10)).all()):
        raise NumericalSolverError("guard_solve_unresolved: constraints or stationarity")
    return w
