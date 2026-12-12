"""Pipelined preconditioned conjugate gradient (Ghysels & Vanroose 2014, PIPECG / PIPECGRR)."""

from math import isfinite

import torch

from nqs_torch._precision.failure import NumericalSolverError

from . import SolveResult, _extreme_square, _rescaled_cg


def pipelined_conjugate_gradient(
    apply,
    rhs,
    *,
    tolerance=1e-6,
    max_steps=100,
    precondition=None,
    precondition_out=None,
    accept_residual=None,
    reduce_scalars=None,
    replace_every=50,
    check_every=4,
    initial_guess=None,
):
    """Solve an SPD system using single-reduction pipelined PCG with residual replacement.

    Follows Ghysels & Vanroose (Parallel Computing 40, 224-238, 2014, Algorithm 3 /
    PETSc KSPPIPECGRR). Packs the two inner products ``(r, u)`` and ``(w, u)`` together
    with ``(r, r)`` into a single scalar reduction per iteration, optionally overlapped
    with ``m = M^{-1} w`` via ``reduce_scalars`` (which accepts a 3-element tensor and
    returns either a tensor or a ``(tensor, wait_fn)`` pair). Always verifies the true
    un-drifted residual ``||rhs - A x|| / ||rhs|| <= tolerance`` and ``accept_residual``.
    """
    if not 0 < tolerance < 1 or max_steps < 1:
        raise ValueError("CG tolerance must be in (0,1) and max_steps positive")
    if replace_every < 1 or check_every < 1:
        raise ValueError("replace_every and check_every must be positive")

    def _dot3(a1, b1, a2, b2, a3, b3):
        packed = torch.stack((a1.dot(b1), a2.dot(b2), a3.dot(b3)))
        if reduce_scalars is None:
            return packed, None
        reduced = reduce_scalars(packed)
        if isinstance(reduced, tuple):
            return reduced
        return reduced, None

    def _dot1(a, b):
        val = a.dot(b)
        if reduce_scalars is None:
            return val
        reduced = reduce_scalars(val.unsqueeze(0))
        if isinstance(reduced, tuple):
            tensor, wait_fn = reduced
            wait_fn()
            return tensor[0]
        return reduced[0]

    def _apply_precond(src, dst):
        if precondition_out is not None:
            precondition_out(src, dst)
        elif precondition is not None:
            dst.copy_(precondition(src))
        else:
            dst.copy_(src)

    rhs_square = _dot1(rhs, rhs)
    rhs_sq_val = float(rhs_square.item())
    if _extreme_square(rhs_sq_val, rhs.dtype):
        return _rescaled_cg(
            pipelined_conjugate_gradient,
            apply,
            rhs,
            tolerance=tolerance,
            max_steps=max_steps,
            precondition=precondition,
            precondition_out=precondition_out,
            accept_residual=accept_residual,
            reduce_scalars=reduce_scalars,
            replace_every=replace_every,
            check_every=check_every,
            initial_guess=initial_guess,
            dot=_dot1,
        )
    norm = rhs_square.sqrt()
    limit_val = rhs_sq_val * (tolerance * tolerance)

    if (
        isinstance(initial_guess, torch.Tensor)
        and initial_guess.shape == rhs.shape
        and initial_guess.device == rhs.device
        and initial_guess.dtype == rhs.dtype
        and bool(torch.isfinite(initial_guess).all())
    ):
        x = initial_guess.detach().clone()
        r = rhs - apply(x)
        r_sq = float(_dot1(r, r).item())
        if not isfinite(r_sq) or r_sq > rhs_sq_val:
            x.zero_()
            r = rhs.clone()
        elif r_sq <= limit_val:
            true = float((_dot1(r, r).sqrt() / norm).item())
            if true <= tolerance and (accept_residual is None or accept_residual(r)):
                return SolveResult(x, true, 0)
    else:
        x = torch.zeros_like(rhs)
        r = rhs.clone()

    u = torch.empty_like(rhs)
    m = torch.empty_like(rhs)
    z = torch.zeros_like(rhs)
    q = torch.zeros_like(rhs)
    s = torch.zeros_like(rhs)
    p = torch.zeros_like(rhs)

    _apply_precond(r, u)
    w = apply(u).clone()

    prev_gamma = None
    prev_alpha = None
    since_replace = 0
    consecutive_restarts = 0
    min_denom = None

    for i in range(1, max_steps + 1):
        packed, wait_fn = _dot3(r, u, w, u, r, r)
        # Overlap preconditioner + matvec on w with the scalar reduction when async.
        _apply_precond(w, m)
        n_vec = apply(m).clone()
        if wait_fn is not None:
            wait_fn()
        gamma, delta, rr = packed[0], packed[1], packed[2]

        if since_replace == 0:
            beta = rhs.new_zeros(())
            denom = delta
        else:
            assert prev_gamma is not None and prev_alpha is not None
            beta = gamma / prev_gamma
            denom = delta - (beta / prev_alpha) * gamma
        min_denom = denom if min_denom is None else torch.minimum(min_denom, denom)

        need_check = (
            (i % check_every == 0)
            or (since_replace + 1 >= replace_every)
            or (i == max_steps)
            or (since_replace == 0)
        )
        if need_check:
            g_val, d_val, md_val, rr_val = torch.stack((gamma, denom, min_denom, rr)).tolist()
            min_denom = None
            if not (
                isfinite(g_val)
                and isfinite(d_val)
                and isfinite(md_val)
                and g_val > 0.0
                and d_val > 0.0
                and md_val > 0.0
            ):
                if since_replace == 0 or consecutive_restarts >= 2 or md_val <= 0.0 and d_val > 0.0:
                    raise NumericalSolverError("QGT is non-finite or not positive definite")
                consecutive_restarts += 1
                r.copy_(rhs - apply(x))
                _apply_precond(r, u)
                w.copy_(apply(u))
                since_replace = 0
                prev_gamma = None
                prev_alpha = None
                continue
            consecutive_restarts = 0

        alpha = gamma / denom
        if since_replace == 0:
            z.copy_(n_vec)
            q.copy_(m)
            s.copy_(w)
            p.copy_(u)
        else:
            z.mul_(beta).add_(n_vec)
            q.mul_(beta).add_(m)
            s.mul_(beta).add_(w)
            p.mul_(beta).add_(u)
        x.addcmul_(p, alpha)
        r.addcmul_(s, -alpha)
        u.addcmul_(q, -alpha)
        w.addcmul_(z, -alpha)
        prev_gamma = gamma
        prev_alpha = alpha
        since_replace += 1

        if need_check:
            rr_post = float(_dot1(r, r).item())
            if not isfinite(rr_post):
                raise NumericalSolverError("QGT is non-finite or not positive definite")
            if rr_post <= limit_val:
                actual = rhs - apply(x)
                true = float((_dot1(actual, actual).sqrt() / norm).item())
                if isfinite(true) and true <= tolerance:
                    if accept_residual is None or accept_residual(actual):
                        return SolveResult(x, true, i)
                # True residual drifted or primal check not yet satisfied: replace residual.
                r.copy_(actual)
                _apply_precond(r, u)
                w.copy_(apply(u))
                since_replace = 0
                prev_gamma = None
                prev_alpha = None
            elif since_replace >= replace_every:
                # True KSPPIPECGRR residual replacement (Cools et al. 2018): refresh
                # (r, u, w) and (s, q, z) from x and p while preserving Krylov conjugacy.
                r.copy_(rhs - apply(x))
                _apply_precond(r, u)
                w.copy_(apply(u))
                s.copy_(apply(p))
                _apply_precond(s, q)
                z.copy_(apply(q))
                since_replace = 1

    actual = rhs - apply(x)
    true = float((_dot1(actual, actual).sqrt() / norm).item())
    if (
        isfinite(true)
        and true <= tolerance
        and (accept_residual is None or accept_residual(actual))
    ):
        return SolveResult(x, true, max_steps)
    raise NumericalSolverError(
        f"Pipelined CG did not converge after {max_steps} iterations (residual {true:.3e})"
    )
