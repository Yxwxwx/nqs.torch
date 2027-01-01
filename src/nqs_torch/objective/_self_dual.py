"""Tyler estimation on the positive cone of quaternionic Hermitian shapes."""

from functools import lru_cache
from itertools import combinations

import torch

from nqs_torch._precision.failure import NumericalValueError, before_collective
from nqs_torch.distributed import SampleParallel
from nqs_torch.kramers import _partner

from ._tyler import _limits


@lru_cache(maxsize=2)
def _basis(k: int) -> torch.Tensor:
    """Trace-free Hermitian basis, orthonormal for Re Tr(AB)/2."""
    if k not in (2, 3):
        raise ValueError("self-dual Tyler supports two or three Kramers pairs")
    blocks = torch.tensor(
        [[[1, 0], [0, 1]], [[1j, 0], [0, -1j]], [[0, 1], [-1, 0]], [[0, 1j], [1j, 0]]],
        dtype=torch.complex128,
        device="cpu",
    )
    b = blocks.new_zeros((2 * k * k - k - 1, 2 * k, 2 * k))
    for j in range(1, k):
        diag = b[j - 1].diagonal()
        diag[: 2 * j] = 1
        diag[2 * j : 2 * j + 2] = -j
        diag.div_((j * (j + 1)) ** 0.5)
    for n, (i, j) in enumerate(combinations(range(k), 2)):
        off = b[k - 1 + 4 * n : k + 3 + 4 * n]
        off[:, 2 * i : 2 * i + 2, 2 * j : 2 * j + 2] = blocks
        off[:, 2 * j : 2 * j + 2, 2 * i : 2 * i + 2] = blocks.mH
        off.div_(2**0.5)
    return b


def _check_frames(frames, mass, parallel):
    """A saturated J-closed span must be spanned by pairs of any complete frame."""
    d = frames.shape[-1]
    k = d // 2

    def reference():
        f = frames / frames.norm(dim=-1, keepdim=True)
        score = mass.new_full((parallel.size,), -torch.inf)
        best = frames.new_zeros(d, d)
        if len(f):
            volumes = torch.linalg.slogdet(f).logabsdet
            error = (_partner(f[:, ::2]).conj() * f[:, 1::2]).sum(-1).abs()
            if not (
                (mass > 0)
                & volumes.isfinite()
                & (volumes > -55)
                & ((error - 1).abs() < 1.0e-11).all(1)
            ).all():
                raise NumericalValueError(
                    "zero, near-singular or invalid positive-mass Kramers frame"
                )
            score[parallel.rank], idx = volumes.max(0)
            best = f.index_select(0, idx.view(1))[0]
        return f, score, best

    f, score, best = before_collective(reference)
    owner = parallel.max_(score).argmax()
    basis = parallel.sum_(best.mul_(owner == parallel.rank))

    def deficits():
        # Project onto the orthogonal complement. Never subtract nearly equal norms.
        rows = f[:, ::2].reshape(-1, d)
        tests = []
        for r in range(1, k):
            subsets = list(combinations(range(k), r))
            ids = torch.tensor(subsets, device=f.device)
            sub = basis.view(k, 2, d)[ids].reshape(len(subsets), 2 * r, d)
            comp = torch.linalg.qr(sub.mH, mode="complete").Q[:, :, 2 * r :]
            residual = (rows @ comp).norm(dim=-1).reshape(len(subsets), len(f), k)
            order = residual.sort(dim=2).values[:, :, r - 1]
            tests.append(
                torch.stack(
                    (
                        (order > 1e-12).sum(1),
                        (order > 1e-8).sum(1),
                        (order > 1e-12).to(mass.dtype) @ mass,
                    ),
                    1,
                )
            )
        return torch.cat(tests)

    missing = parallel.sum_(before_collective(deficits))
    if (missing[:, 0] == 0).any():
        raise NumericalValueError("self-dual Tyler: saturated J-closed pair span")
    if (missing[:, 1] == 0).any():
        raise NumericalValueError("self-dual Tyler: near-saturated J-closed pair span")
    return f[:, ::2].reshape(-1, d), float(missing[:, 2].min())


def _coordinates(rows: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """Coordinates of the projector of a unit representative and its partner."""
    a = rows.conj().unsqueeze(2) * rows.unsqueeze(1)
    return (a.flatten(1) @ basis.flatten(1).mH).real


@torch.no_grad()
def _newton(rows: torch.Tensor, mass: torch.Tensor, parallel: SampleParallel):
    """Return B with G^{-1} proportional to BB†. Only fit the identifiable directions."""
    d = rows.shape[1]
    basis = _basis(d // 2).to(device=rows.device)
    eye = torch.eye(d, dtype=rows.dtype, device=rows.device)
    flat = basis.flatten(1)

    def moment(b):
        y = rows @ b
        coeff = _coordinates(y / y.norm(dim=1, keepdim=True), basis)
        return torch.cat((mass[None, :] @ coeff, coeff.T @ (mass[:, None] * coeff)))

    def expand(v):
        return (v.to(rows.dtype) @ flat).reshape(d, d)

    b = eye
    step = 0.0
    reductions = 0
    data = parallel.sum_(before_collective(moment, b))
    for iteration in range(1, 65):
        score = data[0]
        # Exact moving-frame curvature: <E_i, {T,E_j}/2> - sum m b_i b_j.
        t = eye + expand(score)
        h = ((t @ basis).flatten(1) @ flat.mH).real * 0.5 - data[1:]
        h = (h + h.T) * 0.5
        error = float(score.norm()) * 2**0.5
        if not error < float("inf"):
            raise NumericalValueError("nonfinite self-dual Tyler residual")
        delta = torch.linalg.solve_ex(h, score).result
        if error <= 1.0e-11 and delta.norm() <= 1.0e-8:
            spectrum = torch.linalg.eigvalsh(h)
            if not spectrum[0] > 1.0e-12:
                raise NumericalValueError("self-dual Tyler: unresolved tangent curvature")
            return b, dict(
                marginal_iterations=iteration,
                marginal_residual=error,
                marginal_last_step=step,
                marginal_backtracks=reductions,
                marginal_shape_dimension=len(basis),
                **_limits(spectrum, "self_dual"),
            )
        # This quadratic retraction is strictly positive for all real eigenvalues.
        change = expand(delta)
        step = min(1.0, 2.0 / max(float(change.norm()), 1.0e-30))
        for _ in range(24):
            x = change * (-0.5 * step)
            trial = b @ (eye + x + 0.5 * (x @ x))
            trial = trial * (d**0.5 / trial.norm())
            nxt = parallel.sum_(before_collective(moment, trial))
            if nxt[0].norm() < score.norm():
                b, data = trial, nxt
                break
            step *= 0.5
            reductions += 1
        else:
            raise NumericalValueError("self-dual Tyler: no residual-decreasing Newton step")
    raise NumericalValueError("self-dual Tyler did not converge")


@torch.no_grad()
def self_dual_fit(frames: torch.Tensor, weights: torch.Tensor, parallel: SampleParallel):
    """Fit complete positive-mass frames, each pair inheriting the whole tuple mass."""
    d = frames.shape[-1]
    if d not in (4, 6) or frames.shape[1:] != (d, d):
        raise ValueError("self-dual Tyler requires complete frames of two or three pairs")
    rows, missing = _check_frames(frames.to(torch.complex128), weights, parallel)
    b, info = _newton(rows, weights.repeat_interleave(d // 2), parallel)
    info.update(marginal_identifiable=True, marginal_min_escape_mass=missing)
    return b, info
