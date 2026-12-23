"""Optional path predictor for single-ray transport. Never certifies an ordinal."""

from dataclasses import dataclass
from math import isfinite, sqrt

import torch

from ._projected_correction import _factor, _horizontal


@dataclass(frozen=True)
class PathResponse:
    """Coefficients in the original columns, frozen before independent evaluation."""

    base: torch.Tensor
    velocity: torch.Tensor
    correction: torch.Tensor
    spectrum: torch.Tensor
    separation: torch.Tensor
    unresolved: torch.Tensor
    defects: torch.Tensor
    pencil_rate: torch.Tensor | None

    @staticmethod
    def speed_from_columns(columns: torch.Tensor) -> torch.Tensor:
        """Speed on fresh rows of [ket, velocity] scaled by square-root weights."""
        if columns.ndim != 2 or columns.shape[1] != 2:
            raise ValueError("expected weighted ket and velocity")
        q, d = columns.unbind(1)
        norm = torch.linalg.vector_norm(q)
        if not (norm.isfinite() and norm > 0):
            raise ArithmeticError("unresolved evaluation norm")
        q = q / norm
        speed = torch.linalg.vector_norm(d - q * torch.vdot(q, d)) / norm
        if not speed.isfinite():
            raise ArithmeticError("invalid evaluation metric")
        return speed

    def speed(self, gram: torch.Tensor) -> torch.Tensor:
        """Fubini–Study speed in an independent physical metric, including phase removal."""
        a, d = self.base, self.velocity
        if gram.shape != (len(a), len(a)) or gram.dtype != a.dtype:
            raise ValueError("incompatible evaluation Gram matrix")
        g = (gram + gram.mH) * 0.5
        aa = torch.vdot(a, g @ a).real
        if not (aa.isfinite() and aa > 0):
            raise ArithmeticError("unresolved evaluation norm")
        horizontal = d - a * (torch.vdot(a, g @ d) / aa)
        v2 = torch.vdot(horizontal, g @ horizontal).real / aa
        if not (v2.isfinite() and v2 >= 0):
            raise ArithmeticError("invalid evaluation metric")
        return v2.sqrt()


def path_response(s, k, derivative, *, hermitian=False, rtol=1.0e-9, damping=1.0e-8):
    """Solve for path and residual with one signed factorization.

    For B = [psi, D], supply B†B, B†HB and the vector B†(dH/dtau)psi
    in one quadrature. A full B†(dH/dtau)B also enables a pole veto.
    Hold the ket and chart fixed for this derivative. In the SVD of
    K = U S V†, set C = S^(-1/2) U† L V S^(-1/2). For h >= 0 the
    pencil K + h L is nonsingular if I + h sym(C) is positive definite.
    This directional bound avoids penalizing receding poles. It concerns the
    frozen projected problem with a linearized energy only. It supplies
    no lower bound on gaps in the full moving physical problem.
    """
    if not isfinite(damping) or damping < 0 or not isfinite(rtol) or rtol < 0:
        raise ValueError("invalid response tolerance")
    if (
        derivative.shape not in ((len(s),), s.shape)
        or derivative.dtype != s.dtype
        or not derivative.isfinite().all()
    ):
        raise ValueError("expected finite derivative moments")
    a, t, _, matrix, z = _horizontal(s, k, rtol, None)
    column = derivative[:, 0] if derivative.ndim == 2 else derivative
    rhs = -(t.mH @ torch.stack((column * a[0], z @ a), dim=1)).real
    eig, left, right, sigma, inv = _factor(matrix, hermitian, damping)
    coeff = right @ (inv[:, None] * (left @ rhs))
    direction = t @ coeff.to(t.dtype)
    separation = sigma.abs().amin()
    floor = len(matrix) * torch.finfo(sigma.dtype).eps * sigma.abs().amax()
    risk = (separation <= floor) | (separation <= damping)
    used = (matrix + matrix.T) * 0.5 if hermitian else matrix
    rate = None
    if derivative.ndim == 2:
        slope = torch.vdot(a, derivative @ a).real
        change = (t.mH @ (derivative - slope * s) @ t).real
        if hermitian:
            change = (change + change.T) * 0.5
        # Avoid dividing through a rejected singular direction. No ridge
        # enters this bound, including when the response is damped.
        root = torch.where(risk, 1.0, sigma.abs()).rsqrt()
        scaled = (left @ change @ right) * root[:, None] * root
        if hermitian:
            # eigh keeps signed eigenvalues. Put their signs back into U
            # so that the constant term after scaling is the identity.
            scaled = sigma.sign()[:, None] * scaled
        least = torch.linalg.eigvalsh((scaled + scaled.T) * 0.5)[0]
        rate = torch.where(risk, torch.inf, (-least).clamp_min(0))
    return PathResponse(
        a,
        direction[:, 0],
        direction[:, 1],
        eig,
        separation,
        risk,
        (used @ coeff - rhs).norm(dim=0),
        rate,
    )


@dataclass(frozen=True)
class SpeedEstimate:
    fit: float
    holdout: tuple[float, ...]
    unresolved: bool = False
    pencil_rate: float = 0.0

    @property
    def safe_interval(self):
        if self.unresolved or not isfinite(self.pencil_rate) or self.pencil_rate < 0:
            return 0.0
        return 0.5 / self.pencil_rate if self.pencil_rate else float("inf")

    @property
    def upper(self):
        """Empirical guard only. Panels cannot reveal a missing tangent direction."""
        x = self.holdout
        if self.unresolved or len(x) < 2 or not all(isfinite(v) and v >= 0 for v in (self.fit, *x)):
            return float("inf")
        mean = sum(x) / len(x)
        se = sqrt(sum((v - mean) ** 2 for v in x) / (len(x) * (len(x) - 1)))
        return max(self.fit, *x, mean + 3 * se)


@dataclass(frozen=True)
class MetricBudget:
    angle: float = 0.10

    def __post_init__(self):
        if not isfinite(self.angle) or self.angle <= 0:
            raise ValueError("expected a positive angular budget")

    def propose(self, cap: float, left: SpeedEstimate) -> float:
        if not isfinite(cap) or cap <= 0:
            raise ValueError("expected a positive step limit")
        high = left.upper
        return min(cap, left.safe_interval, self.angle / high if high else cap)

    def veto(self, delta: float, *probes: SpeedEstimate, remaining: float | None = None) -> bool:
        """Veto over-budget probes, even at a realized midpoint. No approval implied."""
        if not probes or not isfinite(delta) or delta <= 0:
            raise ValueError("invalid step or missing probes")
        # A midpoint has only half a trial left. At an endpoint the
        # measured speed still matters, but its next pole lies ahead.
        ahead = delta if remaining is None else remaining
        if not 0 <= ahead <= delta:
            raise ValueError("remaining distance must lie inside the step")
        return any(ahead > p.safe_interval or delta * p.upper > self.angle for p in probes)
