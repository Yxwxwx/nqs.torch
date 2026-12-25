"""One-step Lanczos post-processing for frozen single ground states and symmetry energy diagnostics.

Implements:
  - ``LanczosWavefunction``: frozen, mutation-isolated, deterministic single-state callable
    wavefunction ``g(x) = u_0 f(x) + u_1 (H - cI) f(x)`` with SHA-256 verified save/load.
  - ``OneStepLanczos`` / ``OneStepLanczosResult``:
      * Exact full-sector reference (``FullSumState`` or ``exact=True`` on small spaces)
      * Non-enumerating MC centers + exact row action (``method="exact"``)
      * Non-enumerating MC centers + conditionally independent semistochastic 4-moment
        estimator (``method="semistochastic"``) with explicit ``deploy_mode``
        (``"deterministic"`` or ``"estimate_only"`` — never deploys noisy stochastic amplitudes)
      * Strict A (fit) / V (paired selection) / B (independent report) isolation with
        Vehtari rank-normalized & folded split-Rhat + bulk/tail ESS certification gates.
  - ``projected_energy_diagnostic``: optional §6.2 energy & sector-weight diagnostic for
    ``SymmetryProjected`` supporting two-sided evaluation and explicit commuting-symmetry
    shortcut ``<Pf|Hf>/<Pf|Pf>`` with ``<Pf|f>`` cross-check.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Literal, Sequence

import numpy as np
import torch
from scipy.stats import norm, rankdata
from scipy.stats import t as student_t
from torch import nn

from nqs_torch._wavefunction import scaled_wavefunction
from nqs_torch.local_energy import apply_operator, apply_operator_pair
from nqs_torch.models._refinement import (
    _module_digest,
    _tensor_digest,
    freeze_wavefunction_module,
)
from nqs_torch.models.multistate import _same_space

from ._refinement import (
    _DefensiveFermionPrior,
    _derive_seed,
    _make_gen,
    _sample_defensive_mh,
    _sync,
)

LanczosStatus = Literal[
    "accepted",
    "no_gain",
    "unresolved",
    "invalid",
    "estimate_only",
]


def _hamiltonian_fingerprint(H: Any, space: Any, *, probe_rows: torch.Tensor | None = None) -> str:
    """Compute a deterministic content fingerprint of ``H`` without enumerating large sectors."""
    h = sha256()
    dims = tuple(int(d) for d in space.dims)
    h.update(f"dims:{dims}|dim:{int(space.index.dimension)}".encode("utf-8"))
    if probe_rows is None:
        dim = int(space.index.dimension)
        if dim <= 64:
            probe_rows = space.index.unrank(torch.arange(min(dim, 8), dtype=torch.int64))
        else:
            # Deterministic valid state via _DefensiveFermionPrior without full-sector unrank
            prior = _DefensiveFermionPrior(
                space, core_rows=None, core_keys=None, ref_row=None, device=torch.device("cpu")
            )
            gen = torch.Generator(device="cpu").manual_seed(20261225)
            probe_rows = prior.sample(4, gen)
    rows_cpu = probe_rows.detach().to(device="cpu", dtype=torch.int64)
    conn = H.connections(rows_cpu)
    h.update(_tensor_digest(rows_cpu).encode("utf-8"))
    h.update(_tensor_digest(conn.diagonal).encode("utf-8"))
    h.update(_tensor_digest(conn.row_offsets).encode("utf-8"))
    if len(conn.values) > 0:
        # Sort within each row by destination rank for permutation-invariant digest
        rk = space.index.rank(conn.states)
        offs = conn.row_offsets.detach().cpu().tolist()
        for r_i in range(len(rows_cpu)):
            s0, s1 = int(offs[r_i]), int(offs[r_i + 1])
            if s1 > s0:
                ord_i = torch.argsort(rk[s0:s1])
                h.update(_tensor_digest(rk[s0:s1][ord_i]).encode("utf-8"))
                h.update(_tensor_digest(conn.values[s0:s1][ord_i]).encode("utf-8"))
    return h.hexdigest()


def _eval_single_amp(
    model: nn.Module, x: torch.Tensor, log_scale: float | torch.Tensor = 0.0
) -> torch.Tensor:
    """Evaluate node-safe single-state raw amplitude ``[B]``."""
    amp_fn = getattr(model, "amplitude", None)
    if callable(amp_fn):
        out = amp_fn(x, log_scale=log_scale)
    else:
        s_t = torch.as_tensor(log_scale, dtype=torch.float64, device=x.device)
        out = scaled_wavefunction(model, x, s_t)
    if out.ndim == 2 and out.shape[1] == 1:
        out = out[:, 0]
    if out.ndim != 1:
        raise ValueError(f"expected single-state amplitude [B], got shape {tuple(out.shape)}")
    return out


def _solve_lanczos_2x2(
    moments: np.ndarray,
    c_shift: float,
    *,
    rank_tol: float = 1e-10,
) -> dict[str, Any]:
    """Solve the 2x2 shifted Lanczos pencil ``K_c u = lambda S u`` for ``m = [m0, m1, m2, m3]``.

    Never invents a second direction via ridge when the state is an exact eigenstate (rank_one),
    and never clamps negative Gram eigenvalues to report success.
    """
    m = np.asarray(moments, dtype=np.float64).reshape(4)
    if not np.isfinite(m).all():
        return {"status": "unresolved", "reason": "nonfinite_moments"}
    m0, m1, m2, m3 = float(m[0]), float(m[1]), float(m[2]), float(m[3])
    if m0 <= 0.0:
        return {"status": "unresolved", "reason": "nonpositive_m0"}
    e_bare = c_shift + m1 / m0
    if m2 < -1e-12 * max(m0, abs(m1), 1.0):
        return {"status": "unresolved", "reason": "negative_m2", "bare_energy_Eh": e_bare}

    S = np.array([[m0, m1], [m1, m2]], dtype=np.float64)
    K_c = np.array([[m1, m2], [m2, m3]], dtype=np.float64)

    schur = m2 - (m1 * m1) / m0
    scale_ref = max(abs(m2), abs(m0), 1e-300)
    if schur < -1e-8 * scale_ref:
        return {
            "status": "unresolved",
            "reason": f"indefinite_gram(schur={schur:.3e})",
            "bare_energy_Eh": e_bare,
            "schur": schur,
        }
    if schur <= rank_tol * scale_ref or m2 <= rank_tol * max(m0, 1e-300):
        u_bare = np.array([1.0 / np.sqrt(m0), 0.0], dtype=np.float64)
        return {
            "status": "rank_one",
            "reason": "exact_eigenstate_or_rank_one",
            "bare_energy_Eh": e_bare,
            "energy_Eh": e_bare,
            "gain_Eh": 0.0,
            "coeffs": u_bare,
            "effective_rank": 1,
            "cond_raw": float("inf"),
            "cond_balanced": float("inf"),
            "schur": max(schur, 0.0),
        }

    # Column-balanced Gram conditioning
    d = np.array([m0, m2], dtype=np.float64)
    inv_sqrt = 1.0 / np.sqrt(d)
    S_bal = (inv_sqrt[:, None] * S) * inv_sqrt[None, :]
    S_bal = 0.5 * (S_bal + S_bal.T)
    ev_raw = np.linalg.eigvalsh(S)
    cond_raw = float(ev_raw[-1] / ev_raw[0]) if ev_raw[0] > 0 else float("inf")
    ev_bal, U_bal = np.linalg.eigh(S_bal)
    if ev_bal[0] <= rank_tol * ev_bal[-1]:
        u_bare = np.array([1.0 / np.sqrt(m0), 0.0], dtype=np.float64)
        return {
            "status": "rank_one",
            "reason": "balanced_rank_one",
            "bare_energy_Eh": e_bare,
            "energy_Eh": e_bare,
            "gain_Eh": 0.0,
            "coeffs": u_bare,
            "effective_rank": 1,
            "cond_raw": cond_raw,
            "cond_balanced": float(ev_bal[-1] / max(ev_bal[0], 1e-300)),
            "schur": schur,
        }
    cond_bal = float(ev_bal[-1] / ev_bal[0])

    # Symmetric whitening in balanced coordinates, mapped back to physical [f, r] coordinates
    W_bal = U_bal / np.sqrt(ev_bal)[None, :]
    W_phys = inv_sqrt[:, None] * W_bal
    K_w = W_phys.T @ K_c @ W_phys
    K_w = 0.5 * (K_w + K_w.T)
    evals, evecs = np.linalg.eigh(K_w)
    u = W_phys @ evecs[:, 0]
    # Canonical global sign: leading largest-magnitude component positive
    idx_max = int(np.argmax(np.abs(u)))
    if u[idx_max] < 0:
        u = -u
    e_cand = float(c_shift + evals[0])
    return {
        "status": "ok",
        "reason": "rank_two_ok",
        "bare_energy_Eh": e_bare,
        "energy_Eh": e_cand,
        "gain_Eh": float(e_bare - e_cand),
        "coeffs": u.astype(np.float64),
        "effective_rank": 2,
        "cond_raw": cond_raw,
        "cond_balanced": cond_bal,
        "schur": schur,
    }


def _split_rhat_and_ess_1d(arr: np.ndarray) -> tuple[float, float]:
    """Compute split-Rhat and Geyer IPS ESS on a 2D ``[M, N]`` array (``M >= 2, N >= 4``)."""
    m_ch, n_st = arr.shape
    half = n_st // 2
    split = np.concatenate([arr[:, :half], arr[:, half : 2 * half]], axis=0)
    ms, ns = split.shape
    means = split.mean(axis=1)
    vars_ = split.var(axis=1, ddof=1)
    w_var = float(vars_.mean())
    b_var = float(ns * means.var(ddof=1))
    var_hat = ((ns - 1.0) / float(ns)) * w_var + b_var / float(ns)
    if w_var <= 1e-300:
        if b_var <= 1e-300:
            return 1.0, float(m_ch * n_st)
        return float("inf"), 1.0
    rhat = float(np.sqrt(max(var_hat, w_var) / w_var))

    centered = split - means[:, None]
    max_lag = min(ns - 1, 64)
    rho_vals: list[float] = []
    for lag in range(1, max_lag + 1):
        cov_l = float(np.mean(np.sum(centered[:, :-lag] * centered[:, lag:], axis=1) / float(ns)))
        rho_vals.append(1.0 - (w_var - cov_l) / max(var_hat, 1e-300))
    tau = 1.0
    for k in range(0, len(rho_vals) - 1, 2):
        pair = rho_vals[k] + rho_vals[k + 1]
        if pair <= 0.0:
            break
        tau += 2.0 * pair
    tau = max(tau, 1.0)
    ess = float((ms * ns) / tau)
    return rhat, ess


def _rank_folded_split_rhat_ess(
    chains_2d: np.ndarray, *, accept_rate: float | None = None
) -> dict[str, Any]:
    """Vehtari et al. (2019) rank-normalized & folded split-Rhat plus bulk/tail ESS.

    Distinguishes true constant traces (e.g. exact eigenstate with active chain moves) from
    frozen chains (``accept_rate <= 0``), which fail certification.
    """
    arr = np.asarray(chains_2d, dtype=np.float64)
    if arr.ndim != 2:
        return {"status": "invalid_shape", "rhat": None, "bulk_ess": None, "tail_ess": None}
    m_ch, n_st = arr.shape
    if m_ch < 2 or n_st < 4:
        return {
            "status": "insufficient_samples_per_chain",
            "rhat": None,
            "bulk_ess": None,
            "tail_ess": None,
        }
    if not np.isfinite(arr).all():
        return {"status": "nonfinite_trace", "rhat": None, "bulk_ess": None, "tail_ess": None}

    if accept_rate is not None and accept_rate <= 0.0:
        return {
            "status": "frozen_chain",
            "rhat": float("inf"),
            "rhat_raw": float("inf"),
            "bulk_ess": 0.0,
            "tail_ess": 0.0,
        }

    # Check exact constant trace
    if float(np.max(arr) - np.min(arr)) <= 1e-300:
        return {
            "status": "constant_trace",
            "rhat": 1.0,
            "rhat_raw": 1.0,
            "bulk_ess": float(m_ch * n_st),
            "tail_ess": float(m_ch * n_st),
        }

    rhat_raw, ess_raw = _split_rhat_and_ess_1d(arr)

    def _rank_norm(x2d: np.ndarray) -> np.ndarray:
        flat = x2d.ravel()
        ranks = rankdata(flat, method="average")
        u = (ranks - 0.375) / (len(flat) + 0.25)
        return norm.ppf(np.clip(u, 1e-12, 1.0 - 1e-12)).reshape(x2d.shape)

    z_bulk = _rank_norm(arr)
    rhat_rank, bulk_ess = _split_rhat_and_ess_1d(z_bulk)

    folded = np.abs(arr - np.median(arr))
    z_fold = _rank_norm(folded)
    rhat_fold, _ = _split_rhat_and_ess_1d(z_fold)

    q05, q95 = float(np.quantile(arr, 0.05)), float(np.quantile(arr, 0.95))
    _, ess_q05 = _split_rhat_and_ess_1d((arr <= q05).astype(np.float64))
    _, ess_q95 = _split_rhat_and_ess_1d((arr <= q95).astype(np.float64))
    tail_ess = float(min(ess_q05, ess_q95))

    return {
        "status": "ok",
        "rhat": float(max(rhat_rank, rhat_fold)),
        "rhat_rank": float(rhat_rank),
        "rhat_folded": float(rhat_fold),
        "rhat_raw": float(rhat_raw),
        "ess_raw": float(ess_raw),
        "bulk_ess": float(bulk_ess),
        "tail_ess": float(tail_ess),
    }


class LanczosWavefunction(nn.Module):
    """Frozen, deterministic one-step Lanczos wavefunction ``g(x) = u_0 f(x) + u_1 (H - cI) f(x)``.

    Single-state contract: ``forward([B, L]) -> [B]`` (complex log-amplitude with exact ``-inf``
    at nodes) and ``amplitude([B, L], log_scale=s) -> [B]`` (``e^{-s} g(x)``).
    Never exposes ``n_states`` or ``conditional_log_probs``.
    """

    def __init__(
        self,
        H: Any,
        base_model: nn.Module,
        *,
        coeffs: Sequence[float] | np.ndarray | torch.Tensor,
        center_c: float,
        chunk_size: int = 1024,
        label: str = "lanczos",
        metadata: dict[str, Any] | None = None,
        already_frozen: bool = False,
        h_fingerprint: str | None = None,
    ) -> None:
        super().__init__()
        if hasattr(base_model, "n_states"):
            raise ValueError("LanczosWavefunction supports single-state wavefunctions only")
        self.H = H
        self.space = H.space
        self.base_model = base_model if already_frozen else freeze_wavefunction_module(base_model)
        self.center_c = float(center_c)
        self.chunk_size = int(chunk_size)
        self.label = str(label)
        self.metadata: dict[str, Any] = copy.deepcopy(metadata or {})

        dev = torch.device("cpu")
        for t in (*self.base_model.parameters(), *self.base_model.buffers()):
            dev = t.device
            break
        c_t = torch.as_tensor(coeffs, dtype=torch.float64, device=dev).reshape(2).clone()
        self.register_buffer("coeffs", c_t)
        self._h_fingerprint = (
            str(h_fingerprint)
            if h_fingerprint is not None
            else _hamiltonian_fingerprint(self.H, self.space)
        )

        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @property
    def is_bare(self) -> bool:
        return abs(float(self.coeffs[1].item())) == 0.0

    @property
    def real_amplitudes(self) -> bool:
        return bool(getattr(self.base_model, "real_amplitudes", False))

    @torch.no_grad()
    def amplitude(self, x: torch.Tensor, *, log_scale: float | torch.Tensor = 0.0) -> torch.Tensor:
        """Evaluate deterministic ``e^{-log_scale} (u_0 f(x) + u_1 (H - cI) f(x))`` of shape ``[B]``."""
        dev = x.device
        n = len(x)
        if n == 0:
            return torch.empty(0, dtype=torch.float64, device=dev)
        u0 = self.coeffs[0].to(dev)
        u1 = self.coeffs[1].to(dev)
        f_x = _eval_single_amp(self.base_model, x, log_scale=log_scale)
        if abs(float(u1.item())) == 0.0:
            return u0.to(f_x.dtype) * f_x

        hf_x = apply_operator(
            self.H,
            self.base_model,
            x,
            log_scale=log_scale,
            method="exact",
            chunk_size=self.chunk_size,
        )
        if hf_x.ndim == 2 and hf_x.shape[1] == 1:
            hf_x = hf_x[:, 0]
        tdtype = torch.promote_types(f_x.dtype, hf_x.dtype)
        r_x = hf_x.to(tdtype) - self.center_c * f_x.to(tdtype)
        return u0.to(tdtype) * f_x.to(tdtype) + u1.to(tdtype) * r_x

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate log-amplitude ``[B]`` with exact nodal ``-inf`` and zero NaN."""
        dev = x.device
        n = len(x)
        if n == 0:
            return torch.empty(0, dtype=torch.complex128, device=dev)
        # Use detached per-row log scale from base_model to avoid overflow on extreme rows
        base_logs = self.base_model(x)
        if base_logs.ndim == 2 and base_logs.shape[1] == 1:
            base_logs = base_logs[:, 0]
        re = base_logs.real.to(torch.float64)
        shift = torch.where(torch.isfinite(re), re, torch.zeros_like(re))
        amp_s = self.amplitude(x, log_scale=shift)
        mag = amp_s.abs()
        nz = mag > 0
        safe_mag = torch.where(nz, mag, torch.ones_like(mag))
        log_abs = torch.where(
            nz, safe_mag.log() + shift.to(mag.dtype), torch.full_like(mag, -torch.inf)
        )
        if amp_s.is_complex():
            phase = torch.where(nz, amp_s.angle(), torch.zeros_like(mag))
        else:
            phase = torch.where(
                nz & (amp_s < 0), torch.full_like(mag, torch.pi), torch.zeros_like(mag)
            )
        return torch.complex(log_abs, phase)

    def deploy_digest(self) -> str:
        h = sha256()
        h.update(
            f"label:{self.label}|c:{self.center_c:.17g}|H:{self._h_fingerprint}".encode("utf-8")
        )
        h.update(_tensor_digest(self.coeffs).encode("utf-8"))
        h.update(_module_digest(self.base_model).encode("utf-8"))
        return h.hexdigest()

    def to_state_dict_payload(self) -> dict[str, Any]:
        return {
            "format": "nqs_torch.LanczosWavefunction.v1",
            "label": self.label,
            "center_c": self.center_c,
            "chunk_size": self.chunk_size,
            "coeffs": self.coeffs.detach().cpu(),
            "space_dims": tuple(int(d) for d in self.space.dims),
            "space_dim": int(self.space.index.dimension),
            "h_fingerprint": self._h_fingerprint,
            "base_model_state_dict": {
                k: (v.detach().cpu() if isinstance(v, torch.Tensor) else copy.deepcopy(v))
                for k, v in self.base_model.state_dict().items()
            },
            "metadata": copy.deepcopy(self.metadata),
            "deploy_digest": self.deploy_digest(),
        }

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.to_state_dict_payload(), p)
        return p

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        H: Any,
        model: nn.Module | Callable[[], nn.Module],
        device: str | torch.device = "cpu",
        verify: bool = True,
    ) -> LanczosWavefunction:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        if payload.get("format") != "nqs_torch.LanczosWavefunction.v1":
            raise ValueError(f"unsupported LanczosWavefunction format: {payload.get('format')!r}")
        dev = torch.device(device)
        if tuple(int(d) for d in H.space.dims) != tuple(payload["space_dims"]) or int(
            H.space.index.dimension
        ) != int(payload["space_dim"]):
            raise ValueError("supplied Hamiltonian Space does not match saved LanczosWavefunction")
        h_fp = _hamiltonian_fingerprint(H, H.space)
        if verify and h_fp != payload.get("h_fingerprint"):
            raise ValueError(
                "Hamiltonian fingerprint mismatch on LanczosWavefunction.load "
                "(mismatched integrals, ecore, or orbital order)"
            )
        mod = (
            model()
            if callable(model) and not isinstance(model, nn.Module)
            else copy.deepcopy(model)
        )
        assert isinstance(mod, nn.Module)
        mod.load_state_dict(payload["base_model_state_dict"], strict=True)
        mod = freeze_wavefunction_module(mod.to(dev))
        obj = cls(
            H,
            mod,
            coeffs=payload["coeffs"].to(dev),
            center_c=float(payload["center_c"]),
            chunk_size=int(payload.get("chunk_size", 1024)),
            label=str(payload.get("label", "lanczos")),
            metadata=payload.get("metadata"),
            already_frozen=True,
            h_fingerprint=h_fp,
        )
        if verify and obj.deploy_digest() != payload.get("deploy_digest"):
            raise ValueError("LanczosWavefunction deploy_digest mismatch on reload")
        return obj


@dataclass
class OneStepLanczosResult:
    """Complete result of one :class:`OneStepLanczos.solve` invocation."""

    state: LanczosWavefunction
    original_state: LanczosWavefunction
    candidate_state: LanczosWavefunction | None
    selected: str
    status: LanczosStatus
    reason: str
    coeffs: np.ndarray
    center_c: float
    bare_energy_Eh: float
    candidate_energy_Eh: float
    a_fit: dict[str, Any]
    v_selection: dict[str, Any]
    b_audit: dict[str, Any]
    costs: dict[str, float]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def audit(self) -> dict[str, Any]:
        return self.b_audit

    def save(self, path: str | Path) -> Path:
        return self.state.save(path)


class OneStepLanczos:
    """Optional post-processing one-step Lanczos refinement for a frozen single ground state."""

    def __init__(
        self,
        H: Any,
        *,
        method: Literal["exact", "semistochastic"] = "exact",
        threshold: float = 1e-3,
        n_draws: int = 1000,
        outer_draws: int = 2,
        outer_threshold: float = float("inf"),
        deploy_mode: Literal["deterministic", "estimate_only"] = "deterministic",
        chunk_size: int = 1024,
        n_centers_a: int = 1024,
        n_centers_v: int = 2048,
        n_centers_b: int = 2048,
        v_groups: int = 16,
        b_groups: int = 16,
        n_chains: int = 16,
        n_discard: int = 128,
        thin: int = 4,
        alpha: float = 0.80,
        rank_tol: float = 1e-10,
        family_alpha: float = 0.05,
        exact_tol_Eh: float = 1e-12,
        max_group_mass: float = 0.25,
        max_rhat: float = 1.15,
        min_bulk_ess: float = 64.0,
        min_tail_ess: float = 32.0,
        center_c: float | None = None,
    ) -> None:
        if method not in ("exact", "semistochastic"):
            raise ValueError(
                f"OneStepLanczos method must be 'exact' or 'semistochastic', got {method!r} "
                "(note: method='direct' is a sampling provider, not exact row action)"
            )
        if deploy_mode not in ("deterministic", "estimate_only"):
            raise ValueError(
                f"deploy_mode must be 'deterministic' or 'estimate_only', got {deploy_mode!r}"
            )
        if outer_draws < 1:
            raise ValueError("outer_draws must be >= 1")
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1) to guarantee full support, got {alpha}")

        self.H = H
        self.space = H.space
        self.method = method
        self.threshold = float(threshold)
        self.n_draws = int(n_draws)
        self.outer_draws = int(outer_draws)
        self.outer_threshold = float(outer_threshold)
        self.deploy_mode = deploy_mode
        self.chunk_size = int(chunk_size)
        self.n_centers_a = int(n_centers_a)
        self.n_centers_v = int(n_centers_v)
        self.n_centers_b = int(n_centers_b)
        self.v_groups = int(v_groups)
        self.b_groups = int(b_groups)
        self.n_chains = int(n_chains)
        self.n_discard = int(n_discard)
        self.thin = int(thin)
        self.alpha = float(alpha)
        self.rank_tol = float(rank_tol)
        self.family_alpha = float(family_alpha)
        self.exact_tol_Eh = float(exact_tol_Eh)
        self.max_group_mass = float(max_group_mass)
        self.max_rhat = float(max_rhat)
        self.min_bulk_ess = float(min_bulk_ess)
        self.min_tail_ess = float(min_tail_ess)
        self.center_c = center_c

    def _extract_single_model(self, state: Any) -> tuple[nn.Module, torch.device, bool]:
        is_fullsum = type(state).__name__ == "FullSumState"
        if type(state).__name__ == "MultiState" or hasattr(state, "states"):
            raise ValueError(
                "OneStepLanczos supports frozen single ground states only (multi-state rejected)"
            )
        if isinstance(state, nn.Module):
            mod = state
        elif hasattr(state, "model") and isinstance(state.model, nn.Module):
            mod = state.model
        else:
            raise TypeError(f"unsupported state type for OneStepLanczos: {type(state).__name__}")
        if hasattr(mod, "n_states") and int(getattr(mod, "n_states")) != 1:
            raise ValueError(
                "OneStepLanczos supports single-state wavefunctions only (n_states > 1 rejected)"
            )
        if hasattr(mod, "n_states"):
            raise ValueError("OneStepLanczos rejects multi-state modules exposing n_states")
        mod_sp = getattr(mod, "space", None)
        if mod_sp is not None and not _same_space(self.space, mod_sp):
            raise ValueError("input state Hilbert Space does not match Hamiltonian Space")
        dev = torch.device("cpu")
        for t in (*mod.parameters(), *mod.buffers()):
            dev = t.device
            break
        return mod, dev, is_fullsum

    @torch.no_grad()
    def _row_moments_exact(
        self,
        frozen_f: nn.Module,
        x: torch.Tensor,
        c_shift: float,
    ) -> tuple[torch.Tensor, dict[str, int]]:
        """Compute exact per-row 4-moment contributions ``[B, 4]`` without building global H^2.

        Deduplicates one-hop neighbors per chunk so each unique neighbor evaluates exact ``r(y)`` once.
        """
        dev = x.device
        n = len(x)
        out = torch.zeros((n, 4), dtype=torch.float64, device=dev)
        stats = {"row_actions": 0, "total_neighbors": 0, "unique_neighbors": 0}
        if n == 0:
            return out, stats

        for start in range(0, n, self.chunk_size):
            xb = x[start : start + self.chunk_size]
            nb = len(xb)
            fx = _eval_single_amp(frozen_f, xb)
            hfx = apply_operator(self.H, frozen_f, xb, method="exact", chunk_size=self.chunk_size)
            if hfx.ndim == 2 and hfx.shape[1] == 1:
                hfx = hfx[:, 0]
            stats["row_actions"] += nb
            tdtype = torch.promote_types(fx.dtype, hfx.dtype)
            fx_t = fx.to(tdtype)
            rx = hfx.to(tdtype) - c_shift * fx_t

            conn = self.H.connections(xb)
            diag_a = conn.diagonal.to(tdtype) - c_shift
            ar_x = diag_a * rx
            if len(conn.values) > 0:
                stats["total_neighbors"] += len(conn.values)
                bra = torch.arange(nb, device=dev, dtype=torch.int64).repeat_interleave(
                    conn.row_offsets.diff(), output_size=len(conn.values)
                )
                uniq_y, inv_y = torch.unique(conn.states, dim=0, return_inverse=True)
                stats["unique_neighbors"] += len(uniq_y)
                fy = _eval_single_amp(frozen_f, uniq_y)
                hfy = apply_operator(
                    self.H, frozen_f, uniq_y, method="exact", chunk_size=self.chunk_size
                )
                if hfy.ndim == 2 and hfy.shape[1] == 1:
                    hfy = hfy[:, 0]
                stats["row_actions"] += len(uniq_y)
                ydt = torch.promote_types(tdtype, torch.promote_types(fy.dtype, hfy.dtype))
                if ydt != tdtype:
                    tdtype = ydt
                    fx_t = fx_t.to(tdtype)
                    rx = rx.to(tdtype)
                    ar_x = ar_x.to(tdtype)
                ry_uniq = hfy.to(tdtype) - c_shift * fy.to(tdtype)
                edge_contrib = conn.values.to(tdtype) * ry_uniq[inv_y]
                ar_x.index_add_(0, bra, edge_contrib)

            out[start : start + nb, 0] = (fx_t.conj() * fx_t).real.to(torch.float64)
            out[start : start + nb, 1] = (fx_t.conj() * rx).real.to(torch.float64)
            out[start : start + nb, 2] = (rx.conj() * rx).real.to(torch.float64)
            out[start : start + nb, 3] = (rx.conj() * ar_x).real.to(torch.float64)

        return out, stats

    @torch.no_grad()
    def _row_moments_semistochastic(
        self,
        frozen_f: nn.Module,
        x: torch.Tensor,
        c_shift: float,
        *,
        gen_pair: torch.Generator,
        gen_outer: torch.Generator,
        gen_endpoint: torch.Generator,
    ) -> tuple[torch.Tensor, dict[str, int]]:
        """Conditionally independent 4-moment estimator (§5.2) with signed ``v2`` and independent outer edges.

        - Center pair ``(a_x, b_x)`` from ``apply_operator_pair`` (conditionally independent replicas).
        - Outer edges sampled from ``H.connections(x)`` proportional to ``|H_{xy}|`` (with optional
          deterministic strong outer edges ``|H_{xy}| >= outer_threshold``).
        - Endpoint actions ``t_y`` evaluated with a strictly independent ``gen_endpoint`` stream.
        """
        dev = x.device
        n = len(x)
        out = torch.zeros((n, 4), dtype=torch.float64, device=dev)
        stats = {
            "center_pair_calls": 0,
            "det_outer_edges": 0,
            "rand_outer_edges": 0,
            "endpoint_evals": 0,
        }
        if n == 0:
            return out, stats

        for start in range(0, n, self.chunk_size):
            xb = x[start : start + self.chunk_size]
            nb = len(xb)
            fx = _eval_single_amp(frozen_f, xb)
            if self.threshold <= 0.0:
                hf = apply_operator(
                    self.H, frozen_f, xb, method="exact", chunk_size=self.chunk_size
                )
                if hf.ndim == 2 and hf.shape[1] == 1:
                    hf = hf[:, 0]
                ha, hb = hf, hf
            else:
                ha, hb = apply_operator_pair(
                    self.H,
                    frozen_f,
                    xb,
                    method="semistochastic",
                    threshold=self.threshold,
                    n_draws=self.n_draws,
                    generator=gen_pair,
                    chunk_size=self.chunk_size,
                )
                if ha.ndim == 2 and ha.shape[1] == 1:
                    ha = ha[:, 0]
                if hb.ndim == 2 and hb.shape[1] == 1:
                    hb = hb[:, 0]
            stats["center_pair_calls"] += nb

            tdtype = torch.promote_types(fx.dtype, torch.promote_types(ha.dtype, hb.dtype))
            fx_t = fx.to(tdtype)
            ax = ha.to(tdtype) - c_shift * fx_t
            bx = hb.to(tdtype) - c_shift * fx_t
            rbar = 0.5 * (ax + bx)

            v0 = (fx_t.conj() * fx_t).real.to(torch.float64)
            v1 = (fx_t.conj() * rbar).real.to(torch.float64)
            v2 = (ax.conj() * bx).real.to(torch.float64)

            conn = self.H.connections(xb)
            dx = conn.diagonal.real.to(torch.float64) - c_shift
            zx = torch.zeros(nb, dtype=tdtype, device=dev)

            if len(conn.values) > 0:
                offs = conn.row_offsets.detach().cpu().tolist()
                sel_bra: list[int] = []
                sel_edge_idx: list[int] = []
                sel_weight: list[complex | float] = []
                vals_all = conn.values
                if vals_all.is_complex() and not tdtype.is_complex:
                    tdtype = torch.complex128
                    fx_t = fx_t.to(tdtype)
                    rbar = rbar.to(tdtype)
                    zx = zx.to(tdtype)
                abs_all = vals_all.abs().to(torch.float64)
                l_draws = self.outer_draws

                for r_i in range(nb):
                    s0, s1 = int(offs[r_i]), int(offs[r_i + 1])
                    if s1 <= s0:
                        continue
                    v_row = vals_all[s0:s1]
                    a_row = abs_all[s0:s1]
                    strong = a_row >= self.outer_threshold
                    if bool(strong.any()):
                        s_idx = torch.nonzero(strong, as_tuple=False).reshape(-1).tolist()
                        for j in s_idx:
                            sel_bra.append(r_i)
                            sel_edge_idx.append(s0 + j)
                            sel_weight.append(v_row[j].item())
                        stats["det_outer_edges"] += len(s_idx)
                    weak = (~strong) & (a_row > 0.0)
                    if bool(weak.any()):
                        w_idx = torch.nonzero(weak, as_tuple=False).reshape(-1)
                        a_w = a_row[w_idx]
                        w_sum = float(a_w.sum().item())
                        if w_sum > 0.0:
                            probs = a_w / w_sum
                            draws = torch.multinomial(
                                probs, num_samples=l_draws, replacement=True, generator=gen_outer
                            )
                            stats["rand_outer_edges"] += l_draws
                            for d_j in draws.tolist():
                                orig_j = int(w_idx[d_j].item())
                                p_j = float(probs[d_j].item())
                                # Each draw carries H_{xy} / (L * p(y|x)); never compress two draws to share noise!
                                sel_bra.append(r_i)
                                sel_edge_idx.append(s0 + orig_j)
                                sel_weight.append(v_row[orig_j].item() / (float(l_draws) * p_j))

                if sel_bra:
                    bra_t = torch.tensor(sel_bra, dtype=torch.int64, device=dev)
                    eidx_t = torch.tensor(sel_edge_idx, dtype=torch.int64, device=dev)
                    wt_t = torch.tensor(sel_weight, dtype=tdtype, device=dev)
                    ep_states = conn.states[eidx_t]
                    stats["endpoint_evals"] += len(ep_states)
                    f_ep = _eval_single_amp(frozen_f, ep_states)
                    if self.threshold <= 0.0:
                        hf_ep = apply_operator(
                            self.H, frozen_f, ep_states, method="exact", chunk_size=self.chunk_size
                        )
                    else:
                        hf_ep = apply_operator(
                            self.H,
                            frozen_f,
                            ep_states,
                            method="semistochastic",
                            threshold=self.threshold,
                            n_draws=self.n_draws,
                            generator=gen_endpoint,
                            chunk_size=self.chunk_size,
                        )
                    if hf_ep.ndim == 2 and hf_ep.shape[1] == 1:
                        hf_ep = hf_ep[:, 0]
                    t_ep = hf_ep.to(tdtype) - c_shift * f_ep.to(tdtype)
                    zx.index_add_(0, bra_t, wt_t * t_ep)

            v3 = dx * v2 + (rbar.conj() * zx).real.to(torch.float64)
            out[start : start + nb, 0] = v0
            out[start : start + nb, 1] = v1
            out[start : start + nb, 2] = v2
            out[start : start + nb, 3] = v3

        return out, stats

    @torch.no_grad()
    def _evaluate_moments_on_panel(
        self,
        frozen_f: nn.Module,
        prior: _DefensiveFermionPrior,
        *,
        c_shift: float,
        tau: float,
        n_centers: int,
        n_groups: int,
        seed: int,
        panel_role: str,
        device: torch.device,
        u_cand: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Evaluate 4 moments on ``n_groups`` independent defensive-MH chain groups with real chain diagnostics."""
        t0 = perf_counter()
        per_group = max(16, n_centers // max(n_groups, 1))
        nc_g = (
            min(max(2, self.n_chains), max(2, per_group // 4))
            if per_group >= 8
            else max(1, per_group)
        )

        def _density(xq: torch.Tensor) -> torch.Tensor:
            amp = _eval_single_amp(frozen_f, xq)
            return amp.abs().square().to(torch.float64) / tau

        g_moments = np.zeros((n_groups, 4), dtype=np.float64)
        tr_m_list: list[np.ndarray] = []  # each [nc_act, nw_act, 4]
        acc_rates: list[float] = []
        op_stats_tot: dict[str, int] = {}

        for g_idx in range(n_groups):
            uniq_x, counts, s_val, _, _, tr = _sample_defensive_mh(
                prior,
                _density,
                n_samples=per_group,
                n_chains=nc_g,
                n_discard=self.n_discard,
                thin=self.thin,
                alpha=self.alpha,
                gen=_make_gen(device, _derive_seed(seed, f"{panel_role}_mh", g_idx)),
                return_trace=True,
            )
            acc_rates.append(float(tr["accept_rate"]))
            inv_idx = tr["inv"]
            nw_act = int(tr["n_waves"])
            nc_act = int(tr["n_chains"])
            n_full = nw_act * nc_act
            w_u = 1.0 / s_val.clamp_min(1e-300)

            if self.method == "exact":
                v_u, st = self._row_moments_exact(frozen_f, uniq_x, c_shift)
            else:
                # Independent streams per group (never share noise across groups!)
                v_u, st = self._row_moments_semistochastic(
                    frozen_f,
                    uniq_x,
                    c_shift,
                    gen_pair=_make_gen(device, _derive_seed(seed, f"{panel_role}_pair", g_idx)),
                    gen_outer=_make_gen(device, _derive_seed(seed, f"{panel_role}_outer", g_idx)),
                    gen_endpoint=_make_gen(device, _derive_seed(seed, f"{panel_role}_ep", g_idx)),
                )
            for k_s, v_s in st.items():
                op_stats_tot[k_s] = op_stats_tot.get(k_s, 0) + int(v_s)

            # Weighted per-unique-row moments [U, 4]
            wm_u = w_u[:, None] * v_u
            g_moments[g_idx] = (
                (counts.to(torch.float64)[:, None] * wm_u).sum(dim=0).detach().cpu().numpy()
            )

            if n_full > 0 and nw_act >= 1:
                inv_tr = inv_idx[:n_full]
                # [nc_act, nw_act, 4]
                tr_4 = (
                    wm_u[inv_tr].reshape(nw_act, nc_act, 4).permute(1, 0, 2).detach().cpu().numpy()
                )
                tr_m_list.append(tr_4)

        tot_m = g_moments.sum(axis=0)
        loo_m = tot_m[None, :] - g_moments  # [G, 4]
        fac = (n_groups - 1.0) / float(n_groups)
        mean_acc = float(np.mean(acc_rates)) if acc_rates else 0.0

        out: dict[str, Any] = {
            "panel_id": f"{panel_role}_{seed}",
            "n_groups": n_groups,
            "per_group": per_group,
            "group_moments": g_moments.tolist(),
            "total_moments": tot_m.tolist(),
            "mean_accept_rate": mean_acc,
            "op_stats": op_stats_tot,
        }

        if not (np.isfinite(tot_m).all() and tot_m[0] > 0.0 and np.all(loo_m[:, 0] > 0.0)):
            out["status"] = "unresolved"
            out["quality_issues"] = ["nonpositive_or_nonfinite_bare_norm"]
            out["seconds"] = perf_counter() - t0
            return out

        e_bare = float(c_shift + tot_m[1] / tot_m[0])
        jk_bare = c_shift + loo_m[:, 1] / loo_m[:, 0]
        se_bare = float(1000.0 * np.sqrt(fac * np.sum((jk_bare - jk_bare.mean()) ** 2)))
        max_mass_bare = float(np.max(g_moments[:, 0] / max(tot_m[0], 1e-300)))

        # Chain diagnostics on bare energy influence series: (m1 - (E_bare-c)*m0) / mean(m0)
        tr_all = np.concatenate(tr_m_list, axis=0) if len(tr_m_list) == n_groups else None
        bare_diag = {
            "status": "insufficient_samples_per_chain",
            "rhat": None,
            "bulk_ess": None,
            "tail_ess": None,
        }
        if tr_all is not None:
            d_bar = max(float(tr_all[:, :, 0].mean()), 1e-300)
            infl_bare = (tr_all[:, :, 1] - (e_bare - c_shift) * tr_all[:, :, 0]) / d_bar
            bare_diag = _rank_folded_split_rhat_ess(infl_bare, accept_rate=mean_acc)

        issues: list[str] = []
        if max_mass_bare > self.max_group_mass:
            issues.append(f"bare_weight_concentration({max_mass_bare:.3f}>{self.max_group_mass})")
        if bare_diag["status"] == "frozen_chain":
            issues.append("frozen_chain")
        if bare_diag["rhat"] is not None and (
            not np.isfinite(bare_diag["rhat"]) or bare_diag["rhat"] > self.max_rhat
        ):
            issues.append(f"bare_rhat({bare_diag['rhat']:.3f}>{self.max_rhat})")
        if bare_diag["bulk_ess"] is not None and bare_diag["bulk_ess"] < self.min_bulk_ess:
            issues.append(f"bare_bulk_ess({bare_diag['bulk_ess']:.1f}<{self.min_bulk_ess})")
        if bare_diag["tail_ess"] is not None and bare_diag["tail_ess"] < self.min_tail_ess:
            issues.append(f"bare_tail_ess({bare_diag['tail_ess']:.1f}<{self.min_tail_ess})")

        out["bare"] = {
            "energy_Eh": e_bare,
            "se_mEh": se_bare,
            "max_group_mass": max_mass_bare,
            "chain_diag": bare_diag,
        }

        if u_cand is not None:
            u = np.asarray(u_cand, dtype=np.float64).reshape(2)

            # D_u = u^T S u = u0^2 m0 + 2 u0 u1 m1 + u1^2 m2
            # N_u = u^T K_c u = u0^2 m1 + 2 u0 u1 m2 + u1^2 m3
            def _nd(m_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                du = (
                    (u[0] ** 2) * m_arr[..., 0]
                    + 2.0 * u[0] * u[1] * m_arr[..., 1]
                    + (u[1] ** 2) * m_arr[..., 2]
                )
                nu = (
                    (u[0] ** 2) * m_arr[..., 1]
                    + 2.0 * u[0] * u[1] * m_arr[..., 2]
                    + (u[1] ** 2) * m_arr[..., 3]
                )
                return nu, du

            nu_tot, du_tot = _nd(tot_m)
            nu_g, du_g = _nd(g_moments)
            nu_loo, du_loo = _nd(loo_m)
            if not (
                np.isfinite(nu_tot)
                and np.isfinite(du_tot)
                and du_tot > 0.0
                and np.all(du_loo > 0.0)
            ):
                issues.append("nonpositive_or_nonfinite_candidate_norm")
                out["candidate"] = {"status": "unresolved"}
                out["paired"] = {"status": "unresolved"}
            else:
                e_cand = float(c_shift + nu_tot / du_tot)
                jk_cand = c_shift + nu_loo / du_loo
                se_cand = float(1000.0 * np.sqrt(fac * np.sum((jk_cand - jk_cand.mean()) ** 2)))
                max_mass_cand = float(np.max(np.abs(du_g) / max(float(du_tot), 1e-300)))
                # Stable paired gain G = (m1 * D_u - m0 * N_u) / (m0 * D_u)
                gain_mEh = float(
                    1000.0 * (tot_m[1] * du_tot - tot_m[0] * nu_tot) / (tot_m[0] * du_tot)
                )
                jk_gain = (
                    1000.0 * (loo_m[:, 1] * du_loo - loo_m[:, 0] * nu_loo) / (loo_m[:, 0] * du_loo)
                )
                se_gain = float(np.sqrt(fac * np.sum((jk_gain - jk_gain.mean()) ** 2)))

                cand_diag = {
                    "status": "insufficient_samples_per_chain",
                    "rhat": None,
                    "bulk_ess": None,
                    "tail_ess": None,
                }
                gain_diag = {
                    "status": "insufficient_samples_per_chain",
                    "rhat": None,
                    "bulk_ess": None,
                    "tail_ess": None,
                }
                if tr_all is not None:
                    tr_nu, tr_du = _nd(tr_all)
                    du_bar = max(float(tr_du.mean()), 1e-300)
                    infl_cand = (tr_nu - (e_cand - c_shift) * tr_du) / du_bar
                    cand_diag = _rank_folded_split_rhat_ess(infl_cand, accept_rate=mean_acc)
                    d_bar = max(float(tr_all[:, :, 0].mean()), 1e-300)
                    infl_bare = (tr_all[:, :, 1] - (e_bare - c_shift) * tr_all[:, :, 0]) / d_bar
                    gain_diag = _rank_folded_split_rhat_ess(
                        infl_bare - infl_cand, accept_rate=mean_acc
                    )

                if max_mass_cand > self.max_group_mass:
                    issues.append(
                        f"cand_weight_concentration({max_mass_cand:.3f}>{self.max_group_mass})"
                    )
                for label_d, d_obj in (("cand", cand_diag), ("gain", gain_diag)):
                    if d_obj["rhat"] is not None and (
                        not np.isfinite(d_obj["rhat"]) or d_obj["rhat"] > self.max_rhat
                    ):
                        issues.append(f"{label_d}_rhat({d_obj['rhat']:.3f}>{self.max_rhat})")
                    if d_obj["bulk_ess"] is not None and d_obj["bulk_ess"] < self.min_bulk_ess:
                        issues.append(
                            f"{label_d}_bulk_ess({d_obj['bulk_ess']:.1f}<{self.min_bulk_ess})"
                        )
                    if d_obj["tail_ess"] is not None and d_obj["tail_ess"] < self.min_tail_ess:
                        issues.append(
                            f"{label_d}_tail_ess({d_obj['tail_ess']:.1f}<{self.min_tail_ess})"
                        )

                t95_2s = float(student_t.ppf(0.975, max(n_groups - 1, 1)))
                out["candidate"] = {
                    "status": "ok" if not issues else "unresolved",
                    "energy_Eh": e_cand,
                    "se_mEh": se_cand,
                    "max_group_mass": max_mass_cand,
                    "chain_diag": cand_diag,
                }
                out["paired"] = {
                    "status": "ok" if not issues else "unresolved",
                    "gain_mEh": gain_mEh,
                    "se_gain_mEh": se_gain,
                    "ci95_mEh": [gain_mEh - t95_2s * se_gain, gain_mEh + t95_2s * se_gain],
                    "chain_diag": gain_diag,
                    "groups": n_groups,
                }

        out["quality_issues"] = issues
        out["status"] = "unresolved" if issues else "ok"
        out["seconds"] = perf_counter() - t0
        return out

    @torch.no_grad()
    def solve(
        self,
        state: Any,
        *,
        seed: int = 0,
        exact: bool | None = None,
    ) -> OneStepLanczosResult:
        """Fit, select, and independently audit one-step Lanczos on a frozen single ground state."""
        t_total0 = perf_counter()
        raw_mod, device, is_fullsum = self._extract_single_model(state)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        frozen_f = freeze_wavefunction_module(raw_mod)
        h_fp = _hamiltonian_fingerprint(self.H, self.space)
        use_exact = is_fullsum if exact is None else bool(exact)
        if use_exact and int(self.space.index.dimension) > 100000:
            raise RuntimeError(
                f"exact mode forbidden on large Hilbert space dim={int(self.space.index.dimension)}"
            )

        t_pilot0 = perf_counter()
        prior = (
            None
            if use_exact
            else _DefensiveFermionPrior(
                self.space, core_rows=None, core_keys=None, ref_row=None, device=device
            )
        )

        # 1. Exact FullSum path vs MC path
        if use_exact:
            dim = int(self.space.index.dimension)
            all_x = self.space.index.unrank(torch.arange(dim, dtype=torch.int64, device=device))
            fx = _eval_single_amp(frozen_f, all_x)
            hfx = apply_operator(
                self.H, frozen_f, all_x, method="exact", chunk_size=self.chunk_size
            )
            if hfx.ndim == 2 and hfx.shape[1] == 1:
                hfx = hfx[:, 0]
            tdtype = torch.promote_types(fx.dtype, hfx.dtype)
            fx_t, hfx_t = fx.to(tdtype), hfx.to(tdtype)
            m0_ex = float((fx_t.conj() * fx_t).real.sum().item())
            if m0_ex <= 0.0 or not np.isfinite(m0_ex):
                raise ValueError("input wavefunction has zero or non-finite norm")
            c_shift = (
                float(self.center_c)
                if self.center_c is not None
                else float((fx_t.conj() * hfx_t).real.sum().item() / m0_ex)
            )
            t_pilot_s = perf_counter() - t_pilot0

            t_a0 = perf_counter()
            row_m, op_st = self._row_moments_exact(frozen_f, all_x, c_shift)
            m_tot = row_m.sum(dim=0).detach().cpu().numpy()
            fit = _solve_lanczos_2x2(m_tot, c_shift, rank_tol=self.rank_tol)
            t_a_s = perf_counter() - t_a0

            orig_wf = LanczosWavefunction(
                self.H,
                frozen_f,
                coeffs=[1.0, 0.0],
                center_c=c_shift,
                chunk_size=self.chunk_size,
                label="bare",
                metadata={"seed": seed},
                already_frozen=True,
                h_fingerprint=h_fp,
            )
            cand_wf: LanczosWavefunction | None = None
            selected = "bare"
            status: LanczosStatus = "no_gain"
            reason = str(fit.get("reason", "no_gain"))
            if fit["status"] == "ok":
                cand_wf = LanczosWavefunction(
                    self.H,
                    frozen_f,
                    coeffs=fit["coeffs"],
                    center_c=c_shift,
                    chunk_size=self.chunk_size,
                    label="lanczos",
                    metadata={"seed": seed, "a_energy_Eh": fit["energy_Eh"]},
                    already_frozen=True,
                    h_fingerprint=h_fp,
                )
                if fit["gain_Eh"] > self.exact_tol_Eh:
                    selected = "lanczos"
                    status = "accepted"
                    reason = "exact_variational_improvement"
            elif fit["status"] == "rank_one":
                status = "no_gain"
                reason = str(fit["reason"])
            else:
                status = "unresolved"
                reason = str(fit["reason"])

            a_fit = {
                "mode": "exact",
                "moments": m_tot.tolist(),
                "fit": {
                    k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in fit.items()
                },
                "op_stats": op_st,
            }
            v_sel = {
                "mode": "exact",
                "status": "ok",
                "gain_mEh": 1000.0 * float(fit.get("gain_Eh", 0.0)),
            }
            b_aud = {
                "mode": "exact",
                "status": "ok",
                "bare_energy_Eh": float(fit["bare_energy_Eh"]),
                "candidate_energy_Eh": float(fit.get("energy_Eh", fit["bare_energy_Eh"])),
                "gain_mEh": 1000.0 * float(fit.get("gain_Eh", 0.0)),
            }
            ret_state = cand_wf if (selected == "lanczos" and cand_wf is not None) else orig_wf
            coeffs_out = fit["coeffs"] if selected == "lanczos" else np.array([1.0, 0.0])
            bare_e = float(fit["bare_energy_Eh"])
            cand_e = float(fit.get("energy_Eh", bare_e))
            t_v_s = t_b_s = 0.0
        else:
            assert prior is not None
            # Independent pilot: calibrate tau = E_pi[|f|^2 / pi] and center_c
            gen_pil = _make_gen(device, _derive_seed(seed, "lanczos_pilot"))
            x_pil = prior.sample(min(512, max(128, self.n_centers_a // 2)), gen_pil)
            pi_pil = prior.prob(x_pil).clamp_min(1e-300)
            f_pil = _eval_single_amp(frozen_f, x_pil)
            sq_pil = f_pil.abs().square().to(torch.float64)
            tau = float((sq_pil / pi_pil).mean().item())
            tau = tau if (tau > 0.0 and np.isfinite(tau)) else 1.0
            if self.center_c is not None:
                c_shift = float(self.center_c)
            else:
                if self.method == "exact":
                    hf_pil = apply_operator(
                        self.H, frozen_f, x_pil, method="exact", chunk_size=self.chunk_size
                    )
                else:
                    hf_pil = apply_operator(
                        self.H,
                        frozen_f,
                        x_pil,
                        method="semistochastic",
                        threshold=self.threshold,
                        n_draws=self.n_draws,
                        generator=_make_gen(device, _derive_seed(seed, "lanczos_pilot_h")),
                        chunk_size=self.chunk_size,
                    )
                if hf_pil.ndim == 2 and hf_pil.shape[1] == 1:
                    hf_pil = hf_pil[:, 0]
                w_p = 1.0 / pi_pil
                num_p = float((w_p * (f_pil.conj() * hf_pil).real.to(torch.float64)).sum().item())
                den_p = float((w_p * sq_pil).sum().item())
                c_shift = (num_p / den_p) if (den_p > 0.0 and np.isfinite(num_p / den_p)) else 0.0
            t_pilot_s = perf_counter() - t_pilot0

            # Panel A: fit 4 moments & 2x2 pencil (with leave-one-group-out Schur check!)
            t_a0 = perf_counter()
            a_panel = self._evaluate_moments_on_panel(
                frozen_f,
                prior,
                c_shift=c_shift,
                tau=tau,
                n_centers=self.n_centers_a,
                n_groups=max(4, min(self.v_groups, 8)),
                seed=_derive_seed(seed, "lanczos_A"),
                panel_role="A",
                device=device,
                u_cand=None,
            )
            m_a = np.asarray(a_panel["total_moments"], dtype=np.float64)
            g_a = np.asarray(a_panel["group_moments"], dtype=np.float64)
            loo_a = m_a[None, :] - g_a
            loo_schur = loo_a[:, 2] - (loo_a[:, 1] ** 2) / np.maximum(loo_a[:, 0], 1e-300)
            fit = _solve_lanczos_2x2(m_a, c_shift, rank_tol=self.rank_tol)
            if fit["status"] == "ok" and not bool(np.all(loo_schur > 0.0)):
                fit = {
                    "status": "unresolved",
                    "reason": "nonpositive_loo_schur_on_A",
                    "bare_energy_Eh": fit["bare_energy_Eh"],
                    "loo_schur_min": float(np.min(loo_schur)),
                }
            t_a_s = perf_counter() - t_a0
            a_fit = {
                "mode": f"mc_{self.method}",
                "tau": tau,
                "panel": a_panel,
                "fit": {
                    k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in fit.items()
                },
            }

            orig_wf = LanczosWavefunction(
                self.H,
                frozen_f,
                coeffs=[1.0, 0.0],
                center_c=c_shift,
                chunk_size=self.chunk_size,
                label="bare",
                metadata={"seed": seed},
                already_frozen=True,
                h_fingerprint=h_fp,
            )
            cand_wf = None
            u_cand: np.ndarray | None = None
            if fit["status"] == "ok":
                u_cand = fit["coeffs"]
                if self.deploy_mode == "deterministic":
                    cand_wf = LanczosWavefunction(
                        self.H,
                        frozen_f,
                        coeffs=u_cand,
                        center_c=c_shift,
                        chunk_size=self.chunk_size,
                        label="lanczos",
                        metadata={"seed": seed, "a_energy_Eh": fit["energy_Eh"]},
                        already_frozen=True,
                        h_fingerprint=h_fp,
                    )

            selected = "bare"
            status = "no_gain"
            reason = str(fit.get("reason", "no_gain"))
            v_sel: dict[str, Any] = {}
            b_aud: dict[str, Any] = {}
            t_v_s = 0.0
            t_b_s = 0.0

            if u_cand is None:
                status = "no_gain" if fit["status"] == "rank_one" else "unresolved"
                b_aud = self._evaluate_moments_on_panel(
                    frozen_f,
                    prior,
                    c_shift=c_shift,
                    tau=tau,
                    n_centers=self.n_centers_b,
                    n_groups=self.b_groups,
                    seed=_derive_seed(seed, "lanczos_B"),
                    panel_role="B",
                    device=device,
                    u_cand=None,
                )
                t_b_s = float(b_aud["seconds"])
            else:
                # Panel V: paired selection only
                v_sel = self._evaluate_moments_on_panel(
                    frozen_f,
                    prior,
                    c_shift=c_shift,
                    tau=tau,
                    n_centers=self.n_centers_v,
                    n_groups=self.v_groups,
                    seed=_derive_seed(seed, "lanczos_V"),
                    panel_role="V",
                    device=device,
                    u_cand=u_cand,
                )
                t_v_s = float(v_sel["seconds"])
                t_crit = float(student_t.ppf(1.0 - self.family_alpha, max(self.v_groups - 1, 1)))
                v_sel["t_crit"] = t_crit
                vp = v_sel.get("paired", {})
                if v_sel.get("status") != "ok" or vp.get("status") != "ok":
                    status = "unresolved"
                    reason = f"v_quality_failed:{','.join(v_sel.get('quality_issues', []))}"
                else:
                    lcb = float(vp["gain_mEh"] - t_crit * vp["se_gain_mEh"])
                    v_sel["lcb_mEh"] = lcb
                    if np.isfinite(lcb) and lcb > 0.0:
                        if self.deploy_mode == "estimate_only":
                            selected = "bare"
                            status = "estimate_only"
                            reason = f"estimate_only_accepted_on_V(lcb={lcb:+.3f})"
                        else:
                            selected = "lanczos"
                            status = "accepted"
                            reason = f"lanczos_accepted(lcb={lcb:+.3f})"
                    else:
                        status = "no_gain"
                        reason = f"lanczos_no_gain(lcb={lcb:+.3f})"

                # Panel B: independent final report (never re-selects!)
                b_aud = self._evaluate_moments_on_panel(
                    frozen_f,
                    prior,
                    c_shift=c_shift,
                    tau=tau,
                    n_centers=self.n_centers_b,
                    n_groups=self.b_groups,
                    seed=_derive_seed(seed, "lanczos_B"),
                    panel_role="B",
                    device=device,
                    u_cand=u_cand,
                )
                t_b_s = float(b_aud["seconds"])
                if b_aud.get("status") != "ok":
                    selected = "bare"
                    status = "unresolved"
                    reason = f"b_audit_failed_fallback_to_bare:{','.join(b_aud.get('quality_issues', []))}"

            ret_state = cand_wf if (selected == "lanczos" and cand_wf is not None) else orig_wf
            coeffs_out = (
                u_cand if (selected == "lanczos" and u_cand is not None) else np.array([1.0, 0.0])
            )
            bare_e = float(
                b_aud.get("bare", {}).get("energy_Eh", fit.get("bare_energy_Eh", float("nan")))
            )
            cand_e = float(
                b_aud.get("candidate", {}).get("energy_Eh", fit.get("energy_Eh", bare_e))
            )

        _sync(device)
        peak_alloc = (
            int(torch.cuda.max_memory_allocated(device)) / (1024.0**2)
            if device.type == "cuda"
            else 0.0
        )
        peak_resv = (
            int(torch.cuda.max_memory_reserved(device)) / (1024.0**2)
            if device.type == "cuda"
            else 0.0
        )

        return OneStepLanczosResult(
            state=ret_state,
            original_state=orig_wf,
            candidate_state=cand_wf,
            selected=selected,
            status=status,
            reason=reason,
            coeffs=np.asarray(coeffs_out, dtype=np.float64),
            center_c=c_shift,
            bare_energy_Eh=bare_e,
            candidate_energy_Eh=cand_e,
            a_fit=a_fit,
            v_selection=v_sel,
            b_audit=b_aud,
            costs={
                "pilot_s": t_pilot_s,
                "a_fit_s": t_a_s,
                "v_select_s": t_v_s,
                "b_audit_s": t_b_s,
                "total_s": perf_counter() - t_total0,
                "peak_gpu_alloc_MiB": peak_alloc,
                "peak_gpu_reserved_MiB": peak_resv,
            },
            metadata={
                "seed": int(seed),
                "method": self.method,
                "deploy_mode": self.deploy_mode,
                "exact": use_exact,
                "h_fingerprint": h_fp,
                "input_model_digest": _module_digest(frozen_f),
                "selected_deploy_digest": ret_state.deploy_digest(),
            },
        )


@torch.no_grad()
def projected_energy_diagnostic(
    H: Any,
    projected: nn.Module,
    *,
    commuting: bool = False,
    exact: bool = True,
    n_centers: int = 2048,
    n_groups: int = 16,
    n_chains: int = 16,
    n_discard: int = 128,
    thin: int = 4,
    alpha: float = 0.80,
    seed: int = 0,
    chunk_size: int = 1024,
) -> dict[str, Any]:
    """Optional §6.2 energy & sector-weight diagnostic for :class:`SymmetryProjected`.

    Always computes sector weight ``w_chi = <Pf|Pf>/<f|f>`` and physical energy ``E_chi``.
    Uses the single-action shortcut ``<Pf|Hf>/<Pf|Pf>`` ONLY when ``commuting=True`` is
    explicitly declared by the caller, and cross-checks against ``<Pf|f>``.
    Returns ``status="zero_sector_weight"`` when ``<Pf|Pf> == 0``.
    """
    space = H.space
    dev = torch.device("cpu")
    for t in (*projected.parameters(), *projected.buffers()):
        dev = t.device
        break
    base_mod = getattr(projected, "model", None)

    if exact:
        dim = int(space.index.dimension)
        if dim > 100000:
            raise RuntimeError(f"exact projected_energy_diagnostic forbidden on dim={dim}")
        all_x = space.index.unrank(torch.arange(dim, dtype=torch.int64, device=dev))
        pf = _eval_single_amp(projected, all_x)
        pf_norm2 = float((pf.conj() * pf).real.sum().item())
        f_norm2 = (
            float((_eval_single_amp(base_mod, all_x).abs().square()).sum().item())
            if base_mod is not None
            else float("nan")
        )
        w_chi = pf_norm2 / f_norm2 if (np.isfinite(f_norm2) and f_norm2 > 0.0) else float("nan")
        if pf_norm2 <= 1e-24 * max(f_norm2, 1.0):
            return {
                "status": "zero_sector_weight",
                "w_chi": 0.0,
                "energy_Eh": float("nan"),
                "commuting_shortcut": bool(commuting),
            }
        if commuting and base_mod is not None:
            hf = apply_operator(H, base_mod, all_x, method="exact", chunk_size=chunk_size)
            if hf.ndim == 2 and hf.shape[1] == 1:
                hf = hf[:, 0]
            num = torch.vdot(
                pf.to(torch.promote_types(pf.dtype, hf.dtype)),
                hf.to(torch.promote_types(pf.dtype, hf.dtype)),
            )
            f_v = _eval_single_amp(base_mod, all_x)
            cross_den = torch.vdot(
                pf.to(torch.promote_types(pf.dtype, f_v.dtype)),
                f_v.to(torch.promote_types(pf.dtype, f_v.dtype)),
            )
            return {
                "status": "ok",
                "w_chi": w_chi,
                "energy_Eh": float(num.real.item() / pf_norm2),
                "imag_energy_Eh": float(num.imag.item() / pf_norm2) if num.is_complex() else 0.0,
                "cross_den_diff": float(
                    abs(cross_den.real.item() - pf_norm2) / max(pf_norm2, 1e-300)
                ),
                "commuting_shortcut": True,
            }
        h_pf = apply_operator(H, projected, all_x, method="exact", chunk_size=chunk_size)
        if h_pf.ndim == 2 and h_pf.shape[1] == 1:
            h_pf = h_pf[:, 0]
        tdt = torch.promote_types(pf.dtype, h_pf.dtype)
        num = torch.vdot(pf.to(tdt), h_pf.to(tdt))
        return {
            "status": "ok",
            "w_chi": w_chi,
            "energy_Eh": float(num.real.item() / pf_norm2),
            "imag_energy_Eh": float(num.imag.item() / pf_norm2) if num.is_complex() else 0.0,
            "commuting_shortcut": False,
        }

    # MC full-support defensive diagnostic (never uses bare Born alone!)
    prior = _DefensiveFermionPrior(space, core_rows=None, core_keys=None, ref_row=None, device=dev)
    per_group = max(16, n_centers // max(n_groups, 1))
    nc_g = min(max(2, n_chains), max(2, per_group // 4)) if per_group >= 8 else max(1, per_group)
    x_pil = prior.sample(
        min(512, max(128, per_group)), _make_gen(dev, _derive_seed(seed, "sym_pil"))
    )
    pi_pil = prior.prob(x_pil).clamp_min(1e-300)
    sq_p = _eval_single_amp(projected, x_pil).abs().square().to(torch.float64)
    tau_p = float((sq_p / pi_pil).mean().item())
    tau_p = tau_p if (tau_p > 0.0 and np.isfinite(tau_p)) else 1.0

    def _dens(xq: torch.Tensor) -> torch.Tensor:
        return _eval_single_amp(projected, xq).abs().square().to(torch.float64) / tau_p

    g_num, g_den, g_fden = np.zeros(n_groups), np.zeros(n_groups), np.zeros(n_groups)
    g_imag = np.zeros(n_groups)
    for g_idx in range(n_groups):
        ux, cnt, sv, _, _ = _sample_defensive_mh(
            prior,
            _dens,
            n_samples=per_group,
            n_chains=nc_g,
            n_discard=n_discard,
            thin=thin,
            alpha=alpha,
            gen=_make_gen(dev, _derive_seed(seed, "sym_mh", g_idx)),
        )
        w = cnt.to(torch.float64) / sv.clamp_min(1e-300)
        pf = _eval_single_amp(projected, ux)
        g_den[g_idx] = float((w * pf.abs().square().to(torch.float64)).sum().item())
        if base_mod is not None:
            fv = _eval_single_amp(base_mod, ux)
            g_fden[g_idx] = float((w * fv.abs().square().to(torch.float64)).sum().item())
        target_mod = base_mod if (commuting and base_mod is not None) else projected
        h_v = apply_operator(H, target_mod, ux, method="exact", chunk_size=chunk_size)
        if h_v.ndim == 2 and h_v.shape[1] == 1:
            h_v = h_v[:, 0]
        tdt = torch.promote_types(pf.dtype, h_v.dtype)
        prod = pf.to(tdt).conj() * h_v.to(tdt)
        g_num[g_idx] = float((w * prod.real.to(torch.float64)).sum().item())
        g_imag[g_idx] = float((w * prod.imag.to(torch.float64)).sum().item())

    tot_d = float(g_den.sum())
    tot_f = float(g_fden.sum())
    if tot_d <= 1e-24 * max(tot_f, 1.0):
        return {"status": "zero_sector_weight", "w_chi": 0.0, "energy_Eh": float("nan")}
    fac = (n_groups - 1.0) / float(n_groups)
    e_val = float(g_num.sum() / tot_d)
    jk = (g_num.sum() - g_num) / np.maximum(tot_d - g_den, 1e-300)
    se_mEh = float(1000.0 * np.sqrt(fac * np.sum((jk - jk.mean()) ** 2)))
    return {
        "status": "ok",
        "w_chi": float(tot_d / tot_f) if tot_f > 0 else float("nan"),
        "energy_Eh": e_val,
        "se_mEh": se_mEh,
        "imag_energy_Eh": float(g_imag.sum() / tot_d),
        "commuting_shortcut": bool(commuting),
    }


__all__ = [
    "LanczosStatus",
    "LanczosWavefunction",
    "OneStepLanczos",
    "OneStepLanczosResult",
    "projected_energy_diagnostic",
]
