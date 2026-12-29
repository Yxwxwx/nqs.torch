"""Prepare, verify and transfer fixed spin expansions for spin-adapted models."""

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from operator import index
from typing import Self, SupportsIndex

import numpy as np
import torch

from ._cg_tree import Couple, Spin, tree_from_data, validate_tree
from ._fourier import fourier
from ._projected_cp import check_cp_budget, projected_cp, projected_loss
from ._real_interpolation import real_interpolation, singlet_quadrature, spin_quadrature

_REAL_PLANS = {
    "real_interpolation": real_interpolation,
    "singlet_quadrature": singlet_quadrature,
    "spin_quadrature": spin_quadrature,
}

__all__ = ["Couple", "Spin", "SpinExpansion", "prepare_spin_expansion"]

_VERSION = 1
_ORDER = "left-to-right/alpha-beta"
_DTYPES = (torch.float32, torch.float64, torch.complex64, torch.complex128)


@dataclass(frozen=True)
class SpinExpansion:
    """Detached factors [terms, active slots, 2] and weights [terms] at fixed 2M.

    Tensors use alpha, beta order in each slot. User-supplied factors are
    revalidated against the stated tree when attached to a model.
    """

    tree: Spin | Couple
    two_sz: int
    factors: torch.Tensor
    coefficients: torch.Tensor
    decomposition: str = "projected_cp"
    representation: str = "electron"
    version: int = _VERSION
    order: str = _ORDER

    @property
    def fingerprint(self) -> str:
        """Hash the factor and weight values in their declared layout."""
        digest = sha256()
        for tensor in (self.factors, self.coefficients):
            values = tensor.detach().cpu().resolve_conj().resolve_neg().contiguous()
            digest.update(str((values.shape, values.dtype)).encode())
            digest.update(values.numpy().tobytes())
        return digest.hexdigest()

    @classmethod
    def from_state_dict(cls, state: Mapping[str, object], *, prefix: str = "") -> Self:
        """Recover a standalone expansion from a SpinAdaptedNNBF state_dict."""

        def tensor(name: str) -> torch.Tensor:
            value = state[prefix + name]
            if not isinstance(value, torch.Tensor):
                raise ValueError(f"expected a tensor for {prefix + name}")
            return value

        metadata = state[prefix + "_extra_state"]
        if not isinstance(metadata, Mapping) or not isinstance(metadata.get("identity"), Mapping):
            raise ValueError("invalid checkpoint spin model metadata")
        meta = metadata["identity"]
        factors, coefficients = tensor("_spin_factors"), tensor("_spin_weights")
        has_imag = prefix + "_spin_factors_imag" in state
        if has_imag != (prefix + "_spin_weights_imag" in state):
            raise ValueError("incomplete imaginary spin expansion buffers")
        if has_imag:
            factors = torch.complex(factors, tensor("_spin_factors_imag"))
            coefficients = torch.complex(coefficients, tensor("_spin_weights_imag"))
        expansion = cls(
            tree_from_data(meta["tree"]),
            meta["two_sz_effective"],
            factors,
            coefficients,
            meta["decomposition"],
            meta["representation"],
            meta["version"],
            meta["order"],
        )
        if expansion.fingerprint != metadata["fingerprint"]:
            raise ValueError("checkpoint spin expansion fingerprint does not match its tensors")
        return expansion


def prepare_spin_expansion(
    n_active: SupportsIndex,
    *,
    two_s: SupportsIndex,
    two_sz: SupportsIndex,
    spin_tree: Spin | Couple | None = None,
    decomposition: str = "fourier",
    spin_tol: float = 1e-7,
    spin_rank: SupportsIndex | None = None,
    max_spin_rank: SupportsIndex = 128,
    max_spin_terms: SupportsIndex = 4096,
    spin_seed: SupportsIndex = 0,
    representation: str = "electron",
    memory_budget_bytes: SupportsIndex = 256 << 20,
) -> SpinExpansion:
    """Prepare a common CPU plan once for one or many model instances/ranks.

    Supply the active slot count and its projection, reversing the electronic
    projection for holes. ``spin_quadrature`` is exact for the default tree and
    for any two symmetric blocks at extremal projection.
    """
    n_active, two_s, two_sz = map(index, (n_active, two_s, two_sz))
    tree = validate_tree(n_active, two_s, two_sz, spin_tree)
    rank_cap, term_cap, budget = map(index, (max_spin_rank, max_spin_terms, memory_budget_bytes))
    _validate_options(decomposition, representation, spin_tol, rank_cap, term_cap, budget)
    if decomposition != "projected_cp":
        if spin_rank is not None:
            raise ValueError("spin_rank applies only to projected_cp")
        if decomposition == "fourier":
            factors, weights, _, _ = fourier(tree, two_sz, term_cap, budget)
        else:
            factors, weights, _ = _REAL_PLANS[decomposition](tree, two_sz, term_cap, budget)
    else:
        rank_cap = min(rank_cap, term_cap)
        if spin_rank is not None:
            rank = index(spin_rank)
            if not 1 <= rank <= rank_cap:
                raise ValueError("spin_rank must be positive and within both spin plan caps")
            ranks = (rank,)
        else:
            ranks = _ranks(rank_cap)
        factors, weights, _ = projected_cp(tree, two_sz, ranks, index(spin_seed), spin_tol, budget)
    return SpinExpansion(
        tree,
        two_sz,
        torch.from_numpy(factors),
        torch.from_numpy(weights),
        decomposition,
        representation,
    )


def _ranks(cap):
    rank = 1
    while rank < cap:
        yield rank
        rank *= 2
    yield cap


def _validate_options(decomposition, representation, tol, rank_cap, term_cap, budget):
    if decomposition not in ("fourier", *_REAL_PLANS, "projected_cp"):
        raise ValueError(
            f"decomposition must be one of {('fourier', *_REAL_PLANS, 'projected_cp')}"
        )
    if representation not in ("electron", "hole"):
        raise ValueError("the spin expansion representation must be 'electron' or 'hole'")
    if min(rank_cap, term_cap, budget) < 1:
        raise ValueError("spin plan caps and memory budget must be positive")
    if decomposition == "projected_cp" and (not isfinite(tol) or not 0 < tol < 1):
        raise ValueError("spin_tol is a squared fitting tolerance between zero and one")


def verify_expansion(
    plan: SpinExpansion,
    tree: Spin | Couple,
    two_sz: int,
    method: str,
    representation: str,
    tol: float,
    rank_cap: int,
    term_cap: int,
    budget: int,
) -> tuple[torch.Tensor, torch.Tensor, float, np.ndarray | None]:
    _validate_options(method, representation, tol, rank_cap, term_cap, budget)
    if not isinstance(plan, SpinExpansion) or (
        (plan.tree, plan.two_sz, plan.decomposition, plan.representation, plan.version, plan.order)
        != (tree, two_sz, method, representation, _VERSION, _ORDER)
    ):
        raise ValueError("spin expansion metadata does not match the requested spin space")
    factors, weights = plan.factors, plan.coefficients
    if (
        not isinstance(factors, torch.Tensor)
        or not isinstance(weights, torch.Tensor)
        or factors.dtype not in _DTYPES
        or weights.dtype not in _DTYPES
        or weights.ndim != 1
        or factors.shape != (len(weights), tree.slots, 2)
        or not len(weights)
    ):
        raise ValueError(
            "expected floating spin factors [terms, active slots, 2] and weights [terms]"
        )
    if len(weights) > term_cap or 32 * len(weights) * (tree.slots + 1) > budget:
        raise MemoryError("imported spin expansion exceeds the spin plan budget")
    if method == "projected_cp" and len(weights) > rank_cap:
        raise ValueError("imported CP expansion exceeds max_spin_rank")
    factors, weights = (t.detach().cpu().resolve_conj().resolve_neg() for t in (factors, weights))
    a, c = factors.numpy(), weights.numpy()
    if not np.isfinite(a).all() or not np.isfinite(c).all():
        raise ValueError("spin expansion contains nonfinite coefficients")
    if method != "projected_cp":
        if method == "fourier":
            exact_a, exact_c, loss, partners = fourier(tree, two_sz, term_cap, budget)
        else:
            exact_a, exact_c, loss = _REAL_PLANS[method](tree, two_sz, term_cap, budget)
            partners = None
        # The exact label is reserved for the canonical factorization, including
        # a round-trip through the model's lower-precision buffers.
        if not (
            np.array_equal(a, exact_a.astype(a.dtype))
            and np.array_equal(c, exact_c.astype(c.dtype))
            and (not np.iscomplexobj(exact_a) or factors.is_complex())
            and (not np.iscomplexobj(exact_c) or weights.is_complex())
        ):
            raise ValueError(f"exact spin expansion differs from the canonical {method} plan")
    else:
        check_cp_budget(tree.slots, (tree.slots - two_sz) // 2, len(weights), budget)
        loss, partners = projected_loss(tree, two_sz, a, c), None
        if loss > tol:
            raise ValueError(f"imported projected CP loss {loss:.6g} exceeds spin_tol={tol:g}")
    return factors, weights, loss, partners
