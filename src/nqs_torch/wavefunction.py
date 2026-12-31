"""Batch-scoped optional operations on ordinary PyTorch wavefunctions."""

from collections.abc import Iterator, MutableMapping, Sequence
from dataclasses import dataclass
from inspect import getattr_static
from operator import index
from typing import Callable, NamedTuple, Protocol

import torch
from torch import Tensor

from ._dispatch import use_balanced_spatial_split, use_compact_spin_keys
from ._extensions import _operation
from .hilbert import Space


@dataclass(frozen=True)
class SpatialOrder:
    """Group spatial occupations, optionally keeping causal prefixes together."""

    flip_parity: int | None = None
    prefix_first: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.prefix_first, bool):
            raise TypeError("prefix_first must be a bool")
        if self.flip_parity is not None:
            if index(self.flip_parity) not in (0, 1):
                raise ValueError("flip_parity must be 0, 1 or None")
            object.__setattr__(self, "flip_parity", index(self.flip_parity))

    @staticmethod
    def _charges(codes: Tensor) -> Tensor:
        # Each sum fits in a two-bit field, even at the sign bit.
        mask = ((1 << (8 * codes.element_size())) - 1) // 3
        return (codes & mask) + ((codes >> 1) & mask)

    @staticmethod
    def groups(codes: Tensor, chunk_size: int) -> Iterator[tuple[Tensor, Tensor]]:
        """Yield packed spatial occupations and a local inverse for each ordered tile."""
        if not len(codes):
            return
        keys, inverse = torch.unique_consecutive(SpatialOrder._charges(codes), return_inverse=True)
        # A group can straddle two tiles. Read all inclusive boundaries in one transfer.
        start = torch.arange(0, len(codes), chunk_size, device=codes.device)
        end = (start + chunk_size - 1).clamp_max_(len(codes) - 1)
        bounds = torch.stack((inverse[start], inverse[end]), dim=1).tolist()
        for (first, last), tile in zip(bounds, inverse.split(chunk_size), strict=True):
            yield keys[first : last + 1], tile - first

    def __call__(
        self, codes: Tensor, *, partitions: int = 1, sites: int | None = None, unique: bool = False
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        """Order codes, optionally merging duplicates. Padded bits above sites must be zero."""
        if codes.ndim != 1 or codes.dtype not in (torch.int32, torch.int64):
            raise ValueError("expected a vector of int32 or int64 spatial codes")
        if (
            not self.prefix_first
            and (unique or self.flip_parity is not None)
            and use_compact_spin_keys(codes, sites)
        ):
            from ._kernels.triton.models.occupations import unique_spin_keys

            codes, inverse, phase = unique_spin_keys(codes, sites, self.flip_parity)
            if partitions == 1:
                return codes, inverse, phase
            order = torch.arange(len(codes), device=codes.device)
        else:
            codes, inverse, phase = self._representatives(codes)
            if unique and inverse is None:
                codes, inverse = torch.unique(codes, return_inverse=True)
            keys = self._charges(codes)
            if self.prefix_first:
                # Move site zero to the high pair without reversing either spin bit.
                width = 8 * codes.element_size()
                shift = 2
                while shift < width:
                    mask = ((1 << width) - 1) // ((1 << shift) + 1)
                    keys = ((keys >> shift) & mask) | ((keys & mask) << shift)
                    shift *= 2
            order = keys.argsort()
        if partitions == 2 and use_balanced_spatial_split(codes):
            # Rotate the ordered rows to balance both ket count and spatial network work.
            charges = self._charges(codes[order])
            starts = torch.ones_like(charges, dtype=torch.int32)
            starts[1:] = charges[1:] != charges[:-1]
            groups = starts.cumsum(0, dtype=torch.int32)
            # A cut through a charge run requires that charge on both ranks.
            cuts = 2 * groups - starts
            half = (len(order) + 1) // 2
            shift = (cuts[half:] - cuts[:-half] - groups[-1]).abs().argmin()
            pos = torch.arange(len(order), device=order.device) + shift
            order = order[torch.where(pos < len(order), pos, pos - len(order))]
        elif partitions > 1:
            # Adjacent regions can differ sharply in the number of distinct charges.
            tiles = torch.tensor_split(order, 8 * partitions)
            order = torch.cat([tile for i in range(partitions) for tile in tiles[i::partitions]])
        restore = torch.empty_like(order)
        restore[order] = torch.arange(len(order), device=order.device)
        return codes[order], restore if inverse is None else restore[inverse], phase

    def _representatives(self, codes: Tensor) -> tuple[Tensor, Tensor | None, Tensor | None]:
        # Alternating (alpha, beta) bits, with site zero in the low pair.
        width = 8 * codes.element_size()
        mask = ((1 << width) - 1) // 3
        inverse = phase = None
        if self.flip_parity is not None:
            alpha, beta = codes & mask, (codes >> 1) & mask
            partner = (alpha << 1) | beta
            # At M_s = 0 a pi rotation contributes (-1)^(N_beta + doubles + S).
            # The signed comparison only chooses which member represents a pair.
            parity = alpha & beta
            shift = width // 2
            while shift >= 2:
                parity = parity ^ (parity >> shift)
                shift //= 2
            negative = (partner < codes) & ((parity & 1) != self.flip_parity)
            phase = 1 - 2 * negative.to(torch.int8)
            codes, inverse = torch.unique(torch.minimum(codes, partner), return_inverse=True)

        return codes, inverse, phase


@_operation
def packed_spatial_order(model) -> SpatialOrder | None:
    """Declare two-bit spatial grouping and optional signed spin reversal."""
    plan = model()
    if plan is not None and type(plan) is not SpatialOrder:
        raise TypeError("packed_spatial_order must return SpatialOrder or None")
    return plan


@_operation
def shared_log_values(
    model, x: Tensor, *, cache: MutableMapping[object, object] | None
) -> Tensor | None:
    """Return ordinary logs, optionally sharing read-only, parameter-free inputs.

    The dict lives for one forward on x. Ordered inference may supply
    cache[SpatialOrder] as (packed electron occupations, local inverse).
    Namespace other keys by transform and configuration. Return None for ordinary forward.
    """
    return model(x, cache=cache)


@_operation
def reusable_signed_logs(model) -> bool:
    """Whether signed FP64 logs exactly determine frozen scaled real amplitudes."""
    return model() is True


class PreparedNeighbors(NamedTuple):
    """Center logs and evaluate(parent, states) returning absolute neighbor logs."""

    logpsi: Tensor
    evaluate: Callable[[Tensor, Tensor], Tensor]


class PreparedLogAdjoint(NamedTuple):
    """Center logs, flat real-parameter VJP and device-scalar failure flag."""

    logpsi: Tensor
    vjp: Callable[[Tensor], Tensor]
    invalid: Tensor


class LogLinearization(NamedTuple):
    """Products in flat trainable-parameter order for one frozen batch."""

    jvp: Callable[[Tensor], Tensor] | None = None
    vjp: Callable[[Tensor], Tensor] | None = None


class FactorLayout(NamedTuple):
    """Affine weight/bias blocks, row components and a bounded batch evaluator."""

    widths: tuple[tuple[int, int, int], ...]
    parameters: tuple[tuple[Tensor | None, tuple[Tensor, ...]], ...]
    components: int
    evaluate: Callable[..., tuple[Sequence[tuple[Tensor, Tensor]], LogLinearization | None] | None]


@_operation
def prepare_metropolis(model, x: Tensor) -> Callable[[Tensor, Tensor, Tensor], Tensor] | None:
    """Optionally prepare evaluate(current, log_psi, proposed) for one trajectory.

    Return absolute proposed logs in chain order or None for ordinary forward.
    The current rows can change at every call. Never assume a move was accepted.
    """
    return model(x)


@_operation
def prepare_neighbors(model, x: Tensor, *, n_neighbors: int) -> PreparedNeighbors | None:
    """Prepare one compact batch. Accept legacy pairs at the operation boundary."""
    value = model(x, n_neighbors=n_neighbors)
    return None if value is None else PreparedNeighbors(*value)


@_operation
def prepare_log_adjoint(
    model, x: Tensor, *, chunk_size: int | None, memory_budget_bytes: int
) -> PreparedLogAdjoint | None:
    """Prepare logs and their adjoint within the supplied workspace."""
    value = model(x, chunk_size=chunk_size, memory_budget_bytes=memory_budget_bytes)
    return None if value is None else PreparedLogAdjoint(*value)


@_operation
def inference_chunk_size(model, *, device: torch.device, chunk_size: int) -> int | None:
    """Suggest an inference batch cap on this device."""
    return model(device=device, chunk_size=chunk_size)


@_operation
def linearize_log_wavefunction(
    model, x: Tensor, *, memory_budget_bytes: int
) -> tuple[LogLinearization, int] | None:
    """Prepare reusable directional products within the retained workspace budget.

    Return (LogLinearization, retained_bytes), or None to use ordinary autograd.
    """
    return model(x, memory_budget_bytes=memory_budget_bytes)


@_operation
def real_log_derivatives(model) -> bool | None:
    """True only when all parameter derivatives of the phase vanish off nodes."""
    return model()


@_operation
def log_derivative_factors(model) -> FactorLayout | None:
    """Describe factor dimensions before allocating the sample-space workspace."""
    return model()


@_operation
def state_columns(model) -> tuple[torch.nn.Module, ...] | None:
    """Scalar modules reproducing the family's raw columns, in order, or None."""
    states = model()
    if states is not None:
        states = tuple(states)
        if not all(isinstance(state, torch.nn.Module) for state in states):
            raise TypeError("state_columns must return PyTorch modules")
    return states


@_operation
def amplitude_derivative_factors(model) -> FactorLayout | None:
    """Optional real affine row factors evaluated with frozen log_scale."""
    return model()


type _ScaledBasis = tuple[Tensor, Callable[[torch.nn.Module, Tensor], Tensor]]
type _DrawRows = Callable[[torch.nn.Module], tuple[Tensor, Tensor | None]]
type _SplitRows = Callable[[Tensor, Tensor | None], tuple[Tensor, Tensor, Tensor | None]]


@_operation
def scaled_amplitude_basis(model, x: Tensor, *, log_scale: Tensor) -> _ScaledBasis | None:
    """Factor scaled raw amplitudes as a frozen real matrix times differentiable values.

    Return (matrix, values) or None. For any nearby parameters, matrix @ values(model, ids)
    must recover every scaled amplitude when ids enumerates all basis columns.
    """
    return model(x, log_scale=log_scale)


@_operation
def conditional_log_probs(model, prefix: torch.Tensor, *, site: int) -> torch.Tensor:
    """Normalized log Born probabilities for legal local successors at site."""
    return model(prefix, site=site)


@_operation
def sample_physical_rows(
    model,
    *,
    draw: _DrawRows,
    split: _SplitRows,
    chunk_size: int,
    memory_budget_bytes: int,
) -> tuple[Tensor, Tensor, Tensor | None] | None:
    """Return normalized physical rows, complex log amplitudes and optional counts.

    draw(decoder) samples a latent autoregressive sequence. split(log_p, counts)
    draws one conditional category per occurrence and returns parent, category,
    multiplicity. No physical-site conditional law is required.
    """
    return model(
        draw=draw, split=split, chunk_size=chunk_size, memory_budget_bytes=memory_budget_bytes
    )


class _RecurrentStep(Protocol):
    def __call__(
        self, token: Tensor, state: tuple[Tensor, ...], /, *, site: int
    ) -> tuple[Tensor, tuple[Tensor, ...]]: ...


class RecurrentKernel(NamedTuple):
    """One causal logits step and upper bounds in bytes per prefix.

    step(token, state, *, site) consumes BOS or the previous local ID [B] and a
    tuple of batch-first tensors (initially empty). Return [B,D] logits and a
    new tensor tuple. Include all live hidden states in state_bytes.
    """

    step: _RecurrentStep
    state_bytes: int
    workspace_bytes: int


@_operation
def prepare_recurrent(model) -> RecurrentKernel | None:
    """Optional incremental kernel on a wrapped causal amplitude module."""
    kernel = model()
    if kernel is None:
        return None
    if not isinstance(kernel, RecurrentKernel) or not callable(kernel.step):
        raise TypeError("prepare_recurrent must return RecurrentKernel or None")
    state, workspace = index(kernel.state_bytes), index(kernel.workspace_bytes)
    if min(state, workspace) < 0:
        raise ValueError("recurrent byte bounds must be nonnegative")
    return RecurrentKernel(kernel.step, state, workspace)


class _DecodeSession(Protocol):
    """A single sampling call owns the cache and accounting for its incremental decoder."""

    peak_bytes: int
    materialized_bytes: int

    def initial(self, batch_size: int, /) -> object: ...
    def row_bytes(self, site: int, /) -> int: ...
    def workspace(self, site: int, /) -> int: ...
    def step(self, prefix: Tensor, /, *, site: int, cache: object) -> tuple[Tensor, object]: ...
    def branch(self, cache: object, parent: Tensor | slice, /) -> object: ...
    def retained(self, cache: object, /) -> int: ...
    def close(self) -> None: ...


@_operation
def prepare_autoregressive(
    model, *, space: Space, device: torch.device, cache: str, memory_budget_bytes: int
) -> _DecodeSession | None:
    """Create an incremental decode session owned by one sample call."""
    return model(space=space, device=device, cache=cache, memory_budget_bytes=memory_budget_bytes)


@_operation
def log_born_normalizer(model, *, space: Space, device: torch.device) -> Tensor | None:
    """Exact log sum of |ψ|² in this Space for a raw autoregressive wavefunction."""
    return model(space=space, device=device)


@_operation
def finalize_autoregressive(model, x: Tensor, *, log_probability: Tensor) -> Tensor | None:
    """Combine accumulated log Born probability with the absolute wavefunction phase."""
    return model(x, log_probability=log_probability)


def _sampling_signature(model, device):
    """Identify deterministic sample logs across the sampler-to-estimator handoff."""
    import torch

    from ._module_guards import has_plain_forward
    from ._precision.runtime import precision_identity

    if (
        not getattr(model, "sample_log_reuse", False)
        or not isinstance(model, torch.nn.Module)
        or torch.is_inference_mode_enabled()
    ):
        return None
    modules = tuple(model.modules())
    if not all(map(has_plain_forward, modules)):
        return None
    adapters = (
        conditional_log_probs,
        sample_physical_rows,
        prepare_autoregressive,
        finalize_autoregressive,
        log_born_normalizer,
    )
    return (
        id(model),
        id(getattr(model, "space", None)),
        tuple((id(m), m.training, getattr_static(m, "forward")) for m in modules),
        tuple(
            (id(t), t._version, t.dtype, t.device) for t in (*model.parameters(), *model.buffers())
        ),
        tuple(
            (operation.implementation(type(model)), getattr_static(model, operation.__name__, None))
            for operation in adapters
        ),
        torch.is_autocast_enabled(device.type),
        torch.get_autocast_dtype(device.type),
        precision_identity(),
    )
