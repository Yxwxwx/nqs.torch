"""Guard module storage and staged parameter bindings during tangent evaluation."""

from __future__ import annotations

from types import TracebackType
from typing import Literal, Self

import torch

from ._protocols import TDVPContractError


class _FrozenBindGuard:
    """Lightweight non-generator context manager for re-entrant frozen stage binding."""

    __slots__ = (
        "_exp_active_v",
        "_exp_buf_v",
        "_needs_swap",
        "_outer",
        "_saved_active",
        "_saved_buffers",
        "_state",
    )

    def __init__(self, state: _FrozenStageState) -> None:
        self._state = state
        self._outer = False
        self._needs_swap = False
        self._saved_active = None
        self._saved_buffers = None
        self._exp_active_v: tuple[int, ...] = ()
        self._exp_buf_v: tuple[int, ...] = ()

    def __enter__(self) -> Self:
        st = self._state
        if st._depth > 0:
            st._depth += 1
            return self
        self._outer = True
        st.context_entries += 1
        st.verify_structure_and_immutable()

        live_a = st._live_active
        live_b = st._live_buffers
        needs_swap = False
        for p, v in zip(live_a, st._active_versions, strict=True):
            if p._version != v:
                needs_swap = True
                break
        if not needs_swap and live_b:
            for b, v in zip(live_b, st._buffer_versions, strict=True):
                if b._version != v:
                    needs_swap = True
                    break

        self._needs_swap = needs_swap
        if needs_swap:
            if st._frozen_active is None:
                raise TDVPContractError(
                    "stage tangent was constructed without a retained cross-stage snapshot"
                )
            st.bind_count += 1
            self._saved_active = tuple(p.detach().clone() for p in live_a)
            self._saved_buffers = tuple(b.detach().clone() for b in live_b) if live_b else ()
            with torch.no_grad():
                for p, f in zip(live_a, st._frozen_active, strict=True):
                    p.copy_(f)
                for b, fb in zip(live_b, st._frozen_buffers, strict=True):
                    b.copy_(fb)
            st._invalidate_precision()
            exp_a = tuple(p._version for p in live_a)
            exp_b = tuple(b._version for b in live_b) if live_b else ()
        else:
            exp_a = st._active_versions
            exp_b = st._buffer_versions

        self._exp_active_v = exp_a
        self._exp_buf_v = exp_b
        st._bound_versions = (exp_a, exp_b)
        st._depth = 1
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> Literal[False]:
        st = self._state
        if not self._outer:
            st._depth -= 1
            return False

        st._depth = 0
        st._bound_versions = None
        live_a = st._live_active
        live_b = st._live_buffers
        mutated_act = any(p._version != v for p, v in zip(live_a, self._exp_active_v, strict=True))
        mutated_buf = bool(live_b) and any(
            b._version != v for b, v in zip(live_b, self._exp_buf_v, strict=True)
        )
        mutated_frz = bool(st._live_nonactive) and any(
            (id(p), p._version) != sig
            for p, sig in zip(st._live_nonactive, st._nonactive_sig, strict=True)
        )
        if self._needs_swap:
            assert self._saved_active is not None and self._saved_buffers is not None
            with torch.no_grad():
                for p, s in zip(live_a, self._saved_active, strict=True):
                    p.copy_(s)
                for b, sb in zip(live_b, self._saved_buffers, strict=True):
                    b.copy_(sb)
            st._invalidate_precision()
        elif mutated_act or mutated_buf:
            with torch.no_grad():
                if mutated_act and st._frozen_active is not None:
                    for p, f in zip(live_a, st._frozen_active, strict=True):
                        p.copy_(f)
                if mutated_buf:
                    for b, fb in zip(live_b, st._frozen_buffers, strict=True):
                        b.copy_(fb)
            st._invalidate_precision()
            st._active_versions = tuple(p._version for p in live_a)
            st._buffer_versions = tuple(b._version for b in live_b) if live_b else ()
        if exc_type is None and (mutated_buf or mutated_act or mutated_frz):
            raise TDVPContractError(
                "model mutated parameters or buffers during stage derivative evaluation, "
                "violating the fixed-operator stage contract"
            )
        return False


class _FrozenStageState:
    """Re-entrant O(1) frozen-state manager for one TDVP stage.

    - Active parameters (``requires_grad=True``) are snapshotted when ``snapshot_state=True``.
    - Registered buffers are snapshotted at construction and verified unmutated during
      derivative evaluation so iterative solvers (e.g. CG) always see a fixed operator.
    - Frozen parameters (``requires_grad=False``) are shared without copying large
      backbones; their object identity and ``_version`` are checked at outermost entry
      and any mutation after stage construction raises ``TDVPContractError``.
    - Binding uses tensor ``_version`` integers (zero ``torch.equal``, zero GPU sync)
      and executes at most one swap/restore per outermost ``solve()`` or ``metric_matvec()``.
    """

    def __init__(
        self, model: torch.nn.Module, *, state: object | None = None, snapshot_state: bool = True
    ) -> None:
        self.model = model
        self._state = state
        active_names = []
        live_active = []
        active_ids = []
        active_versions = []
        live_nonactive = []
        nonactive_sig = []
        for k, p in model.named_parameters():
            if p.requires_grad:
                active_names.append(k)
                live_active.append(p)
                active_ids.append(id(p))
                active_versions.append(p._version)
            else:
                live_nonactive.append(p)
                nonactive_sig.append((id(p), p._version))

        self.active_names: tuple[str, ...] = tuple(active_names)
        self._live_active = tuple(live_active)
        self._active_ids = tuple(active_ids)
        self._frozen_active: tuple[torch.Tensor, ...] | None = (
            tuple(p.detach().clone() for p in self._live_active) if snapshot_state else None
        )
        self._active_versions = tuple(active_versions)

        self._live_nonactive = tuple(live_nonactive)
        self._nonactive_sig = tuple(nonactive_sig)

        live_buffers = tuple(model.buffers())
        self._live_buffers = live_buffers
        if live_buffers:
            self._buffer_ids = tuple(id(b) for b in live_buffers)
            self._frozen_buffers = tuple(b.detach().clone() for b in live_buffers)
            self._buffer_versions = tuple(b._version for b in live_buffers)
        else:
            self._buffer_ids = ()
            self._frozen_buffers = ()
            self._buffer_versions = ()

        self._depth = 0
        self._bound_versions: tuple[tuple[int, ...], tuple[int, ...]] | None = None
        self.bind_count = 0
        self.context_entries = 0

    def _invalidate_precision(self) -> None:
        if self._state is not None:
            exec_ctx = getattr(self._state, "_precision_execution", None)
            if exec_ctx is not None:
                exec_ctx.invalidate()

    def verify_structure_and_immutable(self) -> None:
        """Verify model structure and confirm frozen (requires_grad=False) weights did not mutate."""
        active_ids = self._active_ids
        nonactive_sig = self._nonactive_sig
        ai = 0
        ni = 0
        n_a = len(active_ids)
        n_n = len(nonactive_sig)
        for p in self.model.parameters():
            if p.requires_grad:
                if ai >= n_a or id(p) != active_ids[ai]:
                    raise TDVPContractError(
                        "active parameters changed after stage tangent construction"
                    )
                ai += 1
            else:
                if ni >= n_n or (id(p), p._version) != nonactive_sig[ni]:
                    raise TDVPContractError(
                        "frozen parameter (requires_grad=False) was modified or replaced after "
                        "stage tangent construction"
                    )
                ni += 1
        if ai != n_a:
            raise TDVPContractError("active parameters changed after stage tangent construction")
        if ni != n_n:
            raise TDVPContractError(
                "frozen parameter (requires_grad=False) was modified or replaced after "
                "stage tangent construction"
            )
        buf_ids = self._buffer_ids
        bi = 0
        n_b = len(buf_ids)
        for b in self.model.buffers():
            if bi >= n_b or id(b) != buf_ids[bi]:
                raise TDVPContractError("model buffers changed after stage tangent construction")
            bi += 1
        if bi != n_b:
            raise TDVPContractError("model buffers changed after stage tangent construction")

    def assert_unmutated(self) -> None:
        """Reject models whose forward/derivative pass mutates parameters or buffers in-place."""
        bound = self._bound_versions
        if bound is None:
            return
        exp_active_v, exp_buf_v = bound
        if self._live_buffers:
            for b, v in zip(self._live_buffers, exp_buf_v, strict=True):
                if b._version != v:
                    raise TDVPContractError(
                        "model mutated registered buffers during stage derivative evaluation, "
                        "violating the fixed-operator stage contract"
                    )
        for p, v in zip(self._live_active, exp_active_v, strict=True):
            if p._version != v:
                raise TDVPContractError(
                    "model mutated active parameters during stage derivative evaluation, "
                    "violating the fixed-operator stage contract"
                )
        if self._live_nonactive:
            for p, sig in zip(self._live_nonactive, self._nonactive_sig, strict=True):
                if (id(p), p._version) != sig:
                    raise TDVPContractError(
                        "model mutated frozen parameters during stage derivative evaluation, "
                        "violating the fixed-operator stage contract"
                    )

    def bind(self) -> _FrozenBindGuard:
        """Re-entrantly bind frozen stage parameters and buffers for O(1) outermost cost."""
        return _FrozenBindGuard(self)
