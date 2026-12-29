"""Independent Born draws and their exact multinomial prefix tree."""

from collections import deque
from contextlib import nullcontext
from operator import index
from typing import Literal, Self

import torch

from nqs_torch._dispatch import use_nvidia_triton, use_triton_count_tree, validate_execution
from nqs_torch._module_guards import has_plain_forward
from nqs_torch._precision.failure import NumericalValueError
from nqs_torch._precision.runtime import uses_precision
from nqs_torch._wavefunction import check_wavefunction_values, wavefunction_values
from nqs_torch.hilbert import Space
from nqs_torch.wavefunction import (
    conditional_log_probs,
    finalize_autoregressive,
    log_born_normalizer,
    prepare_autoregressive,
    sample_physical_rows,
)

from ._state import SampleBatch, Sampler, _generator_device, _Wavefunction


def _checked_log_normalizer(norm, device):
    if norm is None:
        return 0.0
    if (
        not isinstance(norm, torch.Tensor)
        or norm.shape != ()
        or norm.dtype != torch.float64
        or norm.device != device
        or not norm.isfinite()
    ):
        raise ValueError("log_born_normalizer must be a finite same-device FP64 scalar")
    return norm


def _check_condition(values, prefix, dim):
    if (
        not isinstance(values, torch.Tensor)
        or values.shape != (len(prefix), dim)
        or values.dtype != torch.float64
        or values.device != prefix.device
    ):
        raise ValueError(
            "conditional_log_probs must return FP64 [batch, local_dim] on the input device"
        )


def _binary_rollout(condition, uniforms):
    """Fixed-shape tensor program; the caller owns the generator and final phase."""
    length, rows = uniforms.shape
    x = uniforms.new_empty((rows, length), dtype=torch.int64)
    logp = uniforms.new_zeros(rows)
    for i in range(length):
        prefix = x[:, :i]
        logs = condition(prefix, site=i)
        _check_condition(logs, prefix, 2)
        a, b = logs.unbind(1)
        one = (a < b) ^ (uniforms[i] < torch.minimum(a, b).exp())
        x[:, i] = one.long()
        logp = logp + torch.where(one, b, a)
    return x, logp


def _multinomial_counts(logs, counts, generator):
    """Conditional binomials use FP64 trials (exact integers through 2**53)."""
    p = logs.exp()
    mass = p.flip((1,)).cumsum(1).flip((1,))
    result = torch.empty(p.shape, dtype=torch.int64, device=p.device)
    remaining = counts
    for i in range(p.shape[1] - 1):
        head, tail = p[:, i], mass[:, i + 1]
        # When 1 - p rounds to one, sampling the rarer side still resolves its events.
        ratio = torch.minimum(head, tail) / torch.where(mass[:, i] > 0, mass[:, i], 1.0)
        rare = torch.binomial(remaining.double(), ratio, generator=generator).long()
        draw = torch.where(head > tail, remaining - rare, rare)
        result[:, i] = draw
        remaining = remaining - draw
    result[:, -1] = remaining
    return result


type _Execution = Literal["auto", "torch"]
type _Method = Literal["iid", "tree"]
type _Traversal = Literal["auto", "bfs", "dfs"]
type _Cache = Literal["auto", "none", "contiguous", "shared_prefix"]


class AutoregressiveSampler(Sampler[None]):
    """Rank-local IID draws or unique leaves with positive occurrence counts."""

    provides_sample_logs = True
    rank_local = True

    def __init__(
        self,
        space: Space,
        *,
        method: _Method = "iid",
        traversal: _Traversal = "auto",
        cache: _Cache = "auto",
        chunk_size: int = 2048,
        memory_budget_bytes: int = 2 << 30,
        execution: _Execution = "auto",
        validate: bool = False,
    ) -> None:
        validate_execution(execution)
        if method not in ("iid", "tree") or traversal not in ("bfs", "dfs", "auto"):
            raise ValueError("expected iid/tree sampling and auto/bfs/dfs traversal")
        if method == "iid" and traversal != "auto":
            raise ValueError("traversal applies only to tree sampling")
        if cache not in ("auto", "none", "contiguous", "shared_prefix"):
            raise ValueError("unknown decode cache policy")
        self.cache: _Cache = cache
        self.space = space
        self.method: _Method = method
        self.traversal: _Traversal = traversal
        self.chunk_size: int = index(chunk_size)
        self.memory_budget_bytes: int = index(memory_budget_bytes)
        if min(self.chunk_size, self.memory_budget_bytes) < 1:
            raise ValueError("chunk size and workspace budget must be positive")
        self.execution: _Execution = execution
        self.validate = validate
        self.diagnostics: dict[str, int] = {}
        self._compiled = None

    @property
    def sampling_key(self) -> tuple[int, str]:
        """Identify the sample representation used by a variational state."""
        return id(self.space), self.method

    def compile(self) -> Self:
        """Explicitly compile the fixed-shape binary IID loop for tensor-only conditionals."""
        if (
            self.method != "iid"
            or self.cache != "none"
            or self.execution != "auto"
            or self.validate
            or any(d != 2 for d in self.space.dims)
        ):
            raise ValueError(
                "compiled IID requires binary sites, cache='none', execution='auto' and validate=False"
            )
        self._compiled = torch.compile(_binary_rollout, fullgraph=True, dynamic=False)
        return self

    def _conditional(self, condition, prefix, site, session, cache):
        if session is None:
            values = condition(prefix, site=site)
        else:
            values, cache = session.step(prefix, site=site, cache=cache)
        _check_condition(values, prefix, self.space.dims[site])
        if self.validate:
            node = self.space.prefix_constraint.initial(len(prefix), device=prefix.device)
            for j in range(site):
                node = self.space.prefix_constraint.advance(node, site=j, values=prefix[:, j])
            legal = self.space.prefix_constraint.allowed(node, site=site)
            if (
                not (values.logsumexp(-1).abs() < 1e-11).all()
                or not values[~legal].isneginf().all()
            ):
                raise ValueError("invalid normalization or nonzero forbidden probability")
        return values.resolve_neg(), cache

    def _physical(self, model, sample, n_samples, generator, device):
        def draw(decoder):
            sampler = AutoregressiveSampler(
                decoder.space,
                method=self.method,
                traversal=self.traversal,
                cache=self.cache,
                chunk_size=self.chunk_size,
                memory_budget_bytes=self.memory_budget_bytes,
                execution=self.execution,
                validate=self.validate,
            )
            batch, _ = sampler.sample(decoder, n_samples=n_samples, generator=generator)
            self.diagnostics.update(sampler.diagnostics, spatial_leaves=len(batch.configurations))
            return batch.configurations, batch.counts

        def split(logs, counts):
            if self.validate and not (logs.logsumexp(-1).abs() < 1e-11).all():
                raise ValueError("invalid conditional tail normalization")
            if counts is None:
                choice = torch.multinomial(logs.exp(), 1, generator=generator)
                return torch.arange(len(logs), device=logs.device), choice[:, 0], None
            mass = _multinomial_counts(logs, counts, generator)
            i, j = mass.nonzero(as_tuple=True)
            return i, j, mass[i, j]

        x, logs, counts = sample(
            draw=draw,
            split=split,
            chunk_size=self.chunk_size,
            memory_budget_bytes=self.memory_budget_bytes,
        )
        batch = SampleBatch(x, counts=counts, log_psi=check_wavefunction_values(logs, x))
        if x.shape[1] != len(self.space.dims) or x.device != device:
            raise ValueError("invalid physical sample layout")
        if (counts is None) != (self.method == "iid") or (
            len(x) != n_samples
            if counts is None
            else (counts <= 0).any() or counts.sum() != n_samples
        ):
            raise ValueError("incorrect physical sample multiplicities")
        if not logs.isfinite().all():
            raise NumericalValueError("physical sampler returned a node or nonfinite amplitude")
        if self.validate:
            self.space.check(x)
            if not torch.allclose(logs, wavefunction_values(model, x), atol=1e-11, rtol=1e-10):
                raise ValueError("physical sample amplitudes disagree with model forward")
        return batch, None

    @torch.no_grad()
    def sample(
        self,
        model: _Wavefunction,
        *,
        n_samples: int,
        generator: torch.Generator,
        state: None = None,
    ) -> tuple[SampleBatch, None]:
        """Draw independent physical rows without persistent sampler state."""
        n_samples = index(n_samples)
        if state is not None or not 0 <= n_samples <= torch.iinfo(torch.int64).max:
            raise ValueError(
                "AR sampling needs nonnegative int64 n_samples and no persistent state"
            )
        if getattr(model, "space", self.space) is not self.space:
            raise ValueError("model and sampler must have the same space")
        device = _generator_device(generator)
        if isinstance(model, torch.nn.Module) and any(
            t.device != device for t in (*model.parameters(), *model.buffers())
        ):
            raise ValueError("model and sampler generator must use the same device")
        condition = conditional_log_probs.resolve(model)
        physical = sample_physical_rows.resolve(model)
        if condition is None and physical is None:
            raise TypeError("AR sampling requires conditional_log_probs")
        length = len(self.space.dims)
        self.diagnostics = dict(
            n_samples_local=n_samples,
            n_prefix_evaluations=0,
            conditional_batches=0,
            max_frontier=0,
            tree_peak_bytes=0,
        )
        if not n_samples:
            x = torch.empty((0, length), device=device, dtype=torch.int64)
            return SampleBatch(x, counts=x[:, 0] if self.method == "tree" else None), None
        if physical is not None:
            return self._physical(model, physical, n_samples, generator, device)
        assert condition is not None
        # A phase hook on the wavefunction must also see the completed samples.
        bypass = not isinstance(model, torch.nn.Module) or has_plain_forward(model)
        finalize = finalize_autoregressive.resolve(model) if bypass else None
        mixed = uses_precision(model)
        compiled = None if mixed else self._compiled

        def finish(x, logp):
            value = None if finalize is None else finalize(x, log_probability=logp)
            logs = (
                wavefunction_values(model, x)
                if value is None
                else check_wavefunction_values(value, x)
            )
            if mixed and self.validate and not torch.isfinite(logs).all():
                raise NumericalValueError("autoregressive sampling produced invalid log amplitudes")
            # Full and incremental dense kernels can order the same FP32 sums differently.
            atol, rtol = (2e-6, 2e-6) if mixed else (1e-11, 1e-10)
            if self.validate and (
                not torch.allclose(2 * logs.real - log_z, logp, atol=atol, rtol=rtol)
                or (
                    value is not None
                    and not torch.allclose(
                        logs, wavefunction_values(model, x), atol=atol, rtol=rtol
                    )
                )
            ):
                raise ValueError("conditional probabilities or phases disagree with model forward")
            return logs

        session = prepare_autoregressive(
            model,
            space=self.space,
            device=device,
            cache=self.cache,
            memory_budget_bytes=self.memory_budget_bytes,
        )
        if session is None and self.cache not in ("none", "auto"):
            raise ValueError("model does not support the requested decode cache")
        try:
            shared = getattr(session, "fixed_bytes", 0)
            budget = (
                min(
                    self.memory_budget_bytes,
                    getattr(session, "memory_budget_bytes", self.memory_budget_bytes),
                )
                - shared
            )
            # An uncached Transformer shares the constraint table even in a tensor-only rollout.
            if compiled is not None and shared and not getattr(session, "uncached", False):
                raise ValueError(
                    "compiled IID requires a tensor-only conditional without shared environments"
                )
            log_z = 0.0
            if self.validate:
                norm = getattr(session, "log_normalizer", None)
                if norm is None:
                    norm = log_born_normalizer(model, space=self.space, device=device)
                log_z = _checked_log_normalizer(norm, device)
            with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
                args = (condition, finish, n_samples, generator, session, budget)
                result = (
                    self._tree(*args)
                    if self.method == "tree"
                    else self._iid(*args, compiled=compiled)
                )
            # Check completed amplitudes before handing the batch to the estimator.
            if self.validate and result.counts is not None:
                if (result.counts <= 0).any() or result.counts.sum() != n_samples:
                    raise NumericalValueError("autoregressive tree lost sample multiplicities")
            if mixed and not self.validate:
                logs = result.log_psi
                if logs is None or not torch.isfinite(logs).all():
                    raise NumericalValueError(
                        "autoregressive sampling produced invalid log amplitudes"
                    )
            if session is not None:
                self.diagnostics.update(
                    cache_bytes=session.peak_bytes,
                    cache_materialization_bytes=session.materialized_bytes,
                    kv_materialization_bytes=session.materialized_bytes,
                )
            if self.method == "tree" and shared and session is not None:
                self.diagnostics["tree_peak_bytes"] = max(
                    self.diagnostics["tree_peak_bytes"] + shared, session.peak_bytes
                )
            return result, None
        finally:
            if session is not None:
                session.close()

    def _iid(self, condition, finish, n_samples, generator, session, budget, *, compiled=None):
        length = len(self.space.dims)
        row_bytes = 8 * length + 16
        space_left = budget - n_samples * row_bytes
        chunk = min(self.chunk_size, space_left // (2 * row_bytes + 64 * max(self.space.dims)))
        if session is not None:
            decode_bytes = session.workspace(length - 1) + session.row_bytes(length)
            if hasattr(session, "forward_row_bytes"):
                decode_bytes = max(
                    session.forward_row_bytes,
                    *(session.workspace(i) + session.row_bytes(i + 1) for i in range(length)),
                )
            chunk = min(
                chunk,
                space_left // (2 * row_bytes + 64 * max(self.space.dims) + decode_bytes),
            )
        if chunk < 1:
            raise MemoryError("IID output and conditional workspace exceed sampling budget")
        x = torch.empty((n_samples, length), device=generator.device, dtype=torch.int64)
        logs = None
        binary = self.execution == "auto" and all(d == 2 for d in self.space.dims)
        draw = None
        if binary and compiled is None and use_nvidia_triton(x.device, self.execution):
            from nqs_torch._kernels.triton.sampler.binary import draw_binary as draw

        for start in range(0, n_samples, chunk):
            batch = x[start : start + chunk]
            logp = torch.zeros(len(batch), device=x.device, dtype=torch.float64)
            cache = None if session is None else session.initial(len(batch))
            uniforms = (
                torch.rand(
                    (length, len(batch)), dtype=torch.float64, device=x.device, generator=generator
                )
                if binary
                else None
            )
            if compiled is not None:
                result, logp = compiled(condition, uniforms)
                batch.copy_(result)
            else:
                for site in range(length):
                    values, cache = self._conditional(
                        condition, batch[:, :site], site, session, cache
                    )
                    if draw is not None:
                        assert uniforms is not None
                        draw(values, uniforms[site], batch[:, site], logp)
                        continue
                    if uniforms is None:
                        choice = torch.multinomial(values.exp(), 1, generator=generator)
                    else:
                        # Compare against the smaller probability directly, including exact nodes.
                        a, b = values.unbind(1)
                        rare = uniforms[site] < torch.minimum(a, b).exp()
                        choice = ((a < b) ^ rare).long()[:, None]
                    batch[:, site] = choice[:, 0]
                    logp += values.gather(1, choice)[:, 0]
            value = finish(batch, logp)
            if logs is None:
                logs = value.new_empty(n_samples)
            logs[start : start + len(batch)] = value
        self.diagnostics.update(
            n_prefix_evaluations=n_samples * length,
            conditional_batches=((n_samples + chunk - 1) // chunk) * length,
            max_frontier=min(n_samples, chunk),
        )
        return SampleBatch(x, log_psi=logs)

    def _tree(self, condition, finish, n_samples, generator, session, budget):
        if n_samples > 2**53:
            raise ValueError("a tree's FP64 binomial trial count must be at most 2**53")
        device = generator.device
        root = torch.empty((1, 0), dtype=torch.int64, device=device)
        root_cache = None if session is None else session.initial(1)
        pending = deque(
            [
                (
                    root,
                    root.new_tensor([n_samples]),
                    torch.zeros(1, device=device, dtype=torch.float64),
                    root_cache,
                )
            ]
        )
        leaves, multiplicities, amplitudes = [], [], []

        def retained_cache(cache):
            return 0 if session is None else session.retained(cache)

        def tensors_bytes(*arrays):
            return sum(a.untyped_storage().nbytes() for a in arrays)

        shared_tensors = getattr(session, "storage_tensors", None)
        reserve_branch = (
            None if session is None else getattr(session, "branch_bytes", session.row_bytes)
        )

        def frontier_bytes(entries):
            # Slices and sibling subtrees may keep the same page alive many times.
            storage = {}
            for x, c, lp, kv in entries:
                history = (
                    shared_tensors(kv) if kv is not None and shared_tensors is not None else ()
                )
                for tensor in (x, c, lp, *history):
                    buf = tensor.untyped_storage()
                    storage[buf.data_ptr()] = buf.nbytes()
            return sum(storage.values())

        pending_bytes = 16 + retained_cache(root_cache)
        waiting_rows = 1
        output_bytes = 0
        length = len(self.space.dims)
        diagnostics = self.diagnostics
        bfs = self.traversal == "bfs"
        split_counts = _multinomial_counts
        gather_children = record_singletons = None
        if use_triton_count_tree(root.device, self.execution, self.space.dims):
            from nqs_torch._kernels.triton.sampler.tree import (
                children,
                multinomial_counts,
                record_singletons,
            )

            gather_children, split_counts = children, multinomial_counts
        # A count-one prefix can only produce one child at every remaining depth.
        # Bound the entire suffix before replacing dynamic compaction with a dense rollout.
        suffix_bytes = 4 * (8 * length + 24) + 128 * max(self.space.dims)
        if gather_children is not None and session is not None:
            suffix_bytes += max(
                session.workspace(j) + session.row_bytes(j + 1) for j in range(length)
            )
        forward_bytes = getattr(session, "forward_row_bytes", 0)
        suffix_bytes += forward_bytes
        suffix_min_rows = max(16, min(n_samples, self.chunk_size) // 8)
        while pending:
            prefix, count, logp, cache = pending.popleft() if bfs else pending.pop()
            size, site = prefix.shape
            parent_bytes = tensors_bytes(prefix, count, logp) + retained_cache(cache)
            waiting_rows -= size
            pending_bytes -= parent_bytes
            dim = self.space.dims[site]
            # Reserve both leaf lists and the final concatenation. Each live parent
            # can produce at most dim children; budget before drawing or gathering them.
            per_row = dim * (8 * (site + 1) + 128) + 64
            if session is not None:
                assert reserve_branch is not None
                per_row += session.workspace(site) + dim * reserve_branch(site + 1)
            if site + 1 == length:
                per_row += dim * forward_bytes
            retained = pending_bytes + parent_bytes + 2 * output_bytes
            if (
                shared_tensors is not None
                and retained + min(size, self.chunk_size) * per_row > budget
            ):
                retained = 2 * output_bytes + frontier_bytes(
                    (*pending, (prefix, count, logp, cache))
                )
            capacity = min(self.chunk_size, (budget - retained) // per_row)
            if capacity < 1:
                raise MemoryError("tree frontier, leaves and workspace exceed sampling budget")
            if site == 1 and self.traversal == "dfs":
                capacity = 1
            if size > capacity:
                # Balance blocks so a single overflow child cannot launch an entire tiny subtree.
                blocks = (size + capacity - 1) // capacity
                capacity = (size + blocks - 1) // blocks
                # Account the backing storage while either frontier slice is still live.
                deferred = None if session is None else session.branch(cache, slice(capacity, None))
                rest = (prefix[capacity:], count[capacity:], logp[capacity:], deferred)
                if bfs:
                    pending.appendleft(rest)
                else:
                    pending.append(rest)
                # Deferred slices retain the entire original parent storage.
                pending_bytes += tensors_bytes(prefix, count, logp) + retained_cache(deferred)
                waiting_rows += size - capacity
                prefix, count, logp = prefix[:capacity], count[:capacity], logp[:capacity]
                cache = None if session is None else session.branch(cache, slice(capacity))
            singletons = (
                split_counts is not _multinomial_counts
                and self.traversal == "auto"
                and length - site >= 4
                and (site % 4 == 0 or len(prefix) == n_samples)
                and len(prefix) >= suffix_min_rows
                and retained + len(prefix) * suffix_bytes <= budget
                and (len(prefix) == n_samples or int(count.max()) == 1)
            )
            depth = length - site if singletons else 1
            cost = suffix_bytes if singletons else per_row
            diagnostics["tree_peak_bytes"] = max(
                diagnostics["tree_peak_bytes"], retained + len(prefix) * cost
            )
            diagnostics["max_frontier"] = max(
                diagnostics["max_frontier"], waiting_rows + len(prefix)
            )
            diagnostics["n_prefix_evaluations"] += len(prefix) * depth
            diagnostics["conditional_batches"] += depth
            child_cache = None
            if singletons:
                assert record_singletons is not None
                child = prefix.new_empty((len(prefix), length))
                child[:, :site] = prefix
                child_logp = logp.clone(memory_format=torch.contiguous_format)
                for j in range(site, length):
                    logs, cache = self._conditional(condition, child[:, :j], j, session, cache)
                    draws = split_counts(logs, count, generator)
                    record_singletons(draws, logs, child[:, j], child_logp)
                child_count = torch.ones_like(count)
                draws = logs = None
            else:
                logs, updated = self._conditional(condition, prefix, site, session, cache)
                counts = split_counts(logs, count, generator)
                parent, token = counts.nonzero(as_tuple=True)
                if gather_children is None:
                    child = torch.cat((prefix[parent], token[:, None]), dim=1)
                    child_count = counts[parent, token]
                    child_logp = logp[parent] + logs[parent, token]
                else:
                    child, child_count, child_logp = gather_children(
                        prefix, counts, logs, logp, parent, token
                    )
                if site + 1 < length and session is not None:
                    child_cache = session.branch(updated, parent)
                del updated, parent, token, counts, logs
            if site + depth == length:
                leaf_bytes = len(child) * (8 * length + 24)
                if 2 * (output_bytes + leaf_bytes) + pending_bytes > budget:
                    if (
                        shared_tensors is None
                        or 2 * (output_bytes + leaf_bytes) + frontier_bytes(pending) > budget
                    ):
                        raise MemoryError("unique leaf output exceeds sampling budget")
                leaves.append(child)
                multiplicities.append(child_count)
                amplitudes.append(finish(child, child_logp))
                output_bytes += leaf_bytes
            else:
                pending.append((child, child_count, child_logp, child_cache))
                pending_bytes += tensors_bytes(child, child_count, child_logp) + retained_cache(
                    child_cache
                )
                waiting_rows += len(child)
            del cache, child_cache

        def join(parts):
            return parts[0] if len(parts) == 1 else torch.cat(parts)

        return SampleBatch(join(leaves), counts=join(multiplicities), log_psi=join(amplitudes))
