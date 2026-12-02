"""Independent Born draws and their exact multinomial prefix tree."""

from operator import index

import torch

from nqs_torch._dispatch import validate_execution
from nqs_torch._wavefunction import check_wavefunction_values
from nqs_torch.wavefunction import (
    conditional_log_probs,
    finalize_autoregressive,
    prepare_autoregressive,
)

from ._state import SampleBatch


def _multinomial_counts(logs, counts, generator):
    """Conditional binomials use FP64 trials (exact integers through 2**53)."""
    p = logs.exp()
    mass = p.flip((1,)).cumsum(1).flip((1,))
    result = torch.empty(p.shape, dtype=torch.int64, device=p.device)
    remaining = counts
    for i in range(p.shape[1] - 1):
        ratio = p[:, i] / torch.where(mass[:, i] > 0, mass[:, i], 1.0)
        draw = torch.binomial(remaining.double(), ratio, generator=generator).long()
        result[:, i] = draw
        remaining = remaining - draw
    result[:, -1] = remaining
    return result


class AutoregressiveSampler:
    """Rank-local IID draws or unique leaves with positive occurrence counts."""

    provides_sample_logs = True

    def __init__(
        self,
        space,
        *,
        method="iid",
        traversal="auto",
        cache="auto",
        chunk_size=2048,
        memory_budget_bytes=2 << 30,
        execution="auto",
        validate=False,
    ):
        validate_execution(execution)
        if method not in ("iid", "tree") or traversal not in ("bfs", "dfs", "auto"):
            raise ValueError("expected iid/tree sampling and auto/bfs/dfs traversal")
        if method == "iid" and traversal != "auto":
            raise ValueError("traversal applies only to tree sampling")
        if cache not in ("auto", "none", "contiguous", "shared_prefix"):
            raise ValueError("unknown decode cache policy")
        self.cache = cache
        self.space, self.method, self.traversal = space, method, traversal
        self.chunk_size, self.memory_budget_bytes = map(index, (chunk_size, memory_budget_bytes))
        if min(self.chunk_size, self.memory_budget_bytes) < 1:
            raise ValueError("chunk size and workspace budget must be positive")
        self.execution, self.validate = execution, validate
        self.diagnostics = {}

    def _conditional(self, condition, prefix, site, session, cache):
        if session is None:
            values = condition(prefix, site=site)
        else:
            values, cache = session.step(prefix, site=site, cache=cache)
        if (
            not isinstance(values, torch.Tensor)
            or values.shape != (len(prefix), self.space.dims[site])
            or values.dtype != torch.float64
            or values.device != prefix.device
        ):
            raise ValueError(
                "conditional_log_probs must return FP64 [batch, local_dim] on the input device"
            )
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
        return values, cache

    @torch.no_grad()
    def sample(self, model, *, n_samples, generator, state=None):
        n_samples = index(n_samples)
        if state is not None or not 0 <= n_samples <= torch.iinfo(torch.int64).max:
            raise ValueError(
                "AR sampling needs nonnegative int64 n_samples and no persistent state"
            )
        if getattr(model, "space", self.space) is not self.space:
            raise ValueError("model and sampler must have the same space")
        device = generator.device
        if isinstance(model, torch.nn.Module) and any(
            t.device != device for t in (*model.parameters(), *model.buffers())
        ):
            raise ValueError("model and sampler generator must use the same device")
        condition = conditional_log_probs.resolve(model)
        if condition is None:
            raise TypeError("AR sampling requires conditional_log_probs")
        length = len(self.space.dims)
        self.diagnostics = dict(
            n_samples_local=n_samples, n_prefix_evaluations=0, max_frontier=0, tree_peak_bytes=0
        )
        if not n_samples:
            x = torch.empty((0, length), device=device, dtype=torch.int64)
            return SampleBatch(x, counts=x[:, 0] if self.method == "tree" else None), None
        finalize = finalize_autoregressive.resolve(model)

        def finish(x, logp):
            value = None if finalize is None else finalize(x, log_probability=logp)
            logs = check_wavefunction_values(model(x) if value is None else value, x)
            if self.validate and (
                not torch.allclose(2 * logs.real, logp, atol=1e-11, rtol=1e-10)
                or not torch.allclose(logs, model(x), atol=1e-11, rtol=1e-10)
            ):
                raise ValueError("conditional probabilities or phases disagree with model forward")
            return logs

        sample = self._tree if self.method == "tree" else self._iid
        session = None
        if self.cache != "none":
            session = prepare_autoregressive(
                model,
                space=self.space,
                device=device,
                cache=self.cache,
                memory_budget_bytes=self.memory_budget_bytes,
            )
            if session is None and self.cache != "auto":
                raise ValueError("model does not support the requested decode cache")
        try:
            result = sample(condition, finish, n_samples, generator, session)
            if session is not None:
                self.diagnostics.update(
                    cache_bytes=session.peak_bytes,
                    kv_materialization_bytes=session.materialized_bytes,
                )
            return result, None
        finally:
            if session is not None:
                session.close()

    def _iid(self, condition, finish, n_samples, generator, session):
        length = len(self.space.dims)
        row_bytes = 8 * length + 16
        space_left = self.memory_budget_bytes - n_samples * row_bytes
        chunk = min(self.chunk_size, space_left // (row_bytes + 64 * max(self.space.dims)))
        if session is not None:
            chunk = min(
                chunk,
                space_left
                // (
                    row_bytes
                    + 64 * max(self.space.dims)
                    + session.workspace(length - 1)
                    + session.row_bytes(length)
                ),
            )
        if chunk < 1:
            raise MemoryError("IID output and conditional workspace exceed sampling budget")
        x = torch.empty((n_samples, length), device=generator.device, dtype=torch.int64)
        logs = None
        for start in range(0, n_samples, chunk):
            batch = x[start : start + chunk]
            logp = torch.zeros(len(batch), device=x.device, dtype=torch.float64)
            cache = None if session is None else session.initial(len(batch))
            for site in range(length):
                values, cache = self._conditional(condition, batch[:, :site], site, session, cache)
                choice = torch.multinomial(values.exp(), 1, generator=generator)
                batch[:, site] = choice[:, 0]
                logp += values.gather(1, choice)[:, 0]
            value = finish(batch, logp)
            if logs is None:
                logs = value.new_empty(n_samples)
            logs[start : start + len(batch)] = value
        self.diagnostics.update(
            n_prefix_evaluations=n_samples * length, max_frontier=min(n_samples, chunk)
        )
        return SampleBatch(x, log_psi=logs)

    def _tree(self, condition, finish, n_samples, generator, session):
        if n_samples > 2**53:
            raise ValueError("a tree's FP64 binomial trial count must be at most 2**53")
        device = generator.device
        root = torch.empty((1, 0), dtype=torch.int64, device=device)
        root_cache = None if session is None else session.initial(1)
        pending = [
            (
                root,
                root.new_tensor([n_samples]),
                torch.zeros(1, device=device, dtype=torch.float64),
                root_cache,
            )
        ]
        leaves, multiplicities, amplitudes = [], [], []

        def retained_cache(cache):
            return 0 if session is None else session.retained(cache)

        pending_bytes = 16 + retained_cache(root_cache)
        output_bytes = 0
        length = len(self.space.dims)
        diagnostics = self.diagnostics
        while pending:
            prefix, count, logp, cache = pending.pop()
            size, site = prefix.shape
            parent_bytes = size * (8 * site + 16) + retained_cache(cache)
            pending_bytes -= parent_bytes
            dim = self.space.dims[site]
            # Reserve both leaf lists and the final concatenation. Each live parent
            # can produce at most dim children; budget before drawing or gathering them.
            per_row = dim * (8 * (site + 1) + 128) + 64
            if session is not None:
                per_row += session.workspace(site) + dim * session.row_bytes(site + 1)
            retained = pending_bytes + parent_bytes + 2 * output_bytes
            capacity = min(self.chunk_size, (self.memory_budget_bytes - retained) // per_row)
            if capacity < 1:
                raise MemoryError("tree frontier, leaves and workspace exceed sampling budget")
            if site == 1 and self.traversal == "dfs":
                capacity = 1
            if size > capacity:
                # Own the deferred storage; a small tensor view must not retain a wide frontier.
                deferred = None if session is None else session.branch(cache, slice(capacity, None))
                pending.append((prefix[capacity:], count[capacity:], logp[capacity:], deferred))
                # Deferred slices retain the entire original parent storage.
                pending_bytes += (size - capacity) * (8 * site + 16) + retained_cache(deferred)
                prefix, count, logp = prefix[:capacity], count[:capacity], logp[:capacity]
                cache = None if session is None else session.branch(cache, slice(capacity))
            peak = retained + len(prefix) * per_row
            diagnostics["tree_peak_bytes"] = max(diagnostics["tree_peak_bytes"], peak)
            diagnostics["max_frontier"] = max(diagnostics["max_frontier"], size)
            diagnostics["n_prefix_evaluations"] += len(prefix)
            logs, updated = self._conditional(condition, prefix, site, session, cache)
            counts = _multinomial_counts(logs, count, generator)
            parent, token = (counts > 0).nonzero(as_tuple=True)
            child = torch.cat((prefix[parent], token[:, None]), dim=1)
            child_count = counts[parent, token]
            child_logp = logp[parent] + logs[parent, token]
            if site + 1 == length:
                leaf_bytes = len(child) * (8 * length + 24)
                if 2 * (output_bytes + leaf_bytes) + pending_bytes > self.memory_budget_bytes:
                    raise MemoryError("unique leaf output exceeds sampling budget")
                leaves.append(child)
                multiplicities.append(child_count)
                amplitudes.append(finish(child, child_logp))
                output_bytes += leaf_bytes
            else:
                child_cache = None if session is None else session.branch(updated, parent)
                pending.append((child, child_count, child_logp, child_cache))
                pending_bytes += len(child) * (8 * (site + 1) + 16) + retained_cache(child_cache)

        def join(parts):
            return parts[0] if len(parts) == 1 else torch.cat(parts)

        return SampleBatch(join(leaves), counts=join(multiplicities), log_psi=join(amplitudes))
