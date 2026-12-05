"""Exact rank-local wavefunction values retained for one frozen evaluation."""

import torch

from ..hilbert._configuration import pack_ids


class AmplitudeCache:
    """Bounded window of full keys and absolute logs. A miss always evaluates the model."""

    def __init__(self, space, budget, seed=None, info=None):
        self.bits = max(1, (max(space.dims) - 1).bit_length()) if space is not None else None
        self.budget = budget
        self.info = info
        self.keys = self.logs = None
        self.hits = self.misses = self.evicted = self.peak = 0
        if seed is not None:
            x, logs = seed
            keys = self.encode(x)
            # Center storage belongs to this evaluation scope. L2 has its own explicit cap.
            self.seed_keys, self.seed_logs = self._ordered(keys, logs.detach())
        else:
            self.seed_keys = self.seed_logs = None

    def encode(self, x):
        return x if self.bits is None else pack_ids(x, self.bits)

    @staticmethod
    def _ordered(keys, logs):
        if keys.shape[1] == 1:
            order = keys[:, 0].argsort()
            return keys[order], logs[order]
        return keys, logs

    @staticmethod
    def _lookup(keys, table):
        if keys.shape[1] == 1:
            slot = torch.searchsorted(table[:, 0].contiguous(), keys[:, 0].contiguous()).clamp_max_(
                len(table) - 1
            )
            return torch.where(table[slot, 0] == keys[:, 0], slot, -1)
        # Assign IDs to complete words. Equal hashes or shared low words cannot alias.
        _, inverse = torch.unique(torch.cat((table, keys)), dim=0, return_inverse=True)
        owners = inverse.new_full((len(inverse),), -1)
        owners[inverse[: len(table)]] = torch.arange(len(table), device=keys.device)
        return owners[inverse[len(table) :]]

    def evaluate(self, keys, inputs, run):
        missing = torch.arange(len(keys), device=keys.device)
        output = None
        for table, logs in ((self.seed_keys, self.seed_logs), (self.keys, self.logs)):
            if table is None or logs is None or not len(table) or not len(missing):
                continue
            index = self._lookup(keys[missing], table)
            active = index >= 0
            if output is None:
                output = logs.new_empty(len(keys))
            if logs.is_complex() and not output.is_complex():
                output = output.to(logs.dtype)
            output[missing[active]] = logs[index[active]].to(output.dtype)
            missing = missing[~active]
        size = len(missing)
        self.hits += len(keys) - size
        self.misses += size
        if size:
            values = run(inputs if size == len(keys) else inputs[missing])
            if size == len(keys):
                output = values
            else:
                if values.is_complex() and not output.is_complex():
                    output = output.to(values.dtype)
                output[missing] = values.to(output.dtype)
            capacity = self.budget // (keys.shape[1] * keys.element_size() + 16)
            if capacity:
                added = min(size, capacity)
                old = 0 if self.keys is None else len(self.keys)
                keep = min(capacity - added, old)
                key = keys[missing[-added:]]
                log = values[-added:].clone()
                if keep:
                    assert self.keys is not None and self.logs is not None
                    key = torch.cat((self.keys[-keep:], key))
                    log = torch.cat((self.logs[-keep:], log))
                self.evicted += old - keep
                self.keys, self.logs = self._ordered(key, log)
                self.peak = max(self.peak, self.keys.nbytes + self.logs.nbytes)
        if self.info is not None:
            seed_bytes = (
                0
                if self.seed_keys is None or self.seed_logs is None
                else self.seed_keys.nbytes + self.seed_logs.nbytes
            )
            self.info.update(
                hits=self.hits,
                misses=self.misses,
                evictions=self.evicted,
                cache_bytes=self.peak,
                center_bytes=seed_bytes,
            )
        return output
