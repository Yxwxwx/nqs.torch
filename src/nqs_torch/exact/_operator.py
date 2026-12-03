"""Bounded CSR assembly and matrix-free application on the same ordered sector."""

from operator import index

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator

from nqs_torch._dispatch import (
    use_column_spmv,
    use_device_assembly,
    use_shared_triton,
    validate_execution,
)
from nqs_torch.hamiltonian import _row_query, _uses_compiled_rows

from ._binary import lower_binary

DEFAULT_BUDGET = 1 << 30


def _numpy_dtype(h):
    return np.dtype(np.complex128 if h.dtype == torch.complex128 else np.float64)


def _row_slots(h):
    """Bound distinct columns including the diagonal, even for overridden rows."""
    d = h.index.dimension
    return min(d, h._plan.row_capacity + 1) if _uses_compiled_rows(h) else d


def _index_dtype(h):
    d = h.index.dimension
    return np.int32 if d * max(1, _row_slots(h)) <= np.iinfo(np.int32).max else np.int64


def _csr_budget(h, rows=None):
    if rows is None:
        rows = h.index.dimension
    item = _numpy_dtype(h).itemsize
    idx = np.dtype(_index_dtype(h)).itemsize
    nnz = rows * _row_slots(h)
    return nnz * (item + idx) + (rows + 1) * idx


def _bytes_per_row(h, columns=1):
    """Conservative tensor scratch bound for expansion, coalescing, and multiplication."""
    sites = len(h.space.dims)
    compiled = _uses_compiled_rows(h)
    slots = h._plan.row_capacity + 1 if compiled else h.index.dimension
    extra_slots = getattr(h._plan, "slot_count", 0) if compiled else 0
    return 192 * sites * slots + 128 * slots * max(1, columns) + 96 * extra_slots + 256


def _budgeted_chunk(h, budget, reserved, chunk_size, columns=1):
    budget = index(budget)
    chunk_size = index(chunk_size)
    d = h.index.dimension
    if chunk_size < 1 or budget < 1:
        raise ValueError("memory budget and chunk size must be positive")
    h.index.require_int64()
    per_row = _bytes_per_row(h, columns)
    if reserved > budget or (d and budget - reserved < per_row):
        raise MemoryError(
            f"sector D={d} requires approximately {reserved + (per_row if d else 0)} bytes "
            f"for storage and a one-row workspace; budget is {budget} bytes"
        )
    return max(1, min(chunk_size, (budget - reserved) // per_row))


def _general_blocks(h, chunk_size, start, stop, execution):
    basis = h.index
    query = _row_query(h, execution, validated=True)
    rank = basis._rank if _uses_compiled_rows(h) else basis.rank
    for x in basis.iter_chunks(chunk_size, start=start, stop=stop):
        diag, offsets, states, values = query(x)
        yield (
            diag.numpy(force=True),
            offsets.numpy(),
            rank(states).numpy(),
            values.numpy(force=True),
        )


def to_scipy_csr(h, *, chunk_size=4096, memory_budget_bytes=DEFAULT_BUDGET, execution="auto"):
    """Assemble sorted CSR on CPU, using a one-row upper bound and chunked fills."""
    validate_execution(execution)
    d = h.index.dimension
    chunk_size = _budgeted_chunk(h, memory_budget_bytes, _csr_budget(h), chunk_size)
    available = memory_budget_bytes - _csr_budget(h) - chunk_size * _bytes_per_row(h)
    return _assemble_csr(h, chunk_size, 0, d, available, execution=execution)


def _assemble_device_csr(h, chunk_size, first, stop, device, execution):
    """Build sorted rows of [stop-first, D] directly on their execution device."""
    basis = h.index
    dtype = torch.int32 if _index_dtype(h) == np.int32 else torch.int64
    ptr = torch.zeros(stop - first + 1, device=device, dtype=dtype)
    capacity = (stop - first) * _row_slots(h)
    columns = torch.empty(capacity, dtype=dtype, device=device)
    data = torch.empty(capacity, dtype=h.dtype, device=device)
    cursor = 0
    start = 0
    query = _row_query(h, execution, validated=True)
    rank = basis._rank if _uses_compiled_rows(h) else basis.rank
    for x in basis.iter_chunks(chunk_size, device, start=first, stop=stop):
        diagonal, offsets, states, values = query(x)
        local = torch.arange(len(x), device=device)
        has_diag = diagonal != 0
        bra = torch.repeat_interleave(local, offsets.diff(), output_size=len(values))
        rows = torch.cat((bra, local[has_diag]))
        cols = torch.cat((rank(states), local[has_diag] + first + start))
        vals = torch.cat((values, diagonal[has_diag]))
        # Sorting columns then stably grouping rows avoids overflow of row*D+column.
        by_col = torch.argsort(cols)
        order = by_col[torch.argsort(rows[by_col], stable=True)]
        end = cursor + len(vals)
        columns[cursor:end] = cols[order]
        data[cursor:end] = vals[order]
        ptr[start + 1 : start + len(x) + 1] = cursor + offsets[1:] + has_diag.cumsum(0)
        cursor = end
        start += len(x)
    return torch.sparse_csr_tensor(
        ptr,
        columns[:cursor],
        data[:cursor],
        size=(stop - first, basis.dimension),
        device=device,
        check_invariants=False,
    )


def _assemble_csr(h, chunk_size, first, stop, index_budget, *, execution="auto"):
    basis = h.index
    d = basis.dimension
    n_rows = stop - first
    index_type = _index_dtype(h)
    indptr = np.zeros(n_rows + 1, dtype=index_type)
    columns = np.empty(n_rows * _row_slots(h), dtype=index_type)
    data = np.empty(len(columns), dtype=_numpy_dtype(h))
    start = 0
    cursor = 0
    binary = lower_binary(h, _numpy_dtype(h), index_budget) if execution == "auto" else None
    if binary:
        blocks = binary.blocks(chunk_size, first, stop)
    elif (
        first == 0
        and stop == d
        and execution == "auto"
        and _uses_compiled_rows(h)
        and h._definition is not None
        and 0 < d <= min(4096, chunk_size)
        and d * h._plan._total < 2**63
    ):
        blocks = (h._plan.packed_cpu_rows(basis._unrank_numpy()),)
    else:
        blocks = _general_blocks(h, chunk_size, first, stop, execution)
    for diag, offsets, cols, values in blocks:
        n = len(diag)
        ends = offsets[1:]
        counts = np.diff(offsets)
        ids = np.arange(n)
        has_diag = diag != 0
        extra = np.cumsum(has_diag)
        # Store the diagonal after its row's other entries; CSR sorts once at the end.
        next_cursor = cursor + len(cols) + extra[-1]
        placed = np.arange(len(cols)) + np.repeat(extra - has_diag, counts)
        diag_pos = ends[has_diag] + extra[has_diag] - 1
        columns[cursor + placed] = cols
        data[cursor + placed] = values
        columns[cursor + diag_pos] = first + start + ids[has_diag]
        data[cursor + diag_pos] = diag[has_diag]
        indptr[start + 1 : start + n + 1] = cursor + ends + extra
        cursor = next_cursor
        start += n
    # Release over-allocation before handing out the arrays. NumPy owns both buffers.
    columns.resize(cursor, refcheck=False)
    data.resize(cursor, refcheck=False)
    matrix = csr_matrix((data, columns, indptr), shape=(n_rows, d), copy=False)
    matrix.sort_indices()
    return matrix


def _matrix_free(h, chunk_size, *, device="cpu", index_budget=0, execution="auto", shard=None):
    basis = h.index
    device = torch.device(device)
    triton = use_shared_triton(device, execution)
    optimized = (device.type == "cpu" and execution == "auto" and shard is None) or triton
    rows = slice(0, basis.dimension) if shard is None else shard.rows
    start, stop = rows.start, rows.stop
    binary = lower_binary(h, _numpy_dtype(h), index_budget) if optimized else None
    if binary is not None:
        if device.type == "cpu":
            return lambda v: torch.from_numpy(binary.matmat(v.numpy(), chunk_size))

        from .._kernels.triton.exact.binary import make_apply

        apply = make_apply(
            binary.codes[rows],
            binary.rank,
            binary.diagonal,
            binary.exchanges,
            binary.constant,
            binary.dtype,
            device,
            start=start,
        )
        if shard is not None:
            return lambda v: apply(shard.gather(v))
        return apply

    query = _row_query(h, execution, validated=True)
    rank = basis._rank if _uses_compiled_rows(h) else basis.rank

    def apply(v):
        if shard is not None:
            v = shard.gather(v)
        output = v.new_empty(
            (stop - start, v.shape[1]), dtype=torch.promote_types(h.dtype, v.dtype)
        )
        offset = start
        for x in basis.iter_chunks(chunk_size, v.device, start=start, stop=stop):
            diag, offsets, states, vals = query(x)
            end = offset + len(x)
            target = rank(states)
            counts = offsets.diff()
            rows = torch.repeat_interleave(
                torch.arange(len(x), device=v.device), counts, output_size=len(vals)
            )
            block = diag[:, None] * v[offset:end]
            block.index_add_(0, rows, vals[:, None] * v[target])
            output[offset - start : end - start] = block
            offset = end
        return output

    return apply


def _device_csr_mm(sparse, v, *, tune=False):
    """Use vendor SpMV for skinny FP64 blocks on sufficiently large NVIDIA CSR."""
    if use_device_assembly(v.device):
        # The current vendor sparse.mm copies CSR and dense operands to CPU.
        counts = sparse.crow_indices().diff()
        rows = torch.arange(len(counts), device=v.device).repeat_interleave(
            counts, output_size=sparse._nnz()
        )
        terms = sparse.values()[:, None] * v[sparse.col_indices().long()]
        return v.new_zeros((len(counts), v.shape[1])).index_add_(0, rows, terms)
    width = v.shape[1]
    if use_column_spmv(tune, v.dtype, sparse.shape[0], width):
        if width == 1:
            return torch.mv(sparse, v[:, 0].contiguous())[:, None]
        return torch.stack([torch.mv(sparse, col.contiguous()) for col in v.unbind(1)], dim=1)
    return torch.sparse.mm(sparse, v.contiguous())


def as_linear_operator(h, *, chunk_size=4096, memory_budget_bytes=DEFAULT_BUDGET):
    """Return a CPU SciPy operator reusing each row block across all input columns."""
    d = h.index.dimension
    dtype = _numpy_dtype(h)
    reserve = 2 * d * dtype.itemsize
    _budgeted_chunk(h, memory_budget_bytes, reserve, chunk_size)
    free = memory_budget_bytes - reserve - _bytes_per_row(h)
    binary = lower_binary(h, dtype, free)
    if binary is not None:
        reserve = binary.codes.nbytes + binary.rank.nbytes
    else:
        reserve = 0

    def matmat(v):
        work_dtype = np.result_type(v.dtype, dtype)
        valid_chunk = _budgeted_chunk(
            h,
            memory_budget_bytes,
            reserve + 2 * v.size * work_dtype.itemsize,
            chunk_size,
            v.shape[1],
        )
        v = np.asarray(v, dtype=work_dtype, order="C")
        if not v.flags.writeable:
            v = v.copy()
        if binary is not None:
            return binary.matmat(v, valid_chunk)
        return _matrix_free(h, valid_chunk)(torch.from_numpy(v)).numpy()

    return LinearOperator(
        (d, d), dtype=dtype, matvec=lambda v: matmat(v.reshape(-1, 1))[:, 0], matmat=matmat
    )
