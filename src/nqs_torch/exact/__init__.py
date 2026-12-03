"""Lowest Hermitian eigenpairs of a compiled finite-sector Hamiltonian."""

from dataclasses import dataclass
from math import isfinite
from operator import index

import numpy as np
import torch
from scipy.sparse.linalg import ArpackError, ArpackNoConvergence, LinearOperator, eigsh

from nqs_torch._backend import available_memory, on_requested_device, resolve_device
from nqs_torch._dispatch import use_device_assembly, use_nvidia_csr, validate_execution
from nqs_torch.hamiltonian import _row_query, _uses_compiled_rows

from ._block import solve_block
from ._operator import (
    DEFAULT_BUDGET,
    _assemble_csr,
    _assemble_device_csr,
    _budgeted_chunk,
    _bytes_per_row,
    _csr_budget,
    _device_csr_mm,
    _matrix_free,
    _numpy_dtype,
    _row_slots,
)


@dataclass
class Eigenpairs:
    """Eigenvectors are columns in the Hamiltonian sector's lexicographic basis."""

    eigenvalues: torch.Tensor
    eigenvectors: torch.Tensor
    residuals: torch.Tensor
    absolute_residuals: torch.Tensor
    orthogonality: float
    converged: bool
    representation: str
    solver: str
    dtype: torch.dtype
    device: torch.device
    selection_reason: str
    hermiticity: str
    iterations: int | None
    matvecs: int
    restarts: int
    basis_slice: slice | None = None
    global_dimension: int | None = None


class ConvergenceError(RuntimeError):
    """The solve stalled or returned inaccurate pairs. Partial diagnostics are in result."""

    def __init__(self, message, result):
        super().__init__(message)
        self.result = result


class _ArpackOperator(LinearOperator):
    """ARPACK supplies contiguous D-vectors. Avoid revalidating their shape on each iteration."""

    def __init__(self, dimension, dtype, apply):
        super().__init__(dtype, (dimension, dimension))
        self._apply = apply

    def _matvec(self, v):
        return self._apply(v)

    matvec = _matvec


def _arpack(apply, d, k, dtype, tol, maxiter, seed, ncv):
    calls = 0
    rng = np.random.default_rng(seed)

    def solve(mv, nroots):
        nonlocal calls

        def matvec(x):
            nonlocal calls
            calls += 1
            return mv(x)

        v0 = rng.normal(size=d)
        if dtype.kind == "c":
            v0 = v0 + 1j * rng.normal(size=d)
        options = dict(k=nroots, which="SA", tol=tol * 0.05, maxiter=maxiter, v0=v0, ncv=ncv)
        op = _ArpackOperator(d, dtype, matvec)
        try:
            return eigsh(op, **options)
        except ArpackError as error:
            if "ARPACK error -9:" not in str(error):
                raise
            # ARPACK can reject a start in the null space, including an operator
            # whose zero is only exposed after different symbolic terms cancel.
            shifted = _ArpackOperator(d, dtype, lambda x: matvec(x) + x)
            try:
                e, u = eigsh(shifted, **options)
            except ArpackNoConvergence as partial:
                partial.eigenvalues -= 1
                raise
            return e - 1, u

    def ritz(v):
        q = np.linalg.qr(v)[0]
        aq = apply(q)
        projection = q.conj().T @ aq
        e, u = np.linalg.eigh((projection + projection.conj().T) * 0.5)
        return e, q @ u

    complete = True
    try:
        e, u = solve(apply, k)
    except ArpackNoConvergence as error:
        e, u, complete = error.eigenvalues, error.eigenvectors, False
    if len(e):
        e, u = ritz(u)
    # A single starting vector can see only one direction of a degenerate cluster.
    # Probe the complement, replacing the highest Ritz root if a lower one was missed.
    if k > 1 and complete:
        for _ in range(k):
            shift = e[-1] + max(1, abs(e[-1]))
            conjugate = u.conj()

            def deflated(x):
                locked = np.einsum("ij,i->j", conjugate, x)
                return apply(x) + np.einsum("ij,j->i", u, (shift - e) * locked)

            try:
                complement, v = solve(deflated, 1)
            except ArpackNoConvergence:
                complete = False
                break
            if complement[0] >= e[-1] - tol * max(1, abs(e[-1])):
                break
            e, u = ritz(np.column_stack((u, v)))
            e, u = e[:k], u[:, :k]
        else:
            complete = False
    return e, u, calls, complete


def _checked_csr(h, chunk, budget, assume, execution):
    matrix = h.to_scipy_csr(chunk_size=chunk, memory_budget_bytes=budget, execution=execution)
    if _uses_compiled_rows(h) and h._plan.hermitian:
        return matrix, "compiled adjoint pairing"
    if assume:
        return matrix, "user declaration"
    difference = matrix - matrix.getH()
    if np.max(np.abs(difference.data), initial=0) > 1e-12:
        raise ValueError("Hamiltonian is not Hermitian: H differs from H†")
    return matrix, "full sector sparse comparison (1e-12 absolute)"


def _check_device_csr(h, matrix, chunk, assume):
    if _uses_compiled_rows(h) and h._plan.hermitian:
        return "compiled adjoint pairing"
    if assume:
        return "user declaration"
    # Binary-search the sorted reverse row. Scratch scales with the row chunk.
    ptr, cols, values = matrix.crow_indices(), matrix.col_indices(), matrix.values()
    slots = max(1, _row_slots(h))
    block = chunk * slots
    mismatch = torch.zeros((), device=values.device, dtype=torch.float64)
    for start in range(0, values.numel(), block):
        ids = torch.arange(start, min(start + block, values.numel()), device=values.device)
        bra = torch.searchsorted(ptr[1:], ids, right=True)
        ket = cols[ids].long()
        lo, end = ptr[ket].long(), ptr[ket + 1].long()
        hi = end
        for _ in range(slots.bit_length()):
            mid = lo + (hi - lo) // 2
            left = cols[mid.clamp_max(values.numel() - 1)] < bra
            lo, hi = torch.where(left & (lo < hi), mid + 1, lo), torch.where(left, hi, mid)
        pos = lo.clamp_max(values.numel() - 1)
        partner = torch.where((lo < end) & (cols[pos] == bra), values[pos].conj(), 0)
        mismatch = torch.maximum(mismatch, (values[ids] - partner).abs().amax())
    if bool(mismatch > 1e-12):
        raise ValueError("Hamiltonian is not Hermitian: H differs from H†")
    return "full device sparse comparison (1e-12 absolute)"


def _check_matrix_free(h, assume, execution, *, device=None):
    compiled = _uses_compiled_rows(h)
    if compiled and h._plan.hermitian:
        return "compiled adjoint pairing"
    if assume:
        return "user declaration"
    capacity = h._plan.row_capacity if compiled else _row_slots(h)
    work = h.index.dimension * max(1, capacity) ** 2 * len(h.space.dims)
    # shortcut: stream all reverse entries for small cases; larger unpaired expressions need a declaration.
    if work > 2_000_000:
        raise ValueError(
            "matrix-free cannot prove Hermiticity by compiled adjoint pairing; "
            "use CSR to check the full sector or declare assume_hermitian=True"
        )
    query = _row_query(h, execution, validated=True)

    if device is not None and use_device_assembly(device):
        for x in h.index.iter_chunks(1, device):
            diagonal, _, states, values = query(x)
            mismatch = (diagonal - diagonal.conj()).abs().sum()
            for ys, coeff in zip(states.split(32), values.split(32)):
                if len(ys):
                    _, offsets, targets, reverse = query(ys)
                    rows = torch.arange(len(ys), device=device).repeat_interleave(
                        offsets.diff(), output_size=len(reverse)
                    )
                    adjoint = coeff.new_zeros(len(ys)).index_add_(
                        0, rows, reverse * (targets == x).all(-1)
                    )
                    mismatch = torch.maximum(mismatch, (coeff - adjoint.conj()).abs().amax())
            if bool(mismatch > 1e-12):
                raise ValueError("Hamiltonian is not Hermitian: a reverse matrix entry differs")
        return "device reverse-entry comparison (1e-12 absolute)"

    def row(state):
        if compiled:
            return h._plan.reference_row(state, h._definition, h._expression)
        entries = query(torch.tensor([state], dtype=torch.int64))
        values = dict(
            zip(map(tuple, entries.states.tolist()), entries.values.tolist(), strict=True)
        )
        values[state] = entries.diagonal.item()
        return values

    for x in h.index.iter_chunks(chunk_size=32):
        for bra in map(tuple, x.tolist()):
            for ket, value in row(bra).items():
                reverse = row(ket).get(bra, 0)
                if abs(value - np.conj(reverse)) > 1e-12:
                    raise ValueError(f"Hamiltonian is not Hermitian at {bra}, {ket}")
    return "streamed full-sector reverse-entry comparison (1e-12 absolute)"


@on_requested_device
def diagonalize(
    h,
    *,
    k=1,
    tol=1e-10,
    maxiter=None,
    which="SA",
    device="cpu",
    representation="auto",
    memory_budget_bytes=DEFAULT_BUDGET,
    seed=0,
    chunk_size=4096,
    dense_max_dimension=256,
    assume_hermitian=False,
    execution="auto",
    process_group=None,
):
    """Return lowest eigenpairs with independently recomputed residuals and basis metadata.

    CPU sparse solves use ARPACK. Other PyTorch devices use device-resident
    block Rayleigh–Ritz. execution="torch" selects the portable tensor path
    and disables NVIDIA-specific tuning. Pass an initialized process group
    on every participating rank for a single row-sharded sparse solve.
    """
    if which != "SA":
        raise ValueError("only lowest algebraic eigenvalues (which='SA') are supported")
    if representation not in {"auto", "csr", "matrix_free", "dense"}:
        raise ValueError(f"unsupported representation {representation!r}")
    if not isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive")
    k, budget = index(k), index(memory_budget_bytes)
    d = h.index.dimension
    h.index.require_int64()
    if d == 0:
        raise ValueError("no eigenpairs in an empty sector (D=0)")
    if not 1 <= k <= d:
        raise ValueError(f"k={k} must be in [1, D={d}]")
    dtype = h.dtype
    device = resolve_device(device, dtype)
    validate_execution(execution)
    nvidia_tuning = use_nvidia_csr(device, execution)
    shard = None
    if process_group is not None:
        from ._distributed import SectorShard

        if representation == "dense":
            raise ValueError("distributed ED requires csr, matrix_free or auto")
        shard = SectorShard(process_group, d)
    on_cpu = device.type == "cpu" and shard is None
    budget = available_memory(device, budget)
    if shard is not None:
        budget = shard.minimum_budget(min(budget, 2**63 - 1), device)
    maxiter = index(maxiter) if maxiter is not None else (10 * d if on_cpu else 300)
    if maxiter < 1:
        raise ValueError("maxiter must be positive")
    item = _numpy_dtype(h).itemsize
    ncv = min(d, max(20, 2 * k + 1))
    dense_max_dimension = index(dense_max_dimension)
    if dense_max_dimension < 1:
        raise ValueError("dense_max_dimension must be positive")
    subspace = min(d if d <= dense_max_dimension else d - 1, max(32, 5 * k + 4))
    if d == 1:
        vector_bytes = 8 * item
    elif representation == "dense":
        if d > dense_max_dimension:
            raise ValueError(f"dense D={d} exceeds dense_max_dimension={dense_max_dimension}")
        vector_bytes = (6 * d * d + 4 * d * k) * item
    else:
        limit = d - 1 if on_cpu and dtype == torch.complex128 else d
        if k >= limit:
            raise ValueError(
                f"sparse k={k} requires k<{limit} at D={d}; use explicit dense for small full spectra"
            )
        if d > dense_max_dimension and 2 * k + 1 >= d:
            raise ValueError(f"k={k} at D={d} requires a nearly full Krylov space")
        if on_cpu:
            vector_bytes = item * (d * (ncv + 8 * k + 12) + 4 * ncv * ncv)
        else:
            resident = d if shard is None else shard.padded_rows
            vector_bytes = item * (resident * (6 * subspace + 8 * k + 12) + 4 * subspace**2)
            if shard is not None:
                vector_bytes += item * ((shard.world + 1) * resident * min(d, k + 2))
    csr_bytes = _csr_budget(h, None if shard is None else shard.padded_rows)
    csr_copies = 1 if on_cpu else 2
    compiled = _uses_compiled_rows(h)
    if not (compiled and h._plan.hermitian) and not assume_hermitian:
        csr_copies = max(csr_copies, 4)
    reason = "explicit user selection"
    if representation == "auto" and device.type not in ("cpu", "cuda"):
        representation = "matrix_free"
        reason = f"portable matrix-free path on {device.type}"
    if representation == "auto":
        try:
            _budgeted_chunk(h, budget, vector_bytes + csr_copies * csr_bytes, chunk_size)
        except MemoryError:
            representation = "matrix_free"
            reason = "CSR upper bound exceeds remaining budget after Krylov vectors"
        else:
            representation = "csr"
            reason = (
                "CSR upper bound fits budget and avoids regenerating rows on repeated multiplies"
            )
    has_csr = d != 1 and representation in {"csr", "dense"}
    chunk = _budgeted_chunk(
        h, budget, vector_bytes + (csr_copies * csr_bytes if has_csr else 0), chunk_size, k
    )
    iterations, matvecs, restarts, complete = None, 0, 0, True
    cpu_matmul = None
    if d == 1:
        x = next(h.index.iter_chunks(1, device))
        diagonal = _row_query(h, execution, validated=True)(x).diagonal
        if diagonal.is_complex() and abs(diagonal.imag.item()) > 1e-12:
            raise ValueError("D=1 Hamiltonian has a nonreal diagonal")
        e = diagonal.real
        u = torch.ones((1, 1), dtype=dtype, device=device)
        if shard is not None:
            u = u[shard.rows]

        def apply(v):
            return diagonal[:, None] * v

        solver, hermiticity = "analytic D=1", "scalar check"
        representation, reason = "analytic", "one-dimensional sector"
    else:
        if has_csr:
            resident_csr = use_device_assembly(device)
            if resident_csr:
                rows = slice(0, d) if shard is None else shard.rows
                sparse = _assemble_device_csr(h, chunk, rows.start, rows.stop, device, execution)
                hermiticity = (
                    _check_device_csr(h, sparse, chunk, assume_hermitian)
                    if shard is None
                    else _check_matrix_free(h, assume_hermitian, execution, device=device)
                )
            elif shard is None:
                matrix, hermiticity = _checked_csr(h, chunk, budget, assume_hermitian, execution)
            else:
                hermiticity = _check_matrix_free(h, assume_hermitian, execution)
                available = (
                    budget - vector_bytes - csr_copies * csr_bytes - chunk * _bytes_per_row(h)
                )
                matrix = _assemble_csr(
                    h, chunk, shard.rows.start, shard.rows.stop, available, execution=execution
                )
            if not on_cpu and representation != "dense":
                if not resident_csr:
                    sparse = torch.sparse_csr_tensor(
                        torch.from_numpy(matrix.indptr).to(device),
                        torch.from_numpy(matrix.indices).to(device),
                        torch.from_numpy(matrix.data).to(device),
                        size=matrix.shape,
                        device=device,
                        check_invariants=False,
                    )

                def apply(v):
                    if shard is not None:
                        v = shard.gather(v)
                    if not sparse.shape[0]:
                        return v[:0]
                    return _device_csr_mm(sparse, v, tune=nvidia_tuning)

            elif representation == "dense":
                if resident_csr:
                    values = sparse.values()
                    rows = torch.arange(d, device=device).repeat_interleave(
                        sparse.crow_indices().diff().long(), output_size=len(values)
                    )
                    dense = values.new_zeros((d, d))
                    dense[rows, sparse.col_indices().long()] = values
                else:
                    dense = torch.from_numpy(matrix.toarray()).to(device)

                def apply(v):
                    return dense @ v

            else:
                cpu_matmul = matrix.__matmul__

                def apply(v):
                    return torch.from_numpy(cpu_matmul(v.numpy()))

        else:
            hermiticity = _check_matrix_free(h, assume_hermitian, execution, device=device)
            chunk = _budgeted_chunk(h, budget, vector_bytes, chunk, min(d, k + 2))
            available = budget - vector_bytes - _bytes_per_row(h, min(d, k + 2))
            apply = _matrix_free(
                h,
                chunk,
                device=device,
                index_budget=available,
                execution=execution,
                shard=shard,
            )

        if (
            compiled
            and h._definition is not None
            and h._plan.row_capacity == 0
            and representation != "dense"
        ):
            e = torch.full((k,), np.real(h._plan.constant), dtype=torch.float64, device=device)
            start, stop = (0, d) if shard is None else (shard.rows.start, shard.rows.stop)
            u = torch.zeros((stop - start, k), dtype=dtype, device=device)
            if start < min(stop, k):
                columns = torch.arange(start, min(stop, k), device=device)
                u[columns - start, columns] = 1
            solver = "analytic scalar operator"
        elif representation == "dense":
            e, u = torch.linalg.eigh(dense)
            e, u, solver = e[:k], u[:, :k], "torch.linalg.eigh"
        elif not on_cpu:
            e, u, iterations, matvecs, restarts = solve_block(
                apply,
                d,
                k,
                dtype=dtype,
                device=device,
                tol=tol,
                maxiter=maxiter,
                seed=seed,
                subspace=subspace,
                cholesky=(nvidia_tuning or shard is not None) and d >= 512,
                shard=shard,
            )
            solver = "PyTorch restarted block Rayleigh–Ritz"
        else:

            def numpy_apply(v):
                shape = v.shape
                x = torch.from_numpy(np.ascontiguousarray(v).reshape(d, -1))
                return apply(x).numpy().reshape(shape)

            e, u, matvecs, complete = _arpack(
                cpu_matmul or numpy_apply, d, k, _numpy_dtype(h), tol, maxiter, seed, ncv
            )
            e, u = torch.from_numpy(e), torch.from_numpy(u)
            solver = "scipy.sparse.linalg.eigsh"

    if len(e) and on_cpu:
        v, energies = u.numpy(), e.numpy()
        images = cpu_matmul(v) if cpu_matmul else apply(u).numpy()
        av = np.linalg.norm(images - v * energies, axis=0)
        absolute = torch.from_numpy(av)
        relative = torch.from_numpy(av / np.maximum(1, np.abs(energies)))
        orthogonality = float(np.linalg.norm(v.conj().T @ v - np.eye(len(e)), ord=2))
    elif len(e):
        errors = apply(u) - u * e
        absolute = errors.norm(dim=0) if shard is None else shard.norms(errors)
        relative = absolute / e.abs().clamp_min(1)
        gram = (u.mH @ u if shard is None else shard.gram(u, u)) - torch.eye(
            len(e), dtype=dtype, device=device
        )
        orthogonality = float(torch.linalg.matrix_norm(gram, ord=2))
    else:
        relative, absolute = e.clone(), e.clone()
        orthogonality = 0.0
    converged = complete and len(e) == k and bool((relative <= tol).all()) and orthogonality <= 1e-9
    result = Eigenpairs(
        e,
        u,
        relative,
        absolute,
        orthogonality,
        converged,
        representation,
        solver,
        dtype,
        device,
        reason,
        hermiticity,
        iterations,
        matvecs,
        restarts,
        None if shard is None else shard.rows,
        None if shard is None else d,
    )
    if not converged:
        raise ConvergenceError(
            f"{solver}: D={d}, k={k}, retained {len(e)} Ritz pairs; "
            f"relative residuals={relative.tolist()}, orthogonality={orthogonality:.3g}",
            result,
        )
    return result


__all__ = ["ConvergenceError", "Eigenpairs", "diagonalize"]
