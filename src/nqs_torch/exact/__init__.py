"""Lowest Hermitian eigenpairs of a finite-sector Hamiltonian."""

from dataclasses import dataclass
from math import isfinite
from operator import index
from typing import Callable, Literal, Protocol

import numpy as np
import torch
from scipy.sparse.linalg import ArpackError, ArpackNoConvergence, LinearOperator, eigsh

from nqs_torch._backend import available_memory, resolve_device
from nqs_torch._dispatch import prefer_binary_matvec, use_nvidia_csr, validate_execution
from nqs_torch.hamiltonian._providers import _RowOperator
from nqs_torch.hamiltonian._sector_rows import SectorRows
from nqs_torch.hilbert import Space
from nqs_torch.memory import MemoryPolicy

from ._binary import lower_binary
from ._block import solve_block
from ._operator import (
    DEFAULT_BUDGET,
    _assemble_csr,
    _budgeted_chunk,
    _bytes_per_row,
    _csr_budget,
    _device_csr_mm,
    _matrix_free,
    _numpy_dtype,
    _sector_csr,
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

    def __init__(self, message: str, result: Eigenpairs) -> None:
        super().__init__(message)
        self.result = result


class _ArpackOperator(LinearOperator):
    """ARPACK supplies contiguous D-vectors. Avoid revalidating their shape on each iteration."""

    def __init__(self, dimension, dtype, apply):
        super().__init__(dtype, (dimension, dimension))
        self._apply = apply

    def _matvec(self, x):
        return self._apply(x)

    def matvec(self, x):
        return self._apply(x)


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
        # SciPy's runtime accepts a float tolerance.
        options = dict(k=nroots, which="SA", tol=tol * 0.05, maxiter=maxiter, v0=v0, ncv=ncv)

        def run(op):
            result = eigsh(op, **options)  # pyright: ignore[reportArgumentType]
            assert isinstance(result, tuple)
            return result

        op = _ArpackOperator(d, dtype, matvec)
        try:
            return run(op)
        except ArpackError as error:
            if "ARPACK error -9:" not in str(error):
                raise
            # ARPACK can reject a start in the null space, including an operator
            # whose zero is only exposed after different symbolic terms cancel.
            shifted = _ArpackOperator(d, dtype, lambda x: matvec(x) + x)
            try:
                e, u = run(shifted)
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
    matrix = _sector_csr(h, chunk, budget, execution)
    if h.hermitian:
        return matrix, "compiled adjoint pairing"
    if assume:
        return matrix, "user declaration"
    difference = matrix - matrix.getH()
    if np.max(np.abs(difference.data), initial=0) > 1e-12:
        raise ValueError("Hamiltonian is not Hermitian: H differs from H†")
    return matrix, "full sector sparse comparison (1e-12 absolute)"


def _check_matrix_free(h, assume):
    if h.hermitian:
        return "compiled adjoint pairing"
    if assume:
        return "user declaration"
    work = h.index.dimension * max(1, h.capacity) ** 2 * len(h.space.dims)
    # shortcut: stream all reverse entries for small cases; larger unpaired expressions need a declaration.
    if work > 2_000_000:
        raise ValueError(
            "matrix-free cannot prove Hermiticity by compiled adjoint pairing; "
            "use CSR to check the full sector or declare assume_hermitian=True"
        )
    for x in h.index.iter_chunks(chunk_size=32):
        for bra in map(tuple, x.tolist()):
            for ket, value in h.entries(bra).items():
                reverse = h.entries(ket).get(bra, 0)
                if abs(value - np.conj(reverse)) > 1e-12:
                    raise ValueError(f"Hamiltonian is not Hermitian at {bra}, {ket}")
    return "streamed full-sector reverse-entry comparison (1e-12 absolute)"


class _SectorOperator(_RowOperator, Protocol):
    """Common metadata for operators with native rows or registered adapters."""

    @property
    def space(self) -> Space: ...


def diagonalize(
    h: _SectorOperator,
    *,
    k: int = 1,
    tol: float = 1e-10,
    maxiter: int | None = None,
    which: str = "SA",
    device: torch.device | str = "cpu",
    representation: str = "auto",
    memory_budget_bytes: int | Literal["auto"] = DEFAULT_BUDGET,
    seed: int = 0,
    chunk_size: int = 4096,
    dense_max_dimension: int = 256,
    assume_hermitian: bool = False,
    execution: str = "auto",
    process_group: torch.distributed.ProcessGroup | None = None,
) -> Eigenpairs:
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
    k = index(k)
    d = h.space.index.dimension
    h.space.index.require_int64()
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
    if memory_budget_bytes == "auto":
        budget = MemoryPolicy()._limit(device, 0) if device.type == "cuda" else DEFAULT_BUDGET
    else:
        budget = available_memory(device, index(memory_budget_bytes))
    prefer_binary = representation == "auto" and prefer_binary_matvec(
        device, execution, dtype, d, k
    )
    if shard is not None:
        budget, prefer_binary = shard.agree_resources(min(budget, 2**63 - 1), prefer_binary, device)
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
    source = h
    row_device = device if representation == "matrix_free" or d == 1 else torch.device("cpu")
    h = SectorRows(source, row_device, execution)
    csr_bytes = _csr_budget(h, None if shard is None else shard.padded_rows)
    csr_copies = 1 if on_cpu else 2
    if not h.hermitian and not assume_hermitian:
        csr_copies = max(csr_copies, 4)
    reason = "explicit user selection"
    binary = None
    if prefer_binary and not h.space.axes:
        binary = lower_binary(h, _numpy_dtype(h), 0)
        if binary is not None:
            representation = "matrix_free"
            reason = "direct binary addressing avoids CSR storage and column-index loads"
    if representation == "auto" and device.type not in ("cpu", "cuda"):
        representation = "matrix_free"
        reason = f"portable matrix-free path on {device.type}"
    if representation == "auto":
        try:
            _budgeted_chunk(h, budget, vector_bytes + csr_copies * csr_bytes, chunk_size, k)
        except MemoryError:
            representation = "matrix_free"
            reason = "CSR upper bound exceeds remaining budget after Krylov vectors"
        else:
            representation = "csr"
            reason = (
                "CSR upper bound fits budget and avoids regenerating rows on repeated multiplies"
            )
    if representation == "matrix_free" and row_device != device and binary is None:
        h = SectorRows(source, device, execution)
    has_csr = d != 1 and representation in {"csr", "dense"}
    chunk = _budgeted_chunk(
        h, budget, vector_bytes + (csr_copies * csr_bytes if has_csr else 0), chunk_size, k
    )
    iterations, matvecs, restarts, complete = None, 0, 0, True
    cpu_matmul = None
    if d == 1:
        x = next(h.index.iter_chunks(1, device))
        diagonal = h.evaluate(x).diagonal
        if diagonal.is_complex() and abs(diagonal.imag.item()) > 1e-12:
            raise ValueError("D=1 Hamiltonian has a nonreal diagonal")
        e = diagonal.real
        u = torch.ones((1, 1), dtype=dtype, device=device)
        if shard is not None:
            u = u[shard.rows]

        def apply_scalar(v):
            return diagonal[:, None] * v

        apply: Callable = apply_scalar
        solver, hermiticity = "analytic D=1", "scalar check"
        representation, reason = "analytic", "one-dimensional sector"
    else:
        dense = None
        if has_csr:
            if shard is None:
                matrix, hermiticity = _checked_csr(h, chunk, budget, assume_hermitian, execution)
            else:
                hermiticity = _check_matrix_free(h, assume_hermitian)
                available = (
                    budget - vector_bytes - csr_copies * csr_bytes - chunk * _bytes_per_row(h)
                )
                matrix = _assemble_csr(
                    h, chunk, shard.rows.start, shard.rows.stop, available, execution=execution
                )
            if not on_cpu and representation != "dense":
                sparse = torch.sparse_csr_tensor(
                    torch.from_numpy(matrix.indptr).to(device),
                    torch.from_numpy(matrix.indices).to(device),
                    torch.from_numpy(matrix.data).to(device),
                    size=matrix.shape,
                    device=device,
                    check_invariants=False,
                )

                def apply_csr(v):
                    if shard is not None:
                        v = shard.gather(v)
                    if not sparse.shape[0]:
                        return v[:0]
                    return _device_csr_mm(sparse, v, tune=nvidia_tuning)

                apply = apply_csr
            elif representation == "dense":
                dense = torch.from_numpy(matrix.toarray()).to(device)

                def apply_dense(v):
                    return dense @ v

                apply = apply_dense
            else:
                cpu_matmul = matrix.__matmul__

                def apply_cpu(v):
                    return torch.from_numpy(cpu_matmul(v.numpy()))

                apply = apply_cpu
        else:
            hermiticity = _check_matrix_free(h, assume_hermitian)
            chunk = _budgeted_chunk(h, budget, vector_bytes, chunk, min(d, k + 2))
            available = budget - vector_bytes - _bytes_per_row(h, min(d, k + 2))
            apply = _matrix_free(
                h,
                chunk,
                device=device,
                index_budget=available,
                binary=binary,
                execution=execution,
                shard=shard,
            )

        if h.constant is not None and h.capacity == 0 and representation != "dense":
            e = torch.full((k,), np.real(h.constant), dtype=torch.float64, device=device)
            start, stop = (0, d) if shard is None else (shard.rows.start, shard.rows.stop)
            u = torch.zeros((stop - start, k), dtype=dtype, device=device)
            if start < min(stop, k):
                columns = torch.arange(start, min(stop, k), device=device)
                u[columns - start, columns] = 1
            solver = "analytic scalar operator"
        elif representation == "dense":
            assert dense is not None
            e, u = torch.linalg.eigh(dense)
            e, u, solver = e[:k], u[:, :k], "torch.linalg.eigh"
        elif not on_cpu:
            solution = solve_block(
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
            assert solution is not None
            e, u, iterations, matvecs, restarts = solution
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
