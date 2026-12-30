"""Tiled spin-factor multiplication and determinant sum on occupied spatial rows."""

from functools import partial
from math import ceil

import torch

from nqs_torch._backend import nvidia_arch
from nqs_torch._dispatch import spatial_tile_rows, use_nvidia_triton, use_triton_cofactors

from ._determinant import _cofactors, accumulate_polar, accumulate_terms, finish_sum, signed_log


def grouped_spin_inference(device, dtype, execution):
    return (
        execution == "auto"
        and dtype == torch.float64
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and not torch._C._are_functorch_transforms_active()
        and nvidia_arch(device) in {(7, 0), (8, 9)}
    )


def _grouped_matrix_bytes(order):
    return 64 * max(1, order**2) + 128


def grouped_spin_capacity(order, budget, gathered_bytes):
    return max(0, budget - gathered_bytes) // _grouped_matrix_bytes(order)


def grouped_spin_row_tile(batch, row_tile, terms, orbital_sets, order, budget, *, align=True):
    """Reduce LU launches within the same matrix capacity and row limit."""
    if batch == 0 or orbital_sets < 2:
        return row_tile
    gathered_row = 8 * orbital_sets * order**2
    term_tile_row = terms * _grouped_matrix_bytes(order)
    max_rows = budget // (gathered_row + term_tile_row)
    if max_rows == 0:
        raise MemoryError(
            "the determinant workspace cannot hold the gathered orbitals and one term tile"
        )
    row_tile = min(row_tile, max_rows)
    if not align:
        return row_tile
    rows = min(batch, row_tile)

    def sets_at(rows):
        return (budget // rows - gathered_row) // term_tile_row

    groups = sets_at(rows)
    if groups < 2 or groups >= orbital_sets:
        return row_tile
    wider_group = ceil(orbital_sets / (ceil(orbital_sets / groups) - 1))
    candidate = budget // (gathered_row + term_tile_row * wider_group)
    if candidate == 0 or ceil(batch / candidate) > ceil(batch / rows):
        return row_tile

    def launches(tile):
        full, tail = divmod(batch, tile)
        full_count = ceil(orbital_sets / sets_at(tile))
        tail_count = ceil(orbital_sets / sets_at(tail)) if tail else 0
        return full * full_count + tail_count

    return candidate if launches(candidate) < launches(rows) else row_tile


def _spin_values(spins, factors):
    if factors.ndim == 4:
        return factors.transpose(0, 1)
    terms = torch.arange(len(factors), device=spins.device)
    return factors[terms[None, :, None], spins[:, None, :]]


def _tiles(spatial, spins, factors, weights, chunk):
    # The gathered spatial rows [B,N,N] are shared by every term. Advanced
    # indexing yields only the occupied spin factors [B,R_chunk,N,N].
    for group, coefficients in zip(factors.split(chunk), weights.split(chunk), strict=True):
        spin_values = _spin_values(spins, group)
        yield spatial[:, None] * spin_values, spin_values, coefficients


def _grouped_derivative(ctx):
    """Contract all spin terms in a single bounded real cofactor batch."""
    spatial, spins, factors, weights, scale = ctx.saved_tensors
    bits = _spin_values(spins, factors)
    matrix = spatial[:, :, None] * bits[:, None]
    cofactor = ctx.cofactors(matrix, weights.expand(matrix.shape[:3]), scale[:, None])
    return (cofactor * bits[:, None]).sum(2)


# PyTorch supplies one tangent or gradient per actual forward argument at runtime.
class _SpinSum(torch.autograd.Function):
    """Retain shared operands, recomputing one (orbital-set, term) tile at a time for VJP/JVP."""

    generate_vmap_rule = True

    @staticmethod
    def forward(
        spatial,
        spins,
        factors,
        weights,
        log_scale,
        chunk,
        execution,
        real_projection,
        accelerator,
        grouped,
    ):
        has_sets = spatial.ndim == 4
        peak = spatial.real.new_full((len(spatial), 1), -torch.inf)
        total = spatial.new_zeros(
            len(spatial), dtype=torch.promote_types(factors.dtype, spatial.dtype)
        )
        if grouped:
            # Batch the independent factorizations, retaining set-by-set cancellation order.
            bits = _spin_values(spins, factors)
            signs, logs = torch.linalg.slogdet(spatial[:, :, None] * bits[:, None])
            for sign, logabs in zip(signs.unbind(1), logs.unbind(1), strict=True):
                total, peak = accumulate_polar(total, peak, sign, logabs, weights)
        elif has_sets:
            for d in range(spatial.shape[1]):
                for matrix, _, coefficients in _tiles(
                    spatial[:, d], spins, factors, weights, chunk
                ):
                    total, peak = accumulate_terms(total, peak, matrix, coefficients, execution)
        else:
            for matrix, _, coefficients in _tiles(spatial, spins, factors, weights, chunk):
                total, peak = accumulate_terms(total, peak, matrix, coefficients, execution)
        if real_projection:
            total = total.real
        return finish_sum(total, peak, log_scale)

    @staticmethod
    def setup_context(ctx, inputs, output):
        (
            spatial,
            spins,
            factors,
            weights,
            log_scale,
            chunk,
            _,
            real_projection,
            accelerator,
            grouped,
        ) = inputs
        _, peak = output
        ctx.mark_non_differentiable(peak)
        scale = peak if log_scale is None else log_scale.reshape(-1, 1)
        ctx.save_for_backward(spatial, spins, factors, weights, scale)
        ctx.save_for_forward(spatial, spins, factors, weights, scale)
        ctx.chunk = chunk
        ctx.grouped = grouped
        ctx.real_projection = real_projection
        ctx.cofactors = (
            _cofactors if accelerator is None else partial(_cofactors, accelerator=accelerator)
        )

    @staticmethod
    def backward(ctx, grad, _grad_peak):  # pyright: ignore[reportIncompatibleMethodOverride]
        spatial, spins, factors, weights, scale = ctx.saved_tensors
        if ctx.grouped and not torch.is_grad_enabled():
            result = grad[:, None, None, None] * _grouped_derivative(ctx)
        elif spatial.ndim == 4:
            slices = []
            for d in range(spatial.shape[1]):
                acc = torch.zeros_like(spatial[:, d])
                for matrix, spin_values, w in _tiles(
                    spatial[:, d], spins, factors, weights, ctx.chunk
                ):
                    cofactor = ctx.cofactors(matrix, w.expand(matrix.shape[:2]), scale)
                    contribution = grad[:, None, None] * (cofactor * spin_values).sum(1).conj()
                    acc = acc + (contribution if spatial.is_complex() else contribution.real)
                slices.append(acc)
            result = torch.stack(slices, dim=1)
        else:
            result = torch.zeros_like(spatial)
            for matrix, spin_values, w in _tiles(spatial, spins, factors, weights, ctx.chunk):
                cofactor = ctx.cofactors(matrix, w.expand(matrix.shape[:2]), scale)
                contribution = grad[:, None, None] * (cofactor * spin_values).sum(1).conj()
                result = result + (contribution if spatial.is_complex() else contribution.real)
        return result, None, None, None, None, None, None, None, None, None

    @staticmethod
    def jvp(ctx, tangent, *_):  # pyright: ignore[reportIncompatibleMethodOverride]
        spatial, spins, factors, weights, scale = ctx.saved_tensors
        result = spatial.new_zeros(len(spatial))
        if ctx.grouped and not spatial.requires_grad:
            # Match the ungrouped sum order across orbital sets.
            for term in (_grouped_derivative(ctx) * tangent).sum((-1, -2)).unbind(1):
                result = result + term
        elif spatial.ndim == 4:
            for d in range(spatial.shape[1]):
                for matrix, spin_values, w in _tiles(
                    spatial[:, d], spins, factors, weights, ctx.chunk
                ):
                    cofactor = ctx.cofactors(matrix, w.expand(matrix.shape[:2]), scale)
                    result = result + ((cofactor * spin_values).sum(1) * tangent[:, d]).sum(
                        dim=(-1, -2)
                    )
        else:
            for matrix, spin_values, w in _tiles(spatial, spins, factors, weights, ctx.chunk):
                cofactor = ctx.cofactors(matrix, w.expand(matrix.shape[:2]), scale)
                result = result + ((cofactor * spin_values).sum(1) * tangent).sum(dim=(-1, -2))
        return (result.real if ctx.real_projection else result), None


def _weighted_sum(signs, logs, weights, phase, scale):
    """Fuse a complete LU result only when it needs a single real reduction."""
    n, width = signs.shape
    if (
        not 2 <= width <= 32
        or not n
        or torch.is_grad_enabled()
        or torch.are_deterministic_algorithms_enabled()
        or not use_nvidia_triton(signs.device)
        or weights.dtype != torch.float64
        or weights.is_neg()
        or weights.device != signs.device
        or weights.ndim != 1
        or (
            phase is not None
            and (phase.is_neg() or phase.shape != (n,) or phase.device != signs.device)
        )
        or (
            scale is not None
            and (
                not isinstance(scale, torch.Tensor)
                or scale.is_neg()
                or scale.device != signs.device
                or scale.dtype != torch.float64
                or scale.shape not in ((), (n,))
            )
        )
    ):
        return None
    from nqs_torch._kernels.triton.models.spin_product import weighted_sum

    return weighted_sum(signs, logs, weights, phase, scale)


def indexed_spin_slater(
    spatial, modes, source, factors, weights, scale, phase, budget, *, real_projection=False
):
    """Fuse a complete inference tile with its occupied-row gather."""
    _, sets, _, n = spatial.shape
    matrices = len(modes) * sets * len(factors)
    complex_plan = factors.dtype == torch.complex128
    if complex_plan:
        if not real_projection or nvidia_arch(spatial.device) != (8, 9) or factors.is_conj():
            return None
    elif factors.dtype != torch.float64 or (n > 11 and (source is None or sets == 1)):
        return None
    if source is None:
        # Static sampler tiles have one orbital batch per row, including in CUDA graphs.
        if not 64 <= len(modes) == len(spatial):
            return None
        budget -= len(modes) * 8
    if (
        not 2 <= n <= 16
        or (n < 8 and (complex_plan or nvidia_arch(spatial.device) != (8, 9)))
        # On Ada the indexed kernel also avoids a separate LU reduction for short tails.
        or (sets == 1 and matrices < 12288 and nvidia_arch(spatial.device) != (8, 9))
        or spatial_tile_rows(spatial.device) is None
        or spatial.dtype != torch.float64
        or factors.dtype != weights.dtype
        or torch.autograd.forward_ad._current_level >= 0
        or matrices > (2**31 - 1) // 16
        # LU lives in registers. Reserve polar intermediates and a contiguous spin plan.
        or (256 if complex_plan else 128) * matrices + factors.nbytes > budget
        or not spatial.is_contiguous()
        or (source is not None and (not source.is_contiguous() or source.is_neg()))
        or not modes.is_contiguous()
        or spatial.requires_grad
        or factors.requires_grad
        or any(t.is_neg() for t in (modes, spatial, factors))
    ):
        return None
    from nqs_torch._native import native_operator

    name = "indexed_complex_slogdet" if complex_plan else "indexed_spin_slogdet"
    op = native_operator(spatial.device, name)
    if op is None:
        return None
    # Preserve set-by-set cancellation before the real Fourier projection.
    group = 1 if complex_plan else sets
    if torch.are_deterministic_algorithms_enabled():
        # Ada's gathered LU rounds differently from the indexed warp solver.
        if nvidia_arch(spatial.device) == (8, 9):
            return None
        # Match the reduction order of the gathered orbital-set tiles.
        gathered = 8 * len(modes) * sets * n**2
        group = grouped_spin_capacity(n, budget, gathered) // max(1, len(modes) * len(factors))
        if group < 2:
            return None
    if source is None:
        source = torch.arange(len(modes), device=modes.device)
    signs, logs = op(spatial, modes, factors.contiguous(), source)
    combined = _weighted_sum(signs, logs, weights, phase, scale)
    if combined is not None:
        return combined
    width = min(group, sets) * len(factors)
    total = signs.new_zeros(len(modes))
    peak = spatial.new_full((len(modes), 1), -torch.inf)
    for part, logabs in zip(signs.split(width, 1), logs.split(width, 1), strict=True):
        total, peak = accumulate_polar(
            total, peak, part, logabs, weights.repeat(part.size(1) // len(weights))
        )
    value, peak = finish_sum(total.real, peak, scale)
    if phase is not None:
        value = value * phase
    return signed_log(value, peak[:, 0]) if scale is None else value


def spin_slater(
    spatial,
    spins,
    factors,
    weights,
    log_scale,
    chunk,
    execution,
    real_projection,
    basis_phase,
    matrix_capacity,
):
    """Evaluate on gathered rows; factors [R,2,N] and weights [R] are fixed."""
    dtype = torch.promote_types(factors.dtype, weights.dtype)
    factors, weights = factors.to(dtype), weights.to(dtype)
    scale = (
        None
        if log_scale is None
        else torch.as_tensor(log_scale, device=spatial.device, dtype=spatial.real.dtype).detach()
    )
    accelerator = None
    if torch.is_grad_enabled() and use_triton_cofactors(spatial, factors, execution):
        from nqs_torch._kernels.triton.models.cofactors import cofactors, complex_cofactors

        accelerator = complex_cofactors if dtype == torch.complex128 else cofactors
    if torch.is_grad_enabled() or torch._C._are_functorch_transforms_active():
        execution = "torch"
    matrices_per_set = len(spatial) * min(len(weights), chunk)
    group_sets = matrix_capacity // max(1, matrices_per_set)
    single = spatial.ndim == 3
    # Large complex spin tiles saturate batched PyTorch LU on Volta.
    if (
        execution == "auto"
        and dtype == torch.complex128
        and matrices_per_set >= 16384
        and 8 <= spatial.shape[-1] <= 16
        and not torch.compiler.is_compiling()
        and nvidia_arch(spatial.device) == (7, 0)
    ):
        execution = "torch"
    complex_group = (
        dtype == torch.complex128
        and not single
        and 8 <= spatial.shape[-1] <= 16
        and nvidia_arch(spatial.device) == (7, 0)
        and torch.autograd.forward_ad._current_level < 0
    )
    eligible = (
        matrices_per_set > 0
        and group_sets >= (1 if single else 2)
        and (spatial.dtype == factors.dtype or complex_group)
        and grouped_spin_inference(spatial.device, spatial.dtype, execution)
    )
    reuse_lu = (
        eligible
        and not complex_group
        and 8 <= spatial.shape[-1] <= 16
        and nvidia_arch(spatial.device) == ((7, 0) if single else (8, 9))
        and torch.autograd.forward_ad._current_level < 0
    )
    if eligible and (not single or (reuse_lu and matrices_per_set > 4096)):
        # A single orbital set can use the same disposable LU tile on Volta.
        if single:
            spatial = spatial[:, None]
        peak = spatial.new_full((len(spatial), 1), -torch.inf)
        total = spatial.new_zeros(len(spatial), dtype=dtype)
        fuse_spin = reuse_lu and use_nvidia_triton(spatial.device, execution)
        fused_polar = None
        if (
            not complex_group
            and nvidia_arch(spatial.device) == (7, 0)
            and 8 <= spatial.shape[-1] <= 16
            and torch.autograd.forward_ad._current_level < 0
            and (not single or matrices_per_set >= 16384)
            and matrices_per_set * min(group_sets, spatial.shape[1]) <= (2**31 - 1) // 16
            and spins.dtype == torch.int64
            and not spatial.is_neg()
            and not factors.is_neg()
            and not spins.is_neg()
            and not spatial.requires_grad
            and not factors.requires_grad
        ):
            from nqs_torch._native import native_operator

            fused_polar = native_operator(spatial.device, "spin_slogdet")
        for orbitals in spatial.split(group_sets, dim=1):
            sets = orbitals.shape[1]
            for group, w in zip(factors.split(chunk), weights.split(chunk), strict=True):
                large = len(orbitals) * sets * len(group) > 4096
                if fused_polar is not None and (not single or large):
                    # Preserve sample, orbital set and spin term order on reduction.
                    bits = spins[:, None].expand(-1, sets, -1).reshape(-1, spins.shape[1])
                    signs, logs = fused_polar(
                        orbitals.flatten(0, 1).contiguous(), bits.contiguous(), group.contiguous()
                    )
                    signs, logs = signs.view(len(spins), -1), logs.view(len(spins), -1)
                    if sets == spatial.shape[1] and len(group) == len(weights):
                        combined = _weighted_sum(signs, logs, weights, basis_phase, scale)
                        if combined is not None:
                            return combined
                    total, peak = accumulate_polar(
                        total,
                        peak,
                        signs,
                        logs,
                        w.repeat(sets),
                    )
                    continue
                if fuse_spin and large:
                    from nqs_torch._kernels.triton.models.spin_product import spin_product

                    matrices = spin_product(orbitals, spins, group)
                else:
                    ids = torch.arange(len(group), device=spins.device)
                    spin = group[ids[None, :, None], spins[:, None, :]]
                    matrices = (orbitals[:, :, None] * spin[:, None]).flatten(1, 2)
                    del spin
                total, peak = accumulate_terms(
                    total,
                    peak,
                    matrices,
                    w.repeat(sets),
                    execution,
                    overwrite=reuse_lu and large and matrices.is_contiguous(),
                )
                del matrices
        value, peak = finish_sum(total.real if real_projection else total, peak, scale)
    else:
        grouped = (
            accelerator is not None
            and not single
            and 2 <= spatial.shape[1] <= group_sets
            and len(weights) <= chunk
            and spatial.dtype == factors.dtype == torch.float64
            and spatial.shape[-1] <= 16
            and nvidia_arch(spatial.device) in {(7, 0), (8, 9)}
            and not torch.are_deterministic_algorithms_enabled()
            and not torch._C._are_functorch_transforms_active()
        )
        if grouped and len(factors) <= spatial.shape[1]:
            # Use the second half of the reserved complex row storage for real
            # occupied factors. Term-major views preserve chunking for higher derivatives.
            factors = _spin_values(spins, factors).transpose(0, 1)
        value, peak = _SpinSum.apply(
            spatial,
            spins,
            factors,
            weights,
            scale,
            chunk,
            execution,
            real_projection,
            accelerator,
            grouped,
        )
    if basis_phase is not None:
        value = value * basis_phase
        if log_scale is None and (
            torch.is_grad_enabled() or torch._C._are_functorch_transforms_active()
        ):
            # Keep log(0) off the derivative path for structurally absent rows.
            missing = basis_phase == 0
            value = value.masked_fill(missing, 1)
            peak = peak.masked_fill(missing[:, None], -torch.inf)
    return signed_log(value, peak[:, 0]) if log_scale is None else value
