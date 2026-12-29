"""Sample-space MinSR from row-wise factored log derivatives."""

import torch
import torch.distributed as dist

from nqs_torch._dispatch import (
    use_gram_reductions,
    use_replicated_factors,
    use_root_gram,
    use_sharded_ntk,
    use_triton_gram_center,
)
from nqs_torch._precision.failure import (
    NumericalSolverError,
    before_collective,
    optional_collective,
)
from nqs_torch._wavefunction_factors import _factor_adjoint, _parameter_layout
from nqs_torch.gradient._log_derivatives import flatten
from nqs_torch.memory import _inference_workspace

from ._factor_gram import build_factor_gram, plan_factors
from ._gram import GramLayout
from ._gram_solve import solve_repeated_gram
from ._qgt import diagonal_shift, relative_shift
from .solver import SolveResult, positive_definite, relative_residual


def _factor_project(blocks, vector):
    """Apply the realified Jacobian without recomputing a model forward."""
    projected = blocks[0][1].new_zeros(blocks[0][1].shape[:2])
    for activations, delta, weight, biases in blocks:
        if weight is None:
            tangent = vector.new_zeros((len(delta), delta.shape[-1]))
        else:
            matrix = vector[weight].view(delta.shape[-1], activations.shape[-1])
            tangent = activations @ matrix.T
        for bias in biases:
            tangent.add_(vector[bias])
        projected.add_((delta * tangent[:, None, :]).sum(dim=-1))
    return projected


def _center_gram(gram, weights, components):
    n = len(weights)
    blocks = gram.view(n, components, n, components).permute(1, 3, 0, 2)
    projection = blocks @ weights
    mean = projection @ weights
    root_w = weights.sqrt()
    if use_triton_gram_center(gram, weights, components):
        from nqs_torch._kernels.triton.linalg.gram import center_gram_

        center_gram_(gram, projection, mean, root_w)
    else:
        blocks.sub_(projection[..., :, None]).sub_(projection.transpose(0, 1)[..., None, :])
        blocks.add_(mean[..., None, None])
        blocks.mul_(root_w[:, None]).mul_(root_w[None, :])


def _sample_coefficients(
    gram, weights, rhs, shift, components, parallel, *, replica=None, compact=False
):
    """Center the global Gram, then solve on the ranks that own it."""

    def solve():
        _center_gram(gram, weights, components)
        gram.diagonal().add_(shift)
        with torch.profiler.record_function("vmc::sample_space_solve"):
            return positive_definite(gram, rhs)

    if replica is not None:
        before_collective(_center_gram, gram, weights, components)
        if compact and replica.solver != "refine32":
            with torch.profiler.record_function("vmc::repeated_gram"):
                result, _ = optional_collective(
                    solve_repeated_gram, parallel, gram.device, gram, rhs, shift, replica.tolerance
                )
            if result is not None:
                return result, 1
        return replica._solve_replicated(gram, rhs, shift, parallel)
    group = parallel.group
    if not use_root_gram(gram, group):
        parallel.sum_(gram)
        return before_collective(solve), 1

    root = dist.get_global_rank(group, 0)
    with torch.profiler.record_function("vmc::communication"):
        dist.reduce(gram, dst=root, group=group)
    # Broadcast the failure flag with the coefficients so peers cannot wait on a failed solve.
    packet = rhs.new_empty(len(rhs) + 1)
    error = None
    if parallel.rank == 0:
        try:
            packet[:-1].copy_(solve())
            packet[-1] = 0
        except RuntimeError as exc:
            error = exc
            packet.zero_()
            packet[-1] = 1 if isinstance(exc, NumericalSolverError) else 2
    with torch.profiler.record_function("vmc::communication"):
        dist.broadcast(packet, src=root, group=group)
    status = packet[-1].item()
    if status == 1:
        raise NumericalSolverError("MinSR Gram factorization failed on group rank zero") from error
    if status == 2:
        raise RuntimeError("MinSR Gram factorization failed on group rank zero") from error
    return packet[:-1], 1


def factor_metadata(x, budget, operand_bytes):
    """Agree on the exchange path and smallest workspace in the existing handshake."""
    return (
        len(x),
        operand_bytes,
        budget,
        use_sharded_ntk(x.device),
        use_replicated_factors(x.device),
        use_gram_reductions(x.device),
    )


def _targets(estimate, target, components, parallel, euclidean):
    """Realify the force cotangent and the square-root-weighted sample RHS."""
    weights = estimate.weights
    root = weights.sqrt()
    if target is None:
        centered = 2 * estimate.centered_values
        euclidean = False
    else:
        target = target.to(torch.complex128 if target.is_complex() else torch.float64)
        if euclidean:
            # Project away the constant mode without dividing by zero-mass rows.
            centered = target - root * parallel.sum_((root * target).sum())
        else:
            centered = target - parallel.sum_((weights * target).sum())
    values = (
        torch.view_as_real(centered.to(torch.complex128))
        if components == 2
        else centered.real[:, None]
    )
    if euclidean:
        return values, root[:, None] * values
    return root[:, None] * values, weights[:, None] * values


def factored_minsr(
    derivatives,
    layout,
    metadata,
    estimate,
    gradient,
    shift,
    parallel,
    *,
    policy,
    target=None,
    euclidean=False,
):
    """Solve on global samples while communicating factor columns instead of Jacobian rows.

    Factors (A,D) encode weight derivatives D[b] ⊗ A[b]. Their Gram is the
    elementwise product of two feature Grams. Bias and base-orbital blocks add
    D Dᵀ once per associated parameter vector.
    """
    shift = diagonal_shift(shift)
    widths, components = layout.widths, layout.components
    parameter_layout = (
        _parameter_layout(derivatives.model.parameters(), layout.parameters, widths)
        if derivatives.parameters[0].dtype == torch.float64
        else None
    )
    if gradient is None and parameter_layout is None:
        return None
    x = estimate.samples.configurations
    root_solve = policy._replicated_cholesky and policy.damping_mode == "absolute"
    plan = plan_factors(
        policy,
        parallel,
        metadata,
        widths,
        components,
        derivatives.n_parameters,
        x.device,
        root_solve=root_solve,
        packable=parameter_layout is not None,
    )
    if plan is None:
        return None
    counts, gram_layout = plan.counts, plan.layout
    n = sum(counts)
    # Gram storage is not live yet. Reserve the affine buffers before lending scratch.
    with (
        torch.profiler.record_function("vmc::log_derivative_factors"),
        _inference_workspace(plan.workspace),
    ):
        factors, _ = optional_collective(
            derivatives.factors,
            parallel,
            x.device,
            layout,
            retain_products=parameter_layout is None,
        )
    if factors is None:
        return None

    rhs, force_cotangent = _targets(estimate, target, components, parallel, euclidean)
    local_rows = before_collective(torch.cat, (estimate.weights[:, None], rhs), dim=1)
    with torch.profiler.record_function("vmc::kernel_gram"):
        gram, sample_data = build_factor_gram(plan, factors, local_rows)
    weights = sample_data[:, 0].contiguous()
    epsilon = sample_data[:, 1:].flatten().contiguous()
    mass = None
    if parameter_layout is None:

        def adjoint(local):
            target = torch.view_as_complex(local.contiguous()) if components == 2 else local[:, 0]
            return parallel.sum_(flatten(before_collective(derivatives.adjoint, target)))

        def metric(vector):
            projection = before_collective(derivatives.jvp, vector)
            if components == 1:
                projection = projection.real
            mean = parallel.sum_((estimate.weights * projection).sum())
            centered = estimate.weights * (projection - mean)
            return (
                parallel.sum_(flatten(before_collective(derivatives.adjoint, centered)))
                + shift * vector
            )

    else:
        layout = [
            (activations, delta.reshape(len(x), components, delta.shape[-1]), weight, biases)
            for (activations, delta, _), (weight, biases) in zip(
                factors, parameter_layout, strict=True
            )
        ]
        n_parameters = derivatives.n_parameters

        def adjoint(local):
            return parallel.sum_(before_collective(_factor_adjoint, layout, local, n_parameters))

        mass = estimate.weights[:, None]

        def metric(vector):
            projection = before_collective(_factor_project, layout, vector)
            mean = parallel.sum_((mass * projection).sum(dim=0))
            target = mass * (projection - mean)
            return (
                parallel.sum_(before_collective(_factor_adjoint, layout, target, n_parameters))
                + shift * vector
            )

    def energy_force():
        if gradient is not None:
            return flatten(gradient)
        assert mass is not None
        with torch.profiler.record_function("vmc::force_from_factors"):
            return adjoint(force_cotangent)

    offset = sum(counts[: parallel.rank])

    def lift(coef):
        coef = coef.view(n, components) * weights.sqrt()[:, None]
        coef.sub_(weights[:, None] * coef.sum(0))
        return adjoint(coef[offset : offset + len(x)])

    if root_solve:
        coef, iterations = _sample_coefficients(
            gram,
            weights,
            epsilon,
            shift,
            components,
            parallel,
            replica=policy if plan.complete else None,
            compact=plan.compact,
        )
        dual = None
        force = None
    else:
        force = energy_force()
        if not gram_layout.sharded:
            parallel.sum_(gram)
        local_n, _ = gram_layout.shape
        blocks = gram.view(local_n, components, n, components).permute(1, 3, 0, 2)
        # The projection against w has only n*q*q elements. Exchange it in
        # sample order, retaining all amplitude/phase cross components.
        projection = before_collective(torch.matmul, blocks, weights)
        all_projection = (
            parallel.gather_vector(
                projection.permute(2, 0, 1).flatten(),
                tuple(c * components**2 for c in gram_layout.counts),
            )
            .view(n, components, components)
            .permute(1, 2, 0)
            if gram_layout.sharded
            else projection
        )
        samples_first = gram_layout.offset
        blocks.sub_(projection[..., :, None])
        blocks.sub_(all_projection.transpose(0, 1)[..., None, :])
        blocks.add_((all_projection @ weights)[..., None, None])
        root_w = weights.sqrt()
        blocks.mul_(root_w[samples_first : samples_first + local_n, None]).mul_(root_w[None, :])
        derivative_layout = GramLayout(
            tuple(c * components for c in gram_layout.counts), parallel, gram_layout.sharded
        )
        if policy.damping_mode == "relative":
            trace = gram.diagonal(offset=derivative_layout.offset).sum()
            if derivative_layout.sharded:
                parallel.sum_(trace)
            shift = relative_shift(shift, trace, n)
        coef, iterations, dual = policy._solve_gram(
            derivative_layout, gram, epsilon, shift, lift, force
        )
        del blocks
    del gram
    solution = lift(coef)
    if force is None:
        force = energy_force()
    residual = relative_residual(metric, solution, force)
    if not residual <= 1e-6:
        raise NumericalSolverError(
            f"factored MinSR failed the primal residual check ({residual:.3e})"
        )
    policy._check_primal(residual)
    result = SolveResult(solution, residual, iterations, dual)
    return result, force
