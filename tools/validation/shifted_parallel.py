"""Synchronized, fixed-global-work ST check for one or more CUDA ranks under torchrun."""

import json
import os
from datetime import timedelta
from statistics import median
from time import perf_counter

import torch
import torch.distributed as dist
from shifted_target import basis, hubbard, network

from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import ExcitedVMC
from nqs_torch.estimator import estimate_shifted_target
from nqs_torch.objective import ShiftedTarget
from nqs_torch.optimizer import MinSR, solve_natural_gradient
from nqs_torch.sampler import ExactSum, MeasureBatch
from nqs_torch.vqs import MultiState


def run(device, parallel):
    h = hubbard()
    x = basis(h).repeat(3, 1)
    start, n = parallel.partition(len(x))
    shift = ShiftedTarget(-0.65, 0.08)
    pc = MinSR(0.03)

    def context(device, group, rows):
        model = network(h.space, "nnbf", 734).to(device)
        state = MultiState(h.space, model=model, sampling=ExactSum(), parallel=group)
        state.set_fixed_batch(
            MeasureBatch(
                x[rows].to(device), torch.zeros(len(x[rows]), device=device, dtype=torch.float64)
            )
        )
        return state

    single = context(torch.device("cpu"), SampleParallel(), slice(None))
    reference = shift.evaluate(h, single, need_tangent=True)
    assert reference.tangent is not None
    X = reference.tangent.design_matrix()
    gram = X.T @ X
    expected = torch.linalg.solve(
        gram + 0.03 * torch.eye(len(gram), dtype=gram.dtype), reference.force
    )
    state = context(device, parallel, slice(start, start + n))
    driver = ExcitedVMC(
        h,
        state=state,
        objective=shift,
        preconditioner=pc,
        optimizer=torch.optim.SGD(state.model.parameters(), lr=0.02),
    )
    times, iterations, stages = [], [], []
    torch.cuda.reset_peak_memory_stats(device)
    for _ in range(11):
        torch.cuda.synchronize()
        tic = perf_counter()
        record = driver.step()
        torch.cuda.synchronize()
        dt = perf_counter() - tic
        iterations.append(record.solver_iterations)
        stages.append(record.stage_seconds)
        times.append(float(parallel.max_(torch.tensor(dt, device=device, dtype=torch.float64))))
    peak = int(parallel.max_(torch.tensor(torch.cuda.max_memory_allocated(device), device=device)))
    reserved = int(
        parallel.max_(torch.tensor(torch.cuda.max_memory_reserved(device), device=device))
    )
    final = estimate_shifted_target(h, state, omega=shift.omega, eta=shift.eta)
    engine = ExcitedVMC(
        h,
        state=single,
        objective=shift,
        preconditioner=pc,
        optimizer=torch.optim.SGD(single.model.parameters(), lr=0.02),
    )
    for _ in times:
        engine.step()
    check = estimate_shifted_target(h, single, omega=shift.omega, eta=shift.eta)
    assert abs(final.physical_energy - check.physical_energy) < 2e-10
    params = torch.cat([p.detach().flatten().cpu() for p in state.model.parameters()])
    torch.testing.assert_close(params, reference.layout.pack_parameters(), atol=2e-10, rtol=2e-9)
    state = context(device, parallel, slice(start, start + n))
    data = shift.evaluate(h, state, need_tangent=True)
    assert data.tangent is not None

    def compare(tensor, ref):
        value = tensor.detach().cpu()
        torch.testing.assert_close(value, ref, atol=2e-10, rtol=2e-9)
        return float((value - ref).abs().max())

    gaps = {
        "force": compare(data.force, reference.force),
        "energy": compare(data.physical_energy, reference.physical_energy),
        "matvec": compare(data.tangent.matvec(expected.to(device)), gram @ expected),
    }
    for storage in ["replicated", "sharded"] if parallel.size > 1 else ["replicated"]:
        solver = (
            pc
            if storage == "replicated"
            else MinSR(0.03, gram_storage="sharded", solver="cg", tolerance=1e-11)
        )
        result = solve_natural_gradient(
            solver, force=data.force, tangent=data.tangent, target=data.target, parallel=parallel
        )
        gaps[storage] = compare(result.direction, expected)
    print(
        json.dumps(
            dict(
                rank=parallel.rank,
                ranks=parallel.size,
                device=torch.cuda.get_device_name(device),
                torch=torch.__version__,
                global_samples=len(x),
                peak_allocated=peak,
                peak_reserved=reserved,
                cold=times[0],
                warm_median=median(times[1:]),
                slowest_seconds=times,
                gaps=gaps,
                final_energy=final.physical_energy,
                final_energy_gap=abs(final.physical_energy - check.physical_energy),
                solver_iterations=iterations,
                stage_seconds=stages,
                local_kets=data.diagnostics["ket_rows_local"],
                ad_paths=data.diagnostics["ad_paths"],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    device = torch.device("cuda", int(os.getenv("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    if int(os.getenv("WORLD_SIZE", "1")) > 1:
        dist.init_process_group("nccl", device_id=device, timeout=timedelta(seconds=120))
    try:
        run(device, SampleParallel(dist.group.WORLD if dist.is_initialized() else None))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
