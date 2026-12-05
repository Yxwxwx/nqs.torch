# nqs.torch

nqs.torch is an independent Python/PyTorch package for neural quantum states, lattice models, and quantum chemistry.

## Scientific contracts

- Keep the Hilbert space, Hamiltonian, wavefunction, sampler, estimator, derivative transforms, solver, and optimizer independently replaceable. The driver composes them. Support ordinary PyTorch modules and public int64 configurations in batch-by-site order. Hamiltonians supply bra rows to ED and VMC.
- Preserve charge order, fermionic signs, basis conventions, complex phases, sample weights, RNG streams, and cross-rank terms. Keep PySCF optional at the integral extraction boundary. Validate numerical changes against independent FP64/complex128 references.
- Tune general algorithms by symmetry, dtype, layout, shape, hardware, and measured workload. Preserve the caller's precision and explicit resource caps. Account for live backing storage, retained pools, and overlapping temporaries. Check complete-step time and supported workload size.

## Implementation and checks

- Prefer PyTorch and existing operators. Use SIMT and subgroup cooperation as the starting point for measured GPU hotspots. Compare mature library, Triton, and native paths on the actual hardware. Keep capability-based dispatch lazy and preserve portable reference paths.
- Use the locked uv environment and Ruff for Python formatting and linting. Use focused independent pytest regressions, with at most nine newly collected cases per feature. The architecture and packaging tests check import boundaries, native layout, source ratio, and public documentation links.
- Run CPU numerical work through local Slurm. Use the owned RTX 4090 D cards for modern GPU screening. Qualify the minimum NVIDIA stack with `tools/run.sbatch 4 tools/check_env.py --volta-reference` and verify stack changes in isolation on the actual hardware. Report each GPU model, card count, stack, source revision, and job ID.
- Use the existing Slurm tools. On SAI, use the cheapest eligible allocation of exactly four V100s on one node for Volta work. Check live price, balance, topology, quota, and job limits before submission. Other paid GPUs require scope-specific authorization. Stage verified dependencies from mu01, preserve scheduler visibility, use job-private scratch, retrieve results and charges, and clear obsolete remote test artifacts after verifying the copies.
- Compare matched physics, workloads, precision, hardware, and numerical tolerances. Profile the expensive stage first. Report synchronized complete timings, cold costs, peak memory, and the slowest rank at fixed global work. Use bounded jobs and keep the input manifest and raw results.

## Repository records

Keep the README introductory. Keep public guides in `docs/`, Simplified Chinese mirrors in `docs/zh/`, and complete standalone demonstrations in `examples/`. Keep development inputs in `runs/`, evidence in `logs/`, and local benchmark and profiling drivers in their ignored directories.

Preserve unrelated work. Commit substantial, verified improvements together. External publication, pushes, and merges require authorization.
