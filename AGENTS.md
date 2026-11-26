# nqs.torch — repository instructions

## Priorities

nqs.torch is an independent Python/PyTorch package for neural quantum states, lattice models and quantum chemistry. It provides a block2-style Hamiltonian definition, sparse exact diagonalization (ED), and components for variational Monte Carlo (VMC). PySCF supplies molecular data and reference calculations. nqs.cpp supplies numerical fixtures and performance baselines. NetKet supplies architectural and performance references.

Within the scientific contract, **measured performance is the highest priority**. Compare implementations at matched physics, precision, accuracy, hardware and workload. The next priority is decoupling and flexibility for method development. Readability has no separate acceptance threshold. Document modules and key functions well enough to explain the physics, the interface and the performance-critical choices. Keep changes within the requested scope and preserve unrelated work.

## Documentation and internal records

- Keep `README.md` to a project introduction, a summary of its capabilities, and links to public documentation.
- Put public module articles, API details, workflow instructions, and examples for users in `docs/`.
- Treat `runs/` and `logs/` as local workspaces for the maintainer and agent. Keep run inputs in `runs/` and implementation notes, progress reports, validation reports, benchmark records, and other development documents in `logs/`. Keep both directories out of Git. Reusable benchmark fixtures may ship with the drivers in `tools/`.

## Environment and tooling

- Repository `nqs.torch`, distribution `nqs-torch`, import `nqs_torch`. Keep production Python in `src/nqs_torch/`, executable pytest examples in `tests/`, development and benchmark drivers in `tools/`, and submission scripts in `slurm/`.
- Use uv and the project-local `.venv`. The dependency record is `pyproject.toml`, `.python-version` and the generated `uv.lock`. PySCF is a **direct project dependency**. Keep it in this environment for chemistry workflows. Import it at the chemistry boundary so importing lattice, ED or VMC modules remains lightweight. Use separate locked environments for NetKet/JAX and block2 comparisons. Production code runs independently of these reference engines.
- Prepare dependencies on shared storage using `uv sync --locked --group dev`. Update the manifest and lock together when dependencies change. Batch jobs use the prepared interpreter. Keep environment mutation out of concurrent jobs, and CUDA initialization and JIT compilation out of package import and test collection.
- The single-GPU smoke test passed on gpu01 in Slurm job **283441** with Python 3.12.7, PyTorch 2.12.1+cu126, Triton 3.7.1, driver 560.35.03 and an RTX 4090 D (SM 8.9). Run logs describe the actual environment for subsequent measurements. `torch.version.cuda` reports the PyTorch build; record nvcc and host compiler versions separately for native builds. Dual-rank NCCL requires its own successful run.
- **Ruff is the sole project formatter and Python syntax/lint checker.** Use the checked-in Ruff configuration. The routine commands are `uv run --no-sync ruff format .`, `uv run --no-sync ruff format --check .` and `uv run --no-sync ruff check .`. pytest checks behavior, the native compiler builds extensions, and the profiling tools below measure execution. Do not introduce a second formatter, linter or mandatory static-check pipeline.

## Scientific interfaces and method development

- Aim for NetKet-level composability. Physical space and sector, Hamiltonian, ansatz, sampler/proposal, estimator, SR/MinSR or other optimizer, and driver each own their own data and expose independently callable interfaces. The driver wires instances together. A new ansatz, sampler, estimator or solver should plug into the public contract without edits to unrelated implementations. Use ordinary Python callables and `torch.nn.Module` where sufficient.
- Build Hamiltonians from ordered local bases, named local matrices and ordered operator strings. A compiled `H` can serve ED, a matrix-row query or a future VMC estimator. `H.connections(x)` returns the bra rows `H[x,y] = <x|H|y>` for the supplied batch, including a documented diagonal and off-diagonal representation. This call scales with queried configurations and their connections; ED alone needs global sector indexing. Keep wavefunctions, samplers and RNG state outside H.
- Keep quantum-chemistry integrals and offsets behind a PySCF adapter; lattice, spin and boson callers can construct H directly. Record integral convention, orbital order, active space, frozen-core/nuclear offset, local basis, fermionic signs, bit packing, units and dtype where they affect results. SZ and SGF expose their conserved charges explicitly. Treat local fermion parity independently of neutral boson number. Device-specific caches and optimized representations belong to the execution backend.
- Validate against FP64/complex128 references. For nonzero amplitudes, check `E_loc(x) = sum_y H[x,y] * psi(y) / psi(x)` with the diagonal and constant included once. For ED measure true residuals and orthogonality; compare degenerate subspaces with the appropriate basis convention. For VMC preserve complex conjugation, proposal ratios, and precision of accumulation. Assess sampling uncertainty with correlated samples and independent seeds where relevant. Reference energies stay outside training and stopping decisions.
- In distributed work, specify global and per-rank batch or chain counts. Partition work once, use rank-specific RNG streams, reduce weighted sums and counts, and record slowest-rank time. Resumable runs need each rank's RNG/chain state and a complete checkpoint marker. Public tensor contracts remain independent of CUDA, SM 8.9 and future Ascend/MUSA representations.

## pytest as executable examples

- **Add fewer than 10 pytest cases per new module or feature: at most 9, unless the user explicitly requests more.** Count newly introduced collected node IDs across relevant files, including cases expanded by parametrization or fixtures. Apply the cap to the whole feature across commits; deleting unrelated tests does not offset additions. Reuse an existing example when it already demonstrates the change. Inspect collection with `uv run --no-sync pytest --collect-only -q` and compare affected IDs with the pre-change collection when the count is unclear.
- Make the primary example a short runnable test of the public API. Show the scientific input, the normal call and a meaningful assertion together. For a Hamiltonian, a small model definition followed by an energy or a matrix-row check teaches the intended use. Select remaining cases for independent oracles, numerical regressions and boundary conditions that could change the physics or memory safety.
- Keep broad model grids, repeated timing trials and scaling sweeps in data-driven benchmark or validation drivers. Those drivers must report each case, fail visibly on numerical mismatches and preserve the detailed results. A pytest may demonstrate how to call a driver. A parameter sweep disguised as an opaque test defeats the example contract. Add a separate tutorial only when requested or when it teaches a distinct workflow.
- Register GPU and distributed markers. Run numerical CPU tests in a CPU allocation and GPU/distributed tests in an appropriate GPU allocation. Use `uv run --no-sync pytest -q -m "not gpu and not distributed"` for the CPU suite. The example tests must be discoverable without initializing CUDA.

## Optimized operators and native-code budget

- Establish a correct PyTorch or SciPy reference and profile a representative caller. Use an efficient existing primitive when it meets the requirement. **Triton is the first choice for a custom GPU hot path.** Compare it at real shapes, precisions and row-length distributions, then measure its effect on the enclosing stage. Use C++/CUDA for a demonstrated bottleneck where Triton or library primitives fall short. Keep the comparison or a short record of the limiting feature.
- **All project-owned C++/CUDA called from Python goes through a thin pybind11 binding.** Keep binding/argument validation in the C++ entry point and CUDA implementation in its compiled translation unit. Accept PyTorch tensors directly where appropriate. Respect the caller's device, current stream, ownership and lifetime. Expose `torch.compile`/autograd integration when required by actual callers, with the same implementation behind it. Avoid hidden host copies and device-wide synchronization.
- **Project-owned native production code must be at most 10% of production source lines.** Compute `native / (native + python) <= 0.10`. Native includes C/C++/CUDA sources, headers, templates and pybind11 bindings wherever stored, including native source embedded in Python; count embedded source once on the native side. Python includes the shipped Python/PyTorch and Triton implementation. Triton has no separate cap. Use nonblank, non-comment physical source lines. Exclude generated and vendored code, external libraries, tests, examples, benchmark harnesses, build scripts and documentation from both sides. Count the underlying production implementation even when launched from a test or tool. Report numerator, denominator and percentage for changes that introduce or expand native code. Prefer moving suitable work to Triton or calling a mature library over padding either count.
- Add a module docstring and targeted comments/docstrings for key numerical functions, kernels and bindings. Explain shape, dtype, axis/basis order, signs and normalization as applicable. At a hotspot, document the meaningful constraint, such as a stride assumption, tail mask, accumulator precision, stream dependency or reason for a tile/fusion choice. Compiler-visible code handles supported shapes, tails, aliasing and failures explicitly.
- For irregular connections, make row offsets, valid counts, workspace capacity and overflow behavior explicit. Profile count/scan/fill, compact versus padded layouts and any host synchronization in the context of the next consumer. Keep reference and optimized paths numerically comparable, including complex gradients when part of the contract.

## Slurm and GPU selection

The submission host is `mu01`, partition `gpu`, compute node `gpu01`. The node has two 16-core Intel CPUs, nominal 512 GB RAM and two RTX 4090 D GPUs. Submit numerical jobs, GPU tests, CUDA builds, Triton runs, profiling and benchmarks through Slurm. Editing, environment preparation, Ruff and lightweight discovery can run on the submission host.

**Before every GPU submission, check availability and use the maximum number of GPUs currently allocatable for useful work.** GPU power/utilization and the node's `MIXED` flag do not identify how many cards Slurm will grant. Obtain a fresh scheduler snapshot:

```bash
sinfo -N -n gpu01 -o '%N %P %G %c %m %t'
scontrol -d show node gpu01
```

1. Inspect node state and configured versus allocated GPU TRES/GRES for the requested type. Subtract like-for-like counts; aggregate `gres/gpu` and typed entries can describe the same cards. Also respect reservations, account/QoS, node state, CPU and host-memory availability. A snapshot is an estimate; the eventual allocation controls execution.
2. When two cards are available, use both for supported distributed work or split independent cases across two one-GPU jobs. When one is available, submit one-GPU work immediately. When none are currently available, continue available CPU work and recheck, or queue one correctly sized job for a workload that must wait. Fixed one-card latency/reference cases retain one GPU per measurement; use a second card for independent work only when it preserves timing isolation. A single-device operation with no other ready work requests one GPU.
3. From the shared repo root, create `logs/` before invoking sbatch. Use `--partition=gpu --nodelist=gpu01 --nodes=1 --ntasks=1 --gres=gpu:N`, matching N to the decision above. The verified one-GPU smoke request uses 4 CPUs, 8G and 10 minutes. The two-worker smoke profile uses 8 CPUs, 16G and 10 minutes. Adjust memory and walltime for the actual experiment. The launcher's first positional argument is the worker count. For an actual distributed job use one torchrun parent, one worker per GPU and `LOCAL_RANK`; for independent serial cases use distinct work assignments.
4. Keep Slurm's `CUDA_VISIBLE_DEVICES`. Within a one-GPU job the allocated card is normally `cuda:0` even if its physical index is 1. Share `SLURM_CPUS_PER_TASK` among workers, OpenMP/BLAS pools and loader subprocesses. Preserve the exit status from Python/srun. Inspect `squeue -j JOBID`, followed by `sacct -j JOBID --format=JobID,State,ExitCode,Elapsed,AllocCPUS,MaxRSS` and both output streams. Record job ID, node, device/rank mapping, source revision/dirty state and dependency versions.

For the environment probe, set `NQS_GPUS` to the selected card count from the fresh snapshot. This launcher accepts both worker counts. Substitute a distributed-capable entry point for other two-worker jobs.

```bash
mkdir -p runs logs
case "${NQS_GPUS:-}" in
  1|2) sbatch --parsable --partition=gpu --nodelist=gpu01 --nodes=1 --ntasks=1 \
         --gres="gpu:${NQS_GPUS}" --cpus-per-task="$((4 * NQS_GPUS))" \
         --mem="$((8 * NQS_GPUS))G" --time=00:10:00 \
         slurm/run.sbatch "$NQS_GPUS" tools/check_env.py ;;
  *)   echo "Set NQS_GPUS to the available count (1 or 2) after checking Slurm." >&2 ;;
esac
```

## Development inputs, outputs and node-local I/O

| Location | Contents |
|---|---|
| `runs/<case>/` | Development and benchmark inputs: launch parameters, seeds, model or molecule definitions, integral input files and reference settings. Keep the inputs used by a run identifiable. |
| `logs/` | Internal development documents and shared Slurm stdout/stderr (preserve existing launcher filenames). Put retained result tables, per-case statuses, timings, profiles, diagnostics and accepted checkpoints under `logs/<case>/<job-id>/` or an equivalently unique path. Include rank or array-task IDs where multiple writers exist. |
| Compute-node local NVMe | Preferred working storage for write-heavy intermediates, PySCF scratch, spilled tensors, temporary checkpoints, trace capture and JIT/build caches. Stage retained outputs back to the run's shared log directory. |

Inside the allocation, discover the site's user-writable NVMe scratch (for example a site-provided directory under `/nvme`, or `SLURM_TMPDIR` when NVMe-backed). Check its mount, available space and permissions. Make a private job-specific directory there. Direct `TMPDIR` and `PYSCF_TMPDIR` to it before launching Python; point Triton/extension caches there when useful. Stage frequently read inputs from `runs/` when I/O matters. If local NVMe is unavailable, record the selected writable scratch, preferably a job-specific temporary directory under `logs/`. Copy durable outputs and useful failure logs before the allocation ends; periodically stage irreplaceable long-run checkpoints. Keep partial files distinguishable and publish complete outputs only after copying succeeds. Keep large inputs, raw traces, caches and outputs out of Git.

## Profiling without sudo

Start with the workload that misses its target. Measure an uninstrumented baseline, identify the expensive stage, profile that stage, optimize, then rerun the same uninstrumented benchmark and numerical checks. Pick the tool that answers the current question. Record tool versions and capture options with the results. Use site-provided tools or user-space installations within the allocation.

| Priority | Tool | Use in nqs.torch |
|---|---|---|
| P0 | PyTorch Profiler | Attribute CPU/CUDA time, allocations, copies and synchronization to `record_function` ranges such as connections, SpMV, ansatz or SR. Export a short Chrome trace. |
| P0 | Triton Benchmark | Use `triton.testing.do_bench` with explicit warmup, repeat window and summary statistic for representative shapes/dtypes. |
| P0 | CUDA Events | Time device work on the relevant stream with timing-enabled events; synchronize the end event. Use synchronized wall time for end-to-end measurements. |
| P0 | Triton Proton | Attribute GPU kernel time to Triton scopes/call sites. Select a supported backend/capture mode on the installed version. |
| P0 | Nsight Systems (`nsys`) | Inspect CUDA/NVTX timelines, launch gaps, transfers, overlap and NCCL. When host sampling is restricted, use CUDA/NVTX tracing with CPU sampling and context-switch capture disabled. |
| P0 | Compute Sanitizer | Check native or Triton kernels for invalid memory accesses and supported race/synchronization errors using a small reproducer. Rerun timing with instrumentation disabled. |
| P0 | Perfetto | Inspect exported compatible traces, e.g. a PyTorch Chrome trace. Preserve the trace under the job's log directory. |
| P1 | Nsight Compute (`ncu`) | Inspect a selected kernel's memory traffic, occupancy, stalls or roofline metrics when GPU counter access is available. |
| P1 | Linux `perf` | Profile CPU native hotspots or counters permitted by the site's `perf_event_paranoid` configuration. |
| P1 | py-spy / Scalene | Investigate Python call overhead, allocation pressure or Python/native time. Launch an owned process under the tool when attach permission is restricted. |
| P2 | Intel VTune | Deep CPU analysis of measured hotspots, including available user-mode threading or memory analysis. |
| P2 | Intel Advisor | CPU vectorization and roofline investigation on Intel workloads when collection is supported. |

Run profilers in separate captures when they compete for CUPTI or performance counters. A restricted tool (for example `ERR_NVGPUCTRPERM` or unavailable perf/ptrace events) is a measurement limitation. Record it and switch to an available source of evidence: event timings, framework ranges, CUDA timelines, or operation/byte estimates. Work under the account's existing privileges. P0 denotes first-line tools; a performance claim uses the captures relevant to its bottleneck.

## Performance evidence

- Reproduce at matched settings and fresh pinned references. For ED, compare corresponding NetKet models at equal basis/sector, dtype, number of roots, residual tolerance, eigenvector payload, threads, hardware and timing boundaries. Keep sparse assembly, matrix-free application and complete solve timings distinct. Follow the Hamiltonian specification's case-by-case NetKet speed criterion.
- For nqs.cpp, compare equal ranks, physical model, weights/checkpoint, precision, samples/chains, updates, logging and checkpoint interval. The wall-time target is candidate/reference ≤ 1.00. Preserve the single-card workload on both sides for single-card comparisons. Existing anchors include `unit_test/backflow_regression.cpp`, `benchmark/README.md` and `docs/NQS_TECHNICAL_GUIDE.md`. N2 seed 3 is a two-rank reference. Fe2S2 seed 777, FP64, 4096 global walkers and 5000 updates is a later two-card comparison; archived times are historical context.
- Report cold compilation/cache creation separately. Warm both paths, alternate paired measurements and report median, dispersion, settings, independent numerical agreement and peak memory. Enclosing-stage times include relevant transfers, packing, sorting, communication and synchronization. Report the source revision, input path under `runs/`, output path under `logs/`, Slurm job IDs, bottleneck evidence, measured improvement and any outstanding check.
