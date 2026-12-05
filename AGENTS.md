# nqs.torch — repository instructions

## Project mission and design

nqs.torch is an independent Python/PyTorch package for neural quantum states, lattice models and quantum chemistry. It provides a block2-style Hamiltonian definition, sparse exact diagonalization (ED), and components for variational Monte Carlo (VMC). PySCF supplies molecular data and reference calculations. nqs.cpp serves as an external source of numerical fixtures, implementation references, and performance baselines. The NQS comparison projects include vmc_torch, Quantax, NetKet and PyNQS.

Within the scientific contract, **measured performance is the highest priority**. Compare implementations at matched physics, precision, accuracy, hardware, and workload. Preserve public API, numerical behavior, and supported devices during refactors. Keep interfaces composable for method development. Prefer simple code and mature libraries. Avoid speculative backends, unnecessary dependencies, wrappers, and duplicated algorithms. Keep changes within scope and preserve unrelated work.

**Keep methods and defaults general.** Do not tune an algorithm, initialization, proposal, default hyperparameter, or dispatch rule for a named system or acceptance fixture. Select implementations using reusable properties such as symmetries, sparsity, dtype, layout, shape, and hardware. Treat geometry, orbital data, and topology as explicit inputs. Freeze scientific and tuning policies before acceptance and verify improvements on independent systems or sizes.

Python defines the physics, algorithms, workflows, and public API. PyTorch owns tensors, autograd, linear algebra, device management, and distributed execution. TorchInductor can compile and fuse PyTorch graphs. Use Triton for suitable custom GPU kernels, C++ for justified CPU hotspots, and CUDA C++ for specialized GPU hotspots.

## Repository architecture

Use domain-oriented Python, backend-oriented kernels, and standalone native sources.

| Location | Responsibility |
|---|---|
| `src/nqs_torch/{exact,hamiltonian,local_energy}/` | Public interfaces, physics, symmetry, validation, orchestration, and PyTorch reference paths. Keep backend-specific subdirectories out of domain modules. |
| `src/nqs_torch/hilbert/` | Ordered local basis, Abelian charges, constraints, bounded sector indexing and configuration encoding. Hamiltonians and sampling rules consume this module. |
| `src/nqs_torch/{models,sampler,estimator,vqs}/` | Wavefunctions, transitions and chains, independent observable estimators, and variational states. |
| `src/nqs_torch/{gradient,optimizer,driver}/` | Automatic differentiation, natural-gradient directions, and workflow composition, respectively. Use ordinary PyTorch optimizers for parameter updates. |
| `src/nqs_torch/{stats,distributed,logging,checkpoint}/` | Statistical diagnostics, sample-parallel collectives, structured records, and resumable training state. |
| `src/nqs_torch/_backend.py` | PyTorch device discovery and resolution, optional runtime availability, and hardware capabilities. |
| `src/nqs_torch/_dispatch.py` | Operator-level implementation policy, explicit execution validation, and capability-based fallbacks. |
| `src/nqs_torch/_precision/` | Wavefunction numerical policies, value and derivative roles, compute views, and precision diagnostics. Device qualification and operator dispatch stay in `_backend.py` and `_dispatch.py`. |
| `src/nqs_torch/_kernels/triton/` | Triton DSL, launchers, layout transforms, and kernel tuning, organized by operation or domain. Keep vendor-specific instructions in the applicable implementation. |
| `src/nqs_torch/_kernels/native/` | Lightweight tensor adapters for compiled operators, organized by execution backend. |
| `src/nqs_torch/_native/` | Native extension organization and explicit build or loading entry points. |
| `csrc/` | All hand-written C++ and CUDA sources. Group production code by backend and operator, such as `cuda/local_energy/`. Keep each operator's headers, bindings, and kernel source in the same directory. Keep local native benchmark code under `benchmarks/`. |
| `src/nqs_torch/_pyscf/` | Optional electronic-integral extraction. The core consumes plain numerical data from any source. |
| `tests/`, `examples/` | Focused tests and complete standalone public API demonstrations, respectively. |
| `benchmarks/`, `profiling/` | Local benchmark drivers, reference environments, and profiling scripts. Git ignores both directories. |
| `tools/` | Shared development and Slurm utilities that work in a clean checkout. |

The domain layer selects implementations and passes data explicitly. Kernels may use shared lower-level primitives and must remain independent of domain models, solvers, and workflows. Native compilation and source paths stay outside domain code. Create packages and files when actual implementations need them.

## Documentation and internal records

- Keep English guides in `docs/` and their linked Simplified Chinese counterparts in `docs/zh/`. Keep established technical terms in English in Chinese documentation. Use `docs/zh/README.zh-CN.md` for the Chinese project README.
- Keep `README.md` to a project introduction, requirements, basic installation, a summary of capabilities, and links to public documentation.
- Put public module articles, API details, and workflow instructions in `docs/`. Link to runnable demonstrations in `examples/`.
- Treat `runs/` and `logs/` as local workspaces for the maintainer and agent. Keep run inputs in `runs/` and internal notes, benchmark recipes, and validation records in `logs/`. Keep benchmark and profiling tools and their native companion sources in the local `benchmarks/`, `profiling/`, and `csrc/benchmarks/` directories. Keep these directories out of Git and package artifacts. Keep public documentation and workflows executable in a clean checkout.

## Environment and tooling

- Repository `nqs.torch`, core distribution `nqs-torch`, import `nqs_torch`. Keep development, tests, and profiling executable under the account's existing permissions. Root and sudo are never required.
- Use uv and the project-local `.venv`. The dependency record is `pyproject.toml`, `.python-version` and the generated `uv.lock`. PySCF is an optional extra for extracting molecular integrals. Use `uv sync --locked --extra pyscf` for that workflow. Import PySCF only at the optional extraction boundary or in independent reference processes. Use separate locked environments for NetKet/JAX and block2 comparisons. The numerical core runs independently of these reference engines.
- Prepare local dependencies on shared storage using `uv sync --locked --group dev`. Add `--group native` when building the optional extension. Update the manifest and lock together when dependencies change. Batch jobs use the prepared interpreter. Keep environment mutation out of concurrent jobs, and CUDA initialization and JIT compilation out of package import and test collection.
- Freeze the Linux x86-64 Volta reference stack at Python 3.12.16, PyTorch 2.14.1+cu126, Triton 3.8.0 and NCCL 2.29.3. Revalidate on four real V100s before changing it. PyTorch 2.14 is the last release line with a prebuilt CUDA 12.6 wheel targeting Volta. Keep the core wheel compatible with the declared Python range and supported CPU builds. Start modern validation from the same tested stack and qualify upgrades in an independent pinned environment. Record the PyTorch CUDA build, driver, native toolkit and host compiler, Triton assembler and interpreter/C++ ABI separately. [PyTorch Volta packaging](https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432)
- For other accelerators, use a separate pinned environment with the stable PyTorch, compiler and libraries that best serve the installed driver and measured workloads. Record the accelerator architecture and driver, `torch.version.cuda` or `torch.version.hip`, native toolkit/compiler, Triton and collective-library versions. Validate numerics and performance on the actual accelerator before adopting the stack. [NVIDIA CUDA driver compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)
- **Ruff is the sole project formatter and Python syntax/lint checker.** Use the checked-in Ruff configuration. The routine commands are `uv run --no-sync ruff format .`, `uv run --no-sync ruff format --check .` and `uv run --no-sync ruff check .`. pytest checks behavior, the native compiler builds extensions, and the profiling tools below measure execution. Do not introduce a second formatter, linter or mandatory static-check pipeline.

## Scientific interfaces and method development

- Aim for NetKet-level composability. Physical space and sector, Hamiltonian, ansatz, sampler/proposal, estimator, SR/MinSR or other optimizer, and driver each own their own data and expose independently callable interfaces. The driver wires instances together. A new ansatz, sampler, estimator or solver should plug into the public contract without edits to unrelated implementations. Use ordinary Python callables and `torch.nn.Module` where sufficient.
- Build Hamiltonians from ordered local bases, named local matrices and ordered operator strings. A compiled `H` can serve ED, a matrix-row query or a future VMC estimator. `H.connections(x)` returns the bra rows `H[x,y] = <x|H|y>` for the supplied batch, including a documented diagonal and off-diagonal representation. This call scales with queried configurations and their connections; ED alone needs global sector indexing. Keep wavefunctions, samplers and RNG state outside H.
- Accept quantum-chemistry integrals and offsets from any source as numeric data. Keep PySCF object handling in the optional `nqs_torch._pyscf` extraction layer. Record integral convention, orbital order, active space, frozen-core/nuclear offset, local basis, fermionic signs, bit packing, units and dtype where they affect results. Preserve the ordered Q symmetry product. SZ and SGF expose their conserved charges explicitly. Treat local fermion parity independently of neutral boson number. Device-specific caches and optimized representations belong to the execution backend.
- Keep estimator methods orthogonal to execution backends. Direct proposals return actual bra coefficients and unconditional probabilities including null attempts. Verify new generic estimators with a custom Hamiltonian and a user callable while preserving exact rows and ED.
- Public VMC configurations are int64 tensors with shape `[batch, sites]`. Models return `log|ψ| + iφ`, or real `log|ψ|` for positive amplitudes. Preserve the user's real master parameters and native reference dtype, with FP64/complex128 as the scientific validation path. Validated wavefunction regions can use independent compute precision. Keep evaluation deterministic for a configuration. Production samplers use explicit generators and legal configurations without enumerating the sector. Bound enumeration and dense SR/MinSR workspaces before allocation.
- Preserve native arithmetic when precision is omitted on a new state. Resolve opt-in `mixed` from model and hardware capability. Sampling and center/neighbor evaluation share the same effective value policy. Derivative replay uses its own declared compute regions. A precision change or numerical fallback clears affected caches and restarts chains with burn-in. V2 checkpoints store requested and effective precision with the single master state and treat missing precision metadata as reference.
- Preserve rank-local sample order and chain/time IDs for uncertainty estimates. Combine per-occurrence weights and multiplicities once and normalize globally. Retain independent draws on repeated rows when using stochastic local energy. Use globally centered residuals and log derivatives for every gradient and metric, and retain cross-rank terms in sample-space MinSR.
- A sampler owns transition laws and chain state. An estimator computes observables and a gradient transforms center values into parameter derivatives. Natural-gradient solvers consume those derivatives and the sample weights. The driver composes them and applies the result through the user-selected PyTorch optimizer. Keep Hamiltonian construction, model evaluation, and proposal rules independently callable.
- Validate against FP64/complex128 references. For nonzero amplitudes, check `E_loc(x) = sum_y H[x,y] * psi(y) / psi(x)` with the diagonal and constant included once. For ED measure true residuals and orthogonality; compare degenerate subspaces with the appropriate basis convention. For VMC preserve complex conjugation, proposal ratios, and precision of accumulation. Assess sampling uncertainty with correlated samples and independent seeds where relevant. Reference energies stay outside training and stopping decisions.
- In distributed work, specify global and per-rank batch or chain counts. Partition work once, use rank-specific RNG streams, reduce weighted sums and counts, and record slowest-rank time. Write VMC checkpoints as one HDF5 `.chk` per saved state. Include every rank's RNG and chain state and publish atomically after all writes succeed. Public tensor contracts remain independent of CUDA, SM 8.9 and future Ascend/MUSA representations.

## Examples and tests

- Each script in `examples/` is a complete, standalone demonstration of one feature through the public API. Include the model input, the calculation, and readable output in the same file. For example, a Hubbard ED script defines the lattice and Hamiltonian, solves for low-energy states, and prints the results.
- Present examples in calculation order. Define the system and its local basis or inputs, construct the Hamiltonian, then run the calculation and print results. Keep benchmark dispatch, profiling and validation machinery in their respective directories.
- Use `tests/` for focused module tests with meaningful assertions, independent numerical oracles, regression checks, and relevant boundary cases. Reuse an existing test when it covers the behavior.
- **Add at most 9 pytest cases per new module or feature unless the user explicitly requests more.** Count newly collected node IDs, including parametrized cases. Apply the cap across commits. Deleting unrelated tests does not offset additions. Inspect collection with `uv run --no-sync pytest --collect-only -q` and compare affected IDs with the pre-change collection when the count is unclear.
- Keep broad model grids, repeated timing trials, and scaling sweeps in data-driven drivers under `benchmarks/`. Report each case, fail visibly on numerical mismatches, and preserve detailed results.
- Register GPU and distributed markers. Run the CPU suite on the local Slurm cluster. Verify Volta FP64/complex128 and integer paths and four-rank distributed behavior in the SAI four-V100 allocation. `tools/run.sbatch 4 tools/check_env.py --pytest` verifies GPU visibility, Triton and NCCL, then shards ordinary GPU tests across the four ranks. Run Ada checks on one RTX 4090 D before the two-rank comparison. Launch communication tests as one distributed entry point with the required ranks. Package import, installation and test collection must leave CUDA uninitialized and must not compile kernels.
- Test the PyTorch reference and affected optimized paths against independent FP64 or complex128 results. Cover supported dtypes and devices, symmetry, edge and invalid inputs, dispatch, and optional dependency behavior. Check installed artifacts when changing the build or package layout.

## Dispatch and hardware portability

- Distinguish PyTorch devices from implementation technologies. Triton is a compiler and kernel DSL. A PyTorch `cuda` device can denote NVIDIA CUDA or AMD ROCm, so select implementations using runtime capabilities.
- Preserve public selection semantics. `execution="auto"` selects an implementation per operator using device, dtype, layout, and availability. `execution="torch"` selects the portable tensor path for operators that expose this option. Reject unsupported explicit selectors and surface errors from the chosen kernel. Automatic fallback requires a known capability or availability condition.
- Keep dispatch small and lazy. It adds no transfers or synchronization and imports accelerator launchers only when selected. Allocate tensors on the input device or an explicitly requested device. Keep domain code independent of hardware tuning and hard-coded GPU devices.
- Maintain CPU and validated NVIDIA behavior. Integrate future PyTorch or Triton backends with tests on actual hardware. Claim support after verification of the actual device, operations, layouts, and dtypes. Pay particular attention to FP64, complex128, int64, uint64, and irregular workloads. Preserve scientific precision.

## GPU performance policy

1. Establish a correct, usable PyTorch reference and an independent numerical check. Use SciPy where appropriate for CPU ED.
2. Evaluate mature PyTorch operations and `torch.compile`/TorchInductor on representative workloads.
3. Use SIMT as the default GPU tuning strategy for a measured hotspot. Start with subgroup-level cooperation when a warp or wavefront can handle one independent work unit. Profile lane utilization, memory coalescing, divergence, register pressure and spills using available tools. Compare subgroup-, block- and library-level implementations when their resource use can change the result.
4. Prefer Triton for suitable custom kernels and use CUDA C++ when explicit warp operations, library integration or measured performance justify it. Keep optimized operators reusable. Dispatch by hardware capability, dtype, layout, shape and workload size. Tune for each measured architecture where the fastest implementation or dispatch boundary differs. Benchmark representative sizes and dispatch boundaries across systems, and keep physical model identity out of kernel selection.

Choose implementations from real measurements of the enclosing workload. Keep the evidence and a reproducible benchmark with the change.

Mixed-precision acceptance includes operand conversions, cache creation and refresh, derivative replay, communication, numerical retries, and fresh reference sampling with burn-in for final scientific evaluation. Freeze precision budgets and workload settings before acceptance. Preserve the Hamiltonian, ansatz, sampler, estimator, and optimization settings across precision comparisons.

## Native code and packaging

- Use thin PyTorch custom-operator registration or pybind11. Keep operator-specific headers beside their C++ and CUDA files and use separate translation units for registration and launch code. Validate native inputs at the entry point and accept PyTorch tensors where appropriate. Respect the caller's device, current stream, ownership, and lifetime. Add `torch.compile` or autograd integration when required by actual callers. Avoid hidden host copies and device-wide synchronization.
- Keep editable installs and wheels usable without NVCC or a CUDA toolkit. Include necessary native sources in the sdist and in the wheel when offering an installed-source build. Ship ABI-compatible artifacts when distributing prebuilt extensions. Resolve sources from the package installation or relative to the checkout. Compile only on explicit request and require a CUDA toolkit only for CUDA builds.
- Ship one core distribution and two optional, version-matched native distributions. `nqs-torch-kernels-legacy` serves the `sm70` extra. `nqs-torch-kernels-modern` serves both `sm80` and `sm89` extras. Use shared sources, private operator namespaces and verified platform/ABI manifests. Keep specialization within existing production files and this migration's tracked file count unchanged. Use `TORCH_CUDA_ARCH_LIST="7.0"` for legacy and `"8.0 8.9"` for modern builds, with distinct compute targets and native cubins. Verify ELF and image contents before deployment. Export one dependency profile and install its matching native wheel from the verified wheelhouse.
- **Project-owned native production code must be at most 20% of production source lines.** Compute `native / (native + python) <= 0.20`. Native includes C/C++/CUDA sources, headers, templates and pybind11 bindings wherever stored, including native source embedded in Python; count embedded source once on the native side. Python includes the shipped Python/PyTorch and Triton implementation. Triton has no separate cap. Use nonblank, non-comment physical source lines. Exclude generated and vendored code, external libraries, tests, examples, benchmark harnesses, build scripts and documentation from both sides. Count the underlying production implementation even when launched from a test or tool. Report numerator, denominator and percentage for changes that introduce or expand native code. Prefer moving suitable work to Triton or calling a mature library over padding either count.
- Add a module docstring and targeted comments/docstrings for key numerical functions, kernels and bindings. Explain shape, dtype, axis/basis order, signs and normalization as applicable. At a hotspot, document the meaningful constraint, such as a stride assumption, tail mask, accumulator precision, stream dependency or reason for a tile/fusion choice. Compiler-visible code handles supported shapes, tails, aliasing and failures explicitly.
- For irregular connections, make row offsets, valid counts, workspace capacity and overflow behavior explicit. Profile count/scan/fill, compact versus padded layouts and any host synchronization in the context of the next consumer. Keep reference and optimized paths numerically comparable, including complex gradients when part of the contract.

## Local Slurm and SAI GPU development

Submit numerical CPU jobs from `mu01` to the local Slurm cluster. Check the available CPU partitions and choose one appropriate to the workload. From the repository root, create `logs/` and submit the prepared interpreter.

```bash
mkdir -p logs
sbatch --parsable --partition="${CPU_PARTITION:?}" --cpus-per-task=4 --mem=8G \
  --time=00:10:00 tools/cpu.sbatch .venv/bin/python -m pytest -q -m 'not gpu and not distributed'
```

| Hardware | Development and validation |
|---|---|
| SAI 4× V100, SM70 | Minimum NVIDIA stack, FP64/complex128 reference, integer kernels and four-rank regression. Reference precision always follows the user's native dtype. |
| Owned 2× RTX 4090 D, SM89 | Main mixed-precision, Tensor Core and modern CUDA platform. Use local Slurm for profiling and repeated validation. Verify the GPUs and driver, pair single-GPU measurements on the same physical card, then compare two ranks at the same global workload. |
| SAI A100, SM80 | One or two GPUs for the current modern mixed-precision and Tensor Core goal. Validate each SM80 operator on hardware, then measure full VMC, scaling, and scientific quality. |

Use the actual scheduler for Slurm hosts. Use explicit local mode on user-owned hosts without Slurm.

The user authorizes one or two SAI A100 GPUs for bounded correctness, profiling, benchmarking, distributed validation, and training checks for the current modern GPU goal. Use the owned RTX 4090 D GPUs for initial screening and qualify the SM80 estimator path on A100 as soon as its inputs and environment are ready. Check the live account, balance, price, SKU, memory, topology, QoS, and job limits before each submission. Record the purpose, command, GPU count, estimated runtime and cost, output paths, and stopping conditions. Prefer matching cards on one node and report mixed-memory runs separately. Stop failed or idle jobs and record settled charges. Other A100 work requires its own authorization.

Qualify SM80 dispatch per operator and record B0 (original), B1 (path repair), and B2 (further optimization) separately. Modern-stack changes require ABI-matched native wheels and separate CUDA Graph, RNG, and NCCL qualification.

Run Volta development, tests, profiling and benchmarks on SAI via SSH. **Every SAI V100 allocation requests exactly four V100 GPUs on one node.** Use `sai-mr-sai` for the established `mr-sai` connection. Before submitting, use `sai status --site mr-sai`, `sai account local`, `sai resources catalog --site mr-sai`, `sinfo` and `scontrol -d show node` to verify the account, budget, QoS, current price and four free V100s on the same usable node. Choose the cheapest eligible allocation. `16V100` was the lowest usable option in the validation. Use site template defaults for CPU and memory. If four cards are unavailable, continue local work or queue one bounded four-card job and monitor it.

Download Python, wheels, build tools and inputs on mu01. For Python, use the Linux x86-64 CPython 3.12.16 install-only archive from Astral's 20261026 release and verify its published SHA256 before staging it. Build the project wheel from a clean source snapshot, export the locked requirements with hashes, and copy the source snapshot, wheelhouse, manifest and needed inputs over SSH with `rsync`. Reuse verified wheel files across revisions. The existing SAI setup has uv at `~/nqs_in_sai/.tools/uv`. When setting up a new work directory, reuse that binary or stage uv from mu01. Keep downloaded files in `runs/`, and record the Git SHA and any patch or dirty-tree hash. Use the CPython 3.12 ABI and Linux x86-64 for wheel selection. [Portable CPython release](https://github.com/astral-sh/python-build-standalone/releases/tag/20261026)

```bash
# mu01, in a clean source snapshot. DOWNLOAD_PYTHON has pip.
bundle=runs/sai-v100/bundle
mkdir -p "$bundle/wheelhouse" "$bundle/runtime"
uv export --locked --no-emit-project --extra cu126 --extra pyscf --extra tensor-network \
  --group dev --group native \
  --output-file "$bundle/requirements.txt"
"${DOWNLOAD_PYTHON:?}" -m pip download --only-binary=:all: --require-hashes \
  --extra-index-url https://download.pytorch.org/whl/cu126 \
  --dest "$bundle/wheelhouse" -r "$bundle/requirements.txt"
uv build --wheel --out-dir "$bundle/wheelhouse"
# Store the verified Python archive as runtime/python-3.12.16.tar.gz.
(cd "$bundle" && sha256sum requirements.txt runtime/python-3.12.16.tar.gz wheelhouse/*.whl > SHA256SUMS)
rsync -aP --exclude=/runtime/python/ "$bundle/" "sai-mr-sai:${SAI_WORKDIR:?}/$bundle/"
```

```bash
# SAI login node, from the synced source snapshot, with the staged uv on PATH.
bundle=runs/sai-v100/bundle
(cd "$bundle" && sha256sum -c SHA256SUMS)
tar -xzf "$bundle/runtime/python-3.12.16.tar.gz" -C "$bundle/runtime"
uv venv --python "$PWD/$bundle/runtime/python/bin/python3.12" .venv
uv pip sync --offline --no-index --find-links "$bundle/wheelhouse" --require-hashes \
  "$bundle/requirements.txt"
uv --no-config pip install --offline --no-index --find-links "$bundle/wheelhouse" \
  'nqs-torch[sm70]'
uv pip check
```

Stage inputs and finish environment installation, import checks and test collection before requesting paid GPUs. Build native libraries ahead of the GPU job using the selected family and matching CUDA toolkit. The SAI `CPU-MISC` build route uses `gcc/12.4.0` and `cuda/12.6.3` modules. Check the current CPU partition price and QoS before using it. Verify the cubins with `cuobjdump --list-elf`. Use installed wheels for artifact validation and `NQS_TEST_CUDA_SIMT_LIBRARY` for explicitly built legacy-namespace test libraries.

The SAI home allocation has a 100 GB capacity budget and an inode soft limit. Check both for the actual staging path with `sai storage local-quota --format json -- PATH` before staging or building. Reuse one verified wheelhouse and compatible environments. Put build intermediates, caches and test scratch on node-local storage. After a run, copy checkpoints, results and provenance to mu01, verify the copies, then promptly remove obsolete remote test outputs, duplicate staging trees and reproducible caches. Check active jobs and launch inputs before cleaning.

```bash
# SAI login node, from the synced source snapshot, after a fresh resource check.
mkdir -p logs/sai-v100
export NCCL_IB_DISABLE=1
job=$(sbatch --parsable --account="${SAI_ACCOUNT:?}" --partition="${SAI_PARTITION:?}" \
  --qos="${SAI_QOS:?}" --nodes=1 --ntasks=1 --gpus-per-node=4 --time=00:05:00 \
  --job-name=nqs-v100 --output=logs/sai-v100/%x-%j.out --error=logs/sai-v100/%x-%j.err \
  tools/run.sbatch 4 tools/check_env.py --pytest)
squeue -j "$job"
sacct -X -j "$job" --format=JobID,State,ExitCode,Elapsed,AllocTRES,NodeList
```

Use the installed `sai skill --format markdown` and `sai describe` for SAI CLI operations. Submit existing scripts through native Slurm and read back their effective account, WorkDir, QoS and resource grant. Use one torchrun parent, one worker per GPU and `LOCAL_RANK`. Preserve Slurm's `CUDA_VISIBLE_DEVICES` and divide allocated CPU threads among workers. Pass the allocated CPU count explicitly to the Slurm job step and verify each worker's process affinity in scaling measurements. The verified single-node route disables NCCL's InfiniBand transport after job 2931819 reported an IB retry error. Job 2931925 passed the same variable-split all-to-all with zero-length segments. Keep this setting local to these single-node jobs.

On stack, kernel or communication changes, record four distinct GPU UUIDs, verify exact FP64/complex128 results and collectives, and compare a real sharded workload with the full-batch result. For parallel performance, use the same global workload and include communication, synchronize each rank, and report the slowest-rank time and scaling against a matched baseline. Measure single-device baselines within the four-card allocation. For independent multi-engine measurements on `16V100`, launch a step with `srun --ntasks=4 --cpus-per-task=8 --gpus-per-task=1 --cpu-bind=cores`. Verify one visible GPU per task and match threads and physical GPU across engines within each task. Use a short wall-time bound, batch independent checks into one allocation and stop failed or idle jobs promptly. Read back `squeue`, `sacct` and `sai jobs charges --site mr-sai --job-id "$job"`. Keep inputs under `runs/` and copy the job logs and result records back to mu01.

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

- In user-facing test, profiling, and benchmark reports, name the GPU model and card count actually used for each result, for example `4× Tesla V100-SXM2`, `2× RTX 4090 D`, or `1× A100-SXM4`. Label CPU-only runs and compile-only targets explicitly. State which GPU results are still unverified.
- For PyTorch TN–NQS work, study vmc_torch first. Its quimb/symmray models, tensor contraction export and compilation, GPU batched Hamiltonian connections, and sample-parallel VMC are close architectural comparisons. Use Quantax for flexible JAX/Equinox wavefunctions, fermionic models, natural-gradient solvers, and device sharding. Pin the source revision and identify an implemented counterpart before benchmarking. Compare exact contractions at matching precision, basis, truncation policy and timing boundaries, and measure compilation separately. [vmc_torch](https://github.com/sjdu10/vmc_torch) · [Quantax](https://github.com/ChenAo-Phys/quantax)
- Reproduce at matched settings and fresh pinned references. For ED, compare corresponding NetKet models at equal basis/sector, dtype, number of roots, residual tolerance, eigenvector payload, threads, hardware and timing boundaries. Keep sparse assembly, matrix-free application and complete solve timings distinct. Follow the Hamiltonian specification's case-by-case NetKet speed criterion.
- Use fermix as an operator-level reference for batched determinants, Pfaffians, and their derivatives in fermionic ansätze. Quantax uses these operators in its fermionic mean-field models. Compare pivoting, phase, singular-input derivatives and workspace at matching precision. Its published GPU timings cover H200 and its tuning tables cover A100/H200. Measure on SM70 before adopting a dispatch rule for V100. [fermix](https://github.com/ChenAo-Phys/fermix)
- For nqs.cpp, compare equal ranks, physical model, weights/checkpoint, precision, samples/chains, updates, logging and checkpoint interval. The wall-time target is candidate/reference ≤ 1.00. Preserve the single-card workload on both sides for single-card comparisons. Existing anchors include `unit_test/backflow_regression.cpp`, `benchmark/README.md` and `docs/NQS_TECHNICAL_GUIDE.md`. N2 seed 3 is a two-rank reference. Fe2S2 seed 777, FP64, 4096 global walkers and 5000 updates is a later two-card comparison; archived times are historical context.
- Report cold compilation, autotuning, and cache creation separately from steady-state execution. Warm both paths, alternate paired measurements and report median, dispersion, settings, independent numerical agreement and peak memory. Enclosing-stage times include relevant transfers, packing, sorting, communication and synchronization. Report the source revision, input path under `runs/`, output path under `logs/`, Slurm job IDs, bottleneck evidence, measured improvement and any outstanding check.

## Git commits

Create a Git commit only for a substantial, verified improvement, such as a working feature, a correctness fix, or a measured performance gain. Keep intermediate iterations in the working tree. Group the implementation, related tests, documentation, and formatting for the same improvement into one commit.

## Definition of done

For refactors, record a correctness and representative performance baseline before editing. Verify production imports, tests, examples, and benchmark entry points after moving code. For performance-related changes, retain matched before/after correctness and timing evidence with input sizes, dtypes, baseline and candidate settings, warmup, latency or throughput, numerical discrepancies, and relevant peak memory. Review dependencies across layers, stale private paths, package contents, documentation, and any limits on the actual validation.
