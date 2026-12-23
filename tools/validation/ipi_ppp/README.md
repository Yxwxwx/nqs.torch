# Single-state Peierls transport diagnostics

These are development experiments. The installed library provides the optional
Schmidt analysis, residual scoring, factor mixing, local oscillator and charge
layers, and independent coupling coordinates. The production solver and its
stopping rules are unchanged.

## Small independent checks

From a locked checkout with the existing CPU Slurm wrapper, run

```bash
mkdir -p logs/ipi_ppp_repair
sbatch -c 4 tools/cpu.sbatch .venv/bin/python -m pytest -q tests/vmc/test_ipi_ppp_repair.py
sbatch -c 4 tools/cpu.sbatch .venv/bin/python tools/validation/ipi_ppp/small_ed.py
```

The tests cover occupation conventions, the free one-phonon response, exact
small-chain bra rows, complex quadrature, zero amplitudes, and rank selection.
The four-site calculation checks the optical sector along the path. The separate
`reference.py` evaluator needs the historical six-site states and DMRG records.

## Replaying a large-chain experiment

The two labels `gs` and `opt` select different singlet seeds. Each run has one
physical ket. The old training snapshots, decoder modules, pilot maps and
checkpoints are experiment inputs outside Git. Use only trusted local archives.
Do not run different experiments in one output directory.

1. Use `logs/ipi_ppp_repair/sai/jobs.tsv` to find the job, tag and command. The
   first command word is the fixture name. Check the tag archive and fixture
   against their SHA-256 manifests in `runs/ipi_ppp_repair`. Preserve that
   version of the decoder and source together.
2. In a fresh job-private directory extract the tag archive. Create `out/`
   and extract the corresponding fixture (`gs.tgz` or `opt.tgz`) into
   `snapshot/`. Run `sha256sum -c --quiet SHA256SUMS`. Use the remaining
   command words with the single-GPU Slurm wrapper and the recorded locked
   environment. The archived `vjob` performs these steps. Use a new job name
   and output root for any repeat.
3. The early checkpoints in `recover.py` include the frozen zero and second
   correction states. `geometry.py` measures four weighted residual sectors.
   `calibration.py` tests free-anchor coverage. `pilot.py` generates candidate
   maps for `trial.py`, `complement.py` and `carriers.py`. Keep selection,
   solving, fitting and held-out evaluation on disjoint streams.
4. `retained.py` compares signed and energy updates. `split.py` tests three
   independent couplings. `adaptive.py` examines rank changes at later parents.
   `continuation.py` and `lift.py` perform bounded coarse/fine advances with
   rollback. `recheck.py` takes the target, parent job and a fresh integer seed.
   Supply that job's log and last sealed step in
   `runs/ipi_ppp_repair/validation/<job>/`, plus `before.pt` for lifted states.
5. After retrieving all artifacts, run
   `sbatch -c 4 tools/cpu.sbatch .venv/bin/python -m tools.validation.ipi_ppp.audit`
   on the evidence tree. It checks job receipts, physical acceptance, restored
   state hashes and the two independent held-out row sums. Times in the event
   logs are cumulative. A local pass at intermediate coupling gives no spectral
   ordering or optical gap at full coupling.

## Independent ground state

The ground state uses energy minimization at the final Hamiltonian. For a
matched cold start use `split.py gs direct 144`. This defaults to energy SR and
constructs no IPI driver. Explicit modes remain available for archived comparisons.
The first six updates
produce `leg1.pt` and `log.json`. Stage those two artifacts under
`runs/ipi_ppp_repair/validation/<job>/` and use
`ground.py gs <job> 24` to continue to a total of 24 steps. This is a fixed
development budget. It preserves the sample cursor and uses no excited-state
weights, shift or signed solve. The independent energy and physical residual
are measured after sealing. Combining the two state estimates to infer an
optical transition requires independently validated endpoints at the same
physical Hamiltonian.
