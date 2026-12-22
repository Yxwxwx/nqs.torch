# Single-state vibronic IPI validation

For a self-contained calculation, run [the one-mode dimer](../../../examples/ipi_vibronic.py).
It uses scalar signed amplitudes, including derivatives at nodes. Each call transports
one state. Only the final check uses ED.

## Reproduce the study

The validation programs also require the frozen research input directory
`plan/ipi-phase4` (SHA-256 of `SHA256SUMS` is
`512be270b4012e351c636802ab1eba3b679d1c967f37af97a8c864474268c110`).
The directory is supplied separately. It contains independent Hamiltonian,
basis, feature and reference implementations. Keep its contents read-only.
Use the locked environment, FP64, one CPU thread and a new output directory.
Run the commands inside the appropriate Slurm allocation from the repository root.
Keep the same output tree across jobs.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
base=tools.validation.ipi_phase4
dest=logs/ipi_phase4/replication
(cd plan/ipi-phase4 && sha256sum -c SHA256SUMS && python -B verify.py)
for seed in 12031 12037 12041; do
    for suite in dimer pyrazine polymer; do
        python -m "$base.run" "$dest/train" "$suite" "$seed"
    done
done
# One CUDA device per job. Use the same BLAS stack for orbital fits and replay.
for seed in 12031 12037 12041; do
    python -m "$base.run" "$dest/train" orbitals "$seed"
done
mkdir -p out "$dest/replay"
python -m "$base.native"
python -m "$base.replay" "$dest/train" "$dest/replay"
for system in bedt pyra ppp; do
    python -m "$base.judge" "$dest" "$system"
done
python -m "$base.summary" "$dest" "$dest"
```

## Interpretation

For a normalized state q, let E be its Rayleigh quotient, r = Hq − Eq
and J its horizontal Jacobian. The physical displacement uses the solution
of Jᵀ(H − E)J d = −Jᵀr. The optimizer subtracts its input, so the standalone
loops negate the direction returned by IPISolver. Retain both curvature signs.
The local slope of the squared residual is 2 rᵀ(H − E)Jd. A small projected
defect does not bound this slope.

* **BEDT–TTF** uses joint parity and an anchored embedding network. The core
  is deterministic. Tail sampling draws uniformly without replacement and
  gives each draw weight tail size / draw count. Fit, step selection and veto
  use separate streams. The one-hop stencil includes nodes. The subsequent
  full-space measurements have no influence on training. The double-mode
  hopping path was chosen with the development spectrum available.
* **Pyrazine** freezes the displaced-frame propagation map for each trial.
  Whiten the weighted overlap by Cholesky, solve the signed problem and refit
  the normalized tangent prediction. Projected inertia is a local safeguard.
  Tail sampling approximates only quadrature. Propagation still visits the
  full truncated basis. The independent judge uses the original oscillator frame.
* **PPP–Peierls** compares readout-space MINRES for fixed or learned DVR
  features with separate phonon-conditioned spin-adapted determinant runs.
  The latter use signed scalar modulation and/or a decoupled first-order
  response. Both families enumerate the small physical problem. The 256 draws
  in the DVR experiment affect only hidden-feature fitting. Store the CSF
  frame with every coordinate checkpoint because null-space bases can rotate.

The native integration probe takes a real ExcitedVMC step per target using
one column of BlockIPI. The full comparison uses specialized validation
loops. `protocol.json` records the original registration, including its
initial resource assumption. Retain subsequent resource authorizations in
the run directory. The executable thresholds remain fixed.

`steps.json` retains attempts, times and diagnostics. `state.npz` holds the
parameters and states. Verify `seal.json` before scoring. All root indices
are zero-based within the indicated sector. Read `passed` together with
`endpoint`, `dominant`, fidelity F, the full residual and transition error.
A nonendpoint's H(1) numbers are diagnostic. A matched ground state is
required for transition certification. ESS describes quadrature weights,
not Markov-chain mixing. Times include in-memory checkpoints and diagnostics,
exclude final serialization and are separate from Slurm elapsed time.
