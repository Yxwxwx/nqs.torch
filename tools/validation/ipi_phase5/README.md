# Single-state vibronic inverse iteration

This directory contains research validation programs. They leave the training
defaults unchanged. [The one-mode dimer](../../../examples/ipi_vibronic.py) runs
without the research inputs and uses one physical column of `MultiState` with
`ExcitedVMC`, `BlockIPI` and `IPISolver`.

## Scope

The six-site PPP–Peierls chart uses real FP64 amplitudes, three electrons
per spin, five bonds and six truncated oscillators. `Vibronic.forward`
takes int64 rows with six electronic sites followed by the phonon numbers
and returns **signed amplitudes** in interleaved order. Its internal rows
use all alpha orbitals first. The two orbital groups and CG coefficients
give one spin singlet. The scalar, tagged-bond and conditional orbital
branches act on the same state. The optional quadratic bond features
are a development ablation. The dimer and pyrazine have separate charts.

The signed correction solves the projected equation in a whitened tangent.
A sampled equation uses the actual nonsymmetric matrix. The retraction
fits the proposed physical displacement using the same quadrature.
An independent panel screens the step. Fresh fixed-energy panels and a
partial inertia test guard each segment. The confidence margin is empirical.
Time-step doubling checks consistency and cannot prove root identity.
Treat stopped states scored at full coupling as diagnostics.

## Running a development case

Use the locked environment from the repository root in a Slurm allocation.
The separately supplied research inputs are required under
`plan/ipi-phase4` and `plan/ipi-phase5`. The SHA-256 digests of their
`SHA256SUMS` files are respectively
`512be270b4012e351c636802ab1eba3b679d1c967f37af97a8c864474268c110` and
`99e72015e42f98a52526d1a8e77a6ee4f842863acb0e0ba7a098d326bdb40829`.
Keep the original inputs read-only.

```bash
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
base=tools.validation.ipi_phase5
pack=plan/ipi-phase5
out=logs/ipi_phase5/replication
python -B "$pack/verify.py"
bash "$pack/replay.sh" smoke
python -m "$base.audit" cpu 1
python -m "$base.audit" cuda 2 --target opt1
python -m "$base.run" "$pack/protocol/matrix.csv" "$out/train" V024 V022 V023
```

Use a fresh output tree. For a restart test, run a single ID with
`--pause 1`, then repeat that ID with `--resume`. Committed state and
elapsed time are carried forward. A completed seal refuses further writes.
Run the following in **separate processes** after all three seals exist.

```bash
python -m "$base.judge" "$out/score" "$out/train"/V02{2,3,4}
python -m "$base.replay" "$out/train"/V02{2,3,4}
python -m "$base.coverage" "$out/coverage" "$out/train"/V02{2,3,4}
```

`calibrate` and its separate `--judge` mode compare frozen MC predictions
against exact sums. `holdout` checks the initial derivative and Hamiltonian
action on raw centers, neighbors, symmetry partners and unseen rows.
`small` runs the six negative controls. `formal` requires a precommitted
experiment manifest and its SHA-256 digest. It checks the stack, input
hashes, model, controller, seed and budget before training. For an archived
experiment, use the exact archived source bundle. The checked-out code
can contain subsequent fixes to offline reconstruction. `small_judge`,
`budget` and `summary` operate on the sealed run directory.
