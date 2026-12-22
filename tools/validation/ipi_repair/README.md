# Single-state electron–phonon IPI validation

These research commands require the Phase IV reference inputs in `plan/ipi-phase4`. The nested comparison also needs `plan/ipi-phase5-repair/backflow.py` and the original sealed Phase V checkpoints. Run from the workspace root in the locked environment. The package and public driver do not import this directory.

## What is varied

One state is represented by a sum of products of electronic and vibrational columns. The product rank counts internal channels. Each trajectory has one transported root. `factors.py` supplies the operators and symmetry blocks. The six-site adapter uses complete spin-adapted electronic coordinates. Two effective surfaces use small electronic readouts. Both require the full one-factor phonon basis.

* `network.py` uses restricted charge backflow with an initial output subtraction. A new channel has a nonzero right factor, zero amplitude and a live electronic differential. Each active signed phonon column has trainable coefficients in a common symmetry-projected frame.
* `frame.py` starts with the anchor, inertia witnesses and eight fixed random tanh hidden features with a positive envelope. It ranks projected operator images, commutators and residual features by residual overlap. The frame grows by at most 24 directions per correction, up to 640.
* `tangent.py` removes the channel gauge. Vibrational variations span the active electronic image times the frame. Electronic variations contribute only their reachable orthogonal complements. A dormant channel supplies the latter alone. The signed equation on that horizontal image is solved before a finite parameter update. The many-electron path uses projected MINRES and checks the resulting defect. One-dimensional electronic blocks use the original signed solver. Factored transport assumes real FP64. `dense.py` also checks complex amplitudes in real parameter coordinates.
* `iterate.py` constructs a target from the displacement, fits the factors by parity-resolved SVD and electronic Gauss–Newton, then verifies the realized state. Rejected attempts keep the original parameters and frame. An exact residual uses QR factors of the full action, including the component outside the current frame.
* `stochastic.py` proposes up to twelve tangent vectors by factored contractions. It estimates the signed equation with sampled bra rows and exact neighbors using `ipi_phase5.step.direction`. The pilot, solve, line search, energy and final verification use distinct draws. Importance weights use the full mixture. The check applies a three-standard-error margin to the squared residual with eight delete groups. It is a heuristic guard. Conditional on the proposed frame the direction is stochastic. Basis construction, finite fitting and some guards still use full factors.
* `judge.py` verifies seals, reconstructs the parameters, checks the accepted path and evaluates physical observables with independent ED. A stopped candidate scored at the final Hamiltonian cannot pass. Use path records to inspect its actual last accepted state.

## Reproduction

For a local CPU allocation, submit a shell script with the following body through `sbatch -c 1 --mem=8G -t 00:30:00 tools/cpu.sbatch bash SCRIPT`. Choose a fresh output directory. Each job runs one matched group and its independent verification in separate processes.

```bash
set -eu
root=logs/ipi_phase5_repair/replay
mod=tools.validation.ipi_repair
for target in gs opt0 opt1; do
    .venv/bin/python -m "$mod.trial" "$root" ppp "$target" dynamic 94213
done
.venv/bin/python -m "$mod.judge" "$root/dynamic-94213" ppp "$root/ed/dynamic-94213/ppp"
```

The other systems are `bedt` with targets `gs 16` and `pyra` with `0 6 9 18`. Controls are `static` (no further enrichment after the initial attempt), `linear` (electronic differential fixed at initialization), and `thin` (reduced electronic width). For the sampled version replace the loop body with the following command, and pass `"$root/balanced-95311"` as the judge input.

```bash
.venv/bin/python -m "$mod.stochastic" "$root" "$target" balanced 95311 8192 ppp
```

Use `factor` for the comparison proposal. All rows in a group must use the same arm and seed. For the legacy fork use one CUDA allocation per branch. Create an empty result directory, run the two commands in order and retain the seal.

```bash
.venv/bin/python -m tools.validation.ipi_repair.fork "$checkpoint" K "$result"
.venv/bin/python -m tools.validation.ipi_repair.fork "$checkpoint" K "$result" --judge
```

The branches are `old D K 91121 91139 91157`. Each numerical seed replaces the added commutator columns with parity-matched random directions. The fork uses the archived input state and the existing C1 controller. Do not pool these experiments with the original registered Phase V results.
