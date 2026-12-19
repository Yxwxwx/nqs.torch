# Block inverse power iteration

[简体中文](zh/ipi.md) · [Excited states](excited_states.md) · [Ising ring](../examples/ipi_tfim.py) · [Molecular singlet](../examples/ipi_molecular.py)

**Experimental.** Use IPI when you can initialize a known eigenstate or cluster and follow it along a sequence of Hamiltonians. A shift alone cannot identify a root. Check the result against an independent physical measurement, especially near crossings.

## Choose the equation

All three methods use `ExcitedVMC`. Match the state, objective and solver to the physical task.

| Task | State and sampling | Objective | Preconditioner |
|---|---|---|---|
| Lowest joint subspace | Multiple states, `NESMetropolis` tuples or `ExactSum` | `NES()` | `MinSR(diag_shift=1e-3)` |
| One state in a known window | One state, physical rows | `ShiftedTarget(omega)` | `MinSR(diag_shift=1e-3)` |
| Track an initialized branch or block | One or more states, physical rows with exact neighbors | `BlockIPI(shift="ritz")` or a fixed real shift | `IPISolver()` |

For a fixed Hamiltonian and an initialized model, one step looks like this.

```python
import torch
from nqs_torch.driver import ExcitedVMC
from nqs_torch.objective import BlockIPI
from nqs_torch.optimizer import IPISolver
from nqs_torch.sampler import ExactSum
from nqs_torch.vqs import MultiState

state = MultiState(H.space, model=model, sampling=ExactSum())
objective = BlockIPI(shift="ritz")
vmc = ExcitedVMC(
    H,
    state=state,
    objective=objective,
    preconditioner=IPISolver(),
    optimizer=torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1.0),
)
step = vmc.step()
current = objective.evaluate(H, state)
print(current.diagnostics["ritz_energies"], current.loss.sqrt())
```

The step record describes the incoming state. The second evaluation measures the new parameters and can draw another batch. At a wavefunction node, implement `amplitude(x, *, log_scale=0.0)` as the differentiable raw wavefunction times `exp(-log_scale)`. Exponentiating a singular log derivative loses the derivative at the node.

## What the step solves

The physical rows whiten the model columns to $Q$. Write $L=Q^\dagger HQ$ and $R=HQ-QL$. The horizontal tangent $T$ removes rotations and changes of column normalization. In real parameter coordinates the solver uses

$$
\operatorname{Re} T^\dagger [H(Td)-(Td)\Omega]
= -\operatorname{Re} T^\dagger R.
$$

A scalar shift sets $\Omega=\omega I$. The Ritz option uses the Hermitian part of $L$ at every step. The solver compresses the tangent by thin SVD. Exact sums preserve signed curvature, while sampled rows use a general SVD of the reduced operator. Plain SGD applies the step once. The validation tools add independent trial screening and an optional finite-step correction. A bare `vmc.step()` provides numerical rollback but cannot certify identity or guarantee a smaller residual.

`physical_energy` is the sum of the Ritz energies. `loss` is the mean squared column residual. The force is the half-gradient of the energy trace. A small linear-system defect or a small residual alone cannot rule out the wrong state.

## Run and size the examples

```sh
python examples/ipi_tfim.py
python examples/ipi_molecular.py
NQS_DEVICE=cuda python examples/ipi_molecular.py
```

The molecular example requires the `pyscf` extra. Both examples use FP64 and exact sums over 16 configurations. For $B$ global rows, $m$ columns and $p$ real parameters, the two real designs alone use $16 Bmp$ bytes, doubled for complex amplitudes. With 120 rows, three real columns and 7,352 parameters this lower bound is 40.4 MiB. Neighbor derivatives, SVD, the candidate map and transactional copies add to the peak. Each rank retains the global designs. Use `MultiState(..., memory=MemoryPolicy(budget_bytes=...))` from `nqs_torch.memory` to bound the workspace. An insufficient budget raises an error.

The [scalar transport paper](https://arxiv.org/abs/2510.15030v2) motivates the method. The molecular block equation, Ritz shift and trial controls are experimental extensions. The isolated author adapter uses its own log-derivative convention.
