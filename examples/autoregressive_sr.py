"""Initialize an autoregressive state from short quimb DMRG and refine it with MinSR."""

import argparse

import numpy as np
import quimb.tensor as qtn  # pyright: ignore[reportMissingImports]
import torch

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import VMC
from nqs_torch.models import MPSRNN, RNN
from nqs_torch.objective import autoregressive_loss
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import AutoregressiveSampler
from nqs_torch.vqs import MCState

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--distill", action="store_true", help="transfer the MPS into a shared GRU")
args = parser.parse_args()
torch.manual_seed(42)

# A. Open Ising chain. Both Hamiltonians use spin operators S = Pauli / 2.
length = 8
driver = HamiltonianDriver()
driver.set_symmetry_groups()
driver.initialize_system(length)
basis = [(driver.Q(), 2)]
ops = {"": np.eye(2), "Z": np.diag([0.5, -0.5]), "X": np.array([[0, 0.5], [0.5, 0]])}
driver.ghamil = driver.get_custom_hamiltonian([basis] * length, [ops] * length)
bonds = [j for i in range(length - 1) for j in (i, i + 1)]
terms = driver.expr_builder().add_term("ZZ", bonds, -2.0).add_term("X", range(length), -2.0)
H = driver.get_hamiltonian(terms.finalize())

# B. Import a low-bond-dimension MPS. Optional distillation only uses sampled rows.
dmrg = qtn.DMRG2(
    qtn.MPO_ham_ising(length, j=-2.0, bx=2.0),
    bond_dims=2,
    p0=qtn.MPS_rand_state(length, 2, seed=32),
)
dmrg.solve(max_sweeps=2)
seed = MPSRNN(H.space, dmrg.state, edges=[(0, 3)])
sampler = AutoregressiveSampler(H.space, method="tree")
if args.distill:
    rows = MCState(seed, sampler, n_samples=8192, seed=73).sample().configurations
    with torch.no_grad():
        coefficients = seed(rows).exp()
    model = RNN(H.space, hidden_size=16)
    fit = torch.optim.Adam(model.parameters(), lr=0.005)
    for _ in range(100):
        fit.zero_grad()
        autoregressive_loss(model, rows, coefficients).backward()
        fit.step()
else:
    model = seed

# C. Ramp up the amplitude step while keeping the phase target speed fixed.
state = MCState(model, sampler, n_samples=4096, seed=74)
sgd = torch.optim.SGD(model.parameters(), lr=0.05)
vmc = VMC(H, state=state, optimizer=sgd)
for step in range(100):
    ramp = 0.25 + 0.75 * min(step / 25, 1.0)
    sgd.param_groups[0]["lr"] = 0.05 * ramp
    vmc.preconditioner = MinSR(diag_shift=1e-3, phase_scale=2 / ramp)
    vmc.step(diagnostics=False)
print(f"DMRG seed {dmrg.energy.real:.8f}, sampled VMC energy {state.expect(H).real:.8f}")
