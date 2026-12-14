"""Jointly optimize attention and a fermionic PEPS on the 4 x 2 Hubbard benchmark."""

import argparse
import random

import numpy as np
import quimb.tensor as qtn  # pyright: ignore[reportMissingImports]
import symmray as sr  # pyright: ignore[reportMissingImports]
import torch

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import VMC
from nqs_torch.estimator import LocalEnergyEstimator
from nqs_torch.models import NeuralTensorNetwork
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import MetropolisSampler, SamplerState
from nqs_torch.sampler.rules import FermionExchangeRule
from nqs_torch.vqs import MCState

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--device", default="cpu")
parser.add_argument("--steps", type=int, default=5)
parser.add_argument("--samples", type=int, default=1024)
parser.add_argument("--seed", type=int, default=41)
parser.add_argument("--boundary-chi", type=int, help="truncate the PEPS boundary to this rank")
args = parser.parse_args()
random.seed(args.seed)
np.random.seed(args.seed)

shape = (4, 2)
t, u = 1.0, 8.0
n_sites = int(np.prod(shape))
n_up = n_down = 3

driver = HamiltonianDriver()
driver.set_symmetry_groups("U1Fermi", "U1")
Q = driver.Q
driver.initialize_system(n_sites=n_sites, target=Q(n_up + n_down, n_up - n_down))

# A. Define the local basis and operators in Fock order vacuum, up, down, up-down.
basis = [(Q(0, 0), 1), (Q(1, 1), 1), (Q(1, -1), 1), (Q(2, 0), 1)]
up = np.zeros((4, 4))
down = np.zeros((4, 4))
up[1, 0] = up[3, 2] = down[2, 0] = 1
down[3, 1] = -1
ops = {
    "": np.eye(4),
    "c": up,
    "d": up.T,
    "C": down,
    "D": down.T,
    "N": np.diag([0, 0, 0, 1]),
}
driver.ghamil = driver.get_custom_hamiltonian([basis] * n_sites, [ops] * n_sites)

# B. Count each nearest-neighbor bond once and add both hopping directions.
edges = sorted(qtn.edges_2d_square(*shape))
bonds = np.array([[np.ravel_multi_index(site, shape) for site in edge] for edge in edges])
directed = np.concatenate((bonds, bonds[:, ::-1])).ravel()
terms = driver.expr_builder()
terms.add_term("cd", directed, -t)
terms.add_term("CD", directed, -t)
terms.add_term("N", range(n_sites), u)
H = driver.get_hamiltonian(terms.finalize(fermionic_ops="cdCD"))

# C. Prepare a parity-preserving seed with quimb simple update.
peps = sr.PEPS_fermionic_rand("Z2", *shape, bond_dim=4, phys_dim=4, seed=args.seed)
gates = sr.ham_fermi_hubbard_from_edges("Z2", edges, t=t, U=u)
su = qtn.SimpleUpdate(
    peps,
    qtn.LocalHam2D(*shape, H2=gates),
    D=4,
    cutoff=0.0,
    ordering=edges,
    progbar=False,
    compute_energy_final=False,
)
for tau in (0.1, 0.05, 0.01):
    su.evolve(25, tau=tau)
tn = su.state
site_basis = []
for leg in tn.site_inds:
    tensor = next(tensor for tensor in tn if leg in tensor.inds)
    physical = tensor.data.indices[tensor.inds.index(leg)]
    # (parity, offset) for each of the four physical states above.
    site_basis.append([(physical.linearmap.index(q), 1) for q in ((0, 0), (1, 0), (1, 1), (0, 1))])
torch.manual_seed(args.seed)
model = NeuralTensorNetwork(
    H.space,
    tn,
    site_inds=tn.site_inds,
    site_basis=site_basis,
    device=args.device,
    boundary_chi=args.boundary_chi,
)

# D. One sweep visits every bond once. Keep the chains between parameter updates.
sweep = tuple(FermionExchangeRule(int(i), int(j)) for i, j in bonds)
sampler = MetropolisSampler(H.space, rule=sweep, n_chains=min(4096, args.samples), n_discard=20)
state = MCState(model, sampler, n_samples=args.samples, seed=args.seed, chunk_size=128)
estimator = LocalEnergyEstimator(chunk_size=4096)
optimizer = torch.optim.SGD(model.parameters(), lr=0.025)
vmc = VMC(
    H,
    state=state,
    estimator=estimator,
    optimizer=optimizer,
    preconditioner=MinSR(1e-3, memory_budget_bytes=8 << 30),
)
for step in range(args.steps):
    optimizer.param_groups[0]["lr"] = 0.025 - 0.02 * step / max(1, args.steps - 1)
    result = vmc.step(diagnostics=step % 50 == 0)
    if result.statistics is not None:
        assert isinstance(state.sampler_state, SamplerState)
        acceptance = state.sampler_state.acceptance_rate
        assert acceptance is not None
        print(f"Step {step}, E = {result.energy.real:.7f}, acceptance = {acceptance:.3f}")

# E. Evaluate the final parameters with fresh chains and a separate RNG stream.
evaluation = MCState(model, sampler, n_samples=args.samples, seed=args.seed + 1)
print(f"Final MC energy = {evaluation.expect(H, estimator=estimator).real.item():.7f}")
if args.boundary_chi is not None:
    assert isinstance(evaluation.sampler_state, SamplerState)
    loss = model.boundary_error(evaluation.sampler_state.configurations)
    print(f"Largest discarded fraction = {loss.max().item():.3g}")
