"""Attempt one single-state IPI interval on a 30-site PPP–Peierls chain."""

import torch

from nqs_torch.driver import ProductPolicy, VibronicPath
from nqs_torch.hamiltonian.vibronic import PeierlsChain
from nqs_torch.models.vibronic import orbital_frame, peierls_state
from nqs_torch.sampler.vibronic import DeterminantGuide, ProductPanels, stencil_guide

device = "cuda" if torch.cuda.is_available() else "cpu"
chain = PeierlsChain(30, nmax=2, device=device)
path = VibronicPath(chain)
model = peierls_state(
    chain.n,
    chain.levels,
    width=24,
    optical=True,
    device=device,
    seed=73,
    phonon_to_hopping=chain.omega / chain.t,
)

# The two independent proposals include support beyond the physical nodes.
electrons = DeterminantGuide(orbital_frame(chain.n, device=device), optical=True)
phonons = stencil_guide(model.vibration.products, reflect=True, pair=True)
samples = ProductPanels(electrons, phonons, count=512, seed=74)
driver = path.driver(model, samples)

# Target 0 denotes the lowest optical branch. Check the first interval only.
result = driver.transport(
    path=path,
    target=(0,),
    policy=ProductPolicy(tolerance=0.004, backend="pools", width=12, corrections=1),
    max_attempts=1,
)
print(f"Accepted {result.accepted}/{result.attempts} intervals, τ = {result.coordinate:.6f}")
print(result.reason, "Residual at the retained point (eV)", result.estimates["rho"])
