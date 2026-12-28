"""Train an autoregressive wavefunction (Transformer, RNN, or MPSRNN) on a TFIM ring.

    python examples/autoregressive_vmc.py --model transformer
    python examples/autoregressive_vmc.py --model rnn
    python examples/autoregressive_vmc.py --model mps-rnn

``--model mps-rnn`` requires ``pip install 'nqs-torch[tensor-network]'``. Draws exact
autocorrelation-free Born samples via ``AutoregressiveSampler(method="tree")``.
"""

import argparse

import numpy as np
import torch

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import VMC
from nqs_torch.logging import ConsoleLogger
from nqs_torch.models import MPSRNN, RNN, Transformer
from nqs_torch.sampler import AutoregressiveSampler
from nqs_torch.vqs import MCState


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("transformer", "rnn", "mps-rnn"), default="transformer")
    args = parser.parse_args()
    torch.manual_seed(42)

    # A. Build a 6-site periodic transverse-field Ising Hamiltonian.
    length = 6
    driver = HamiltonianDriver()
    driver.set_symmetry_groups()
    driver.initialize_system(length)
    basis = [(driver.Q(), 2)]
    ops = {"": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Z": np.diag([1, -1])}
    driver.ghamil = driver.get_custom_hamiltonian([basis] * length, [ops] * length)
    bonds = [j for i in range(length) for j in (i, (i + 1) % length)]
    terms = driver.expr_builder().add_term("ZZ", bonds, -0.5).add_term("X", range(length), -1.0)
    H = driver.get_hamiltonian(terms.finalize())

    # B. Select an autoregressive decoder and draw exact Born samples via counted-tree sampling.
    if args.model == "rnn":
        model = RNN(H.space, hidden_size=32, complex_phase=False)
    elif args.model == "mps-rnn":
        import quimb.tensor as qtn  # pyright: ignore[reportMissingImports]

        mps = qtn.MPS_rand_state(length, 4, seed=42)
        mps.apply_to_arrays(abs)
        model = MPSRNN(H.space, mps, edges=[(0, 3)])
    else:
        model = Transformer(H.space, d_model=16, n_heads=2, n_layers=2, dim_feedforward=32)

    sampler = AutoregressiveSampler(H.space, method="tree")
    state = MCState(sampler, model, n_samples=256, seed=73)
    vmc = VMC(H, state=state, optimizer=torch.optim.Adam(model.parameters(), lr=0.01))
    step = vmc.run(10, log=ConsoleLogger(), log_every=5)

    # C. Compare the final Monte Carlo estimate with the exact ground-state eigenvalue.
    assert step is not None and step.statistics is not None
    exact = H.diagonalize(k=1, representation="dense").eigenvalues.item()
    print(
        f"Model {args.model}   VMC {step.energy.real:.8f} ± {step.statistics.standard_error:.2g}   "
        f"ED {exact:.8f}"
    )


if __name__ == "__main__":
    main()
