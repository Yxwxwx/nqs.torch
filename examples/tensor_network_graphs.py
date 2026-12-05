"""Compute exact amplitudes and Rayleigh quotients for three different quimb graphs."""

import numpy as np
import quimb.tensor as qtn  # pyright: ignore[reportMissingImports]
import torch

from nqs_torch import HamiltonianDriver
from nqs_torch.models import TensorNetworkWavefunction
from nqs_torch.vqs import FullSumState


def main():
    driver = HamiltonianDriver()
    driver.set_symmetry_groups()
    driver.initialize_system(4)
    ops = {"": np.eye(2), "X": np.array([[0.0, 1.0], [1.0, 0.0]])}
    driver.ghamil = driver.get_custom_hamiltonian([[(driver.Q(), 2)]] * 4, [ops] * 4)
    h = driver.get_hamiltonian(driver.expr_builder().add_term("X", range(4), -1.0).finalize())
    rows = torch.tensor([[0, 0, 0, 0], [0, 1, 1, 0]])
    mps = qtn.MPS_rand_state(4, 2, dtype="complex128", seed=7)
    peps = qtn.PEPS.rand(2, 2, 2, dtype="complex128", seed=11)
    rng = np.random.default_rng(29)
    tree = qtn.TensorNetwork(
        [
            # quimb Tensor accepts arrays as well as the scalar in its inferred signature.
            qtn.Tensor(rng.normal(size=(2,) * 4), inds=("a", "b", "c", "d")),  # pyright: ignore[reportArgumentType]
            *(
                qtn.Tensor(rng.normal(size=(2, 2)), inds=(bond, f"s{i}"))  # pyright: ignore[reportArgumentType]
                for i, bond in enumerate("abcd")
            ),
        ]
    )
    for name, network, legs in (
        ("MPS", mps, mps.site_inds),
        ("tree", tree, tuple(f"s{i}" for i in range(4))),
        ("PEPS", peps, tuple(peps.site_ind(i, j) for i in range(2) for j in range(2))),
    ):
        model = TensorNetworkWavefunction(h.space, network, site_inds=legs, trainable=False)
        energy = FullSumState(h.space, model).expect(h)
        print(
            f"{name}  ψ = {model.amplitude(rows, log_scale=0).tolist()}  E = {energy.real.item():.8f}"
        )


if __name__ == "__main__":
    main()
