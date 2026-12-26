"""Train equal-weight singlets with Born tuples and evaluate a fresh physical sample.

    torchrun --standalone --nproc-per-node=2 examples/marginal_nes.py --steps 25
    torchrun --standalone --nproc-per-node=2 examples/marginal_nes.py --input FCIDUMP \
        --steps 4000 --chains 192 --width 192 --sets 4 --threshold 0.01 --draws 512

The default is a half-filled four-site Hubbard chain. FCIDUMP import needs PySCF.
Alternatively use an NPZ with real spatial integrals h, g in chemist notation,
an optional scalar ecore, and either a scalar nelec or --electrons.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from nqs_torch import HamiltonianDriver
from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import ExcitedVMC
from nqs_torch.estimator import estimate_subspace
from nqs_torch.models import SpinAdaptedNNBF, StateCollection
from nqs_torch.objective import NES
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import ExactSum, GuidedMixture, NESMetropolis
from nqs_torch.sampler.rules import CompositeRule, SpinExchangeRule, UniformExcitationRule
from nqs_torch.vqs import MultiState


def integrals(path, electrons):
    if path is None:
        h = -np.diag(np.ones(3), 1)
        g = np.zeros((4,) * 4)
        i = np.arange(4)
        g[i, i, i, i] = 4.0
        return h + h.T, g, 4, 0.0
    if path.suffix.lower() == ".npz":
        with np.load(path) as data:
            ne = int(data["nelec"]) if "nelec" in data else electrons
            if ne is None:
                raise ValueError("specify --electrons for an NPZ without nelec")
            return data["h"], data["g"], ne, float(data.get("ecore", 0.0))
    from pyscf.tools.fcidump import read

    data = read(str(path))
    if data["MS2"] != 0:
        raise ValueError("choose a zero spin projection FCIDUMP")
    return data["H1"], data["H2"], data["NELEC"], data.get("ECORE", 0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--electrons", type=int)
    parser.add_argument("--states", type=int, default=3)
    parser.add_argument("--chains", type=int, default=48, help="tuple chains per rank")
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--sets", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=0.0025)
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--draws", type=int, default=256)
    parser.add_argument("--audit-samples", type=int, default=8192)
    args = parser.parse_args()
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    if "RANK" in os.environ:
        dist.init_process_group("nccl" if cuda else "gloo")
    parallel = SampleParallel(dist.group.WORLD)
    h, g, ne, core = integrals(args.input, args.electrons)
    if ne % 2 or not 0 < ne < 2 * len(h) or args.steps < 1 or args.states < 1:
        raise ValueError("use an even, partially filled sector and positive steps and states")
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(len(h), target=driver.Q(ne, 0))
    H = driver.get_qc_hamiltonian(h1e=h, g2e=g, ecore=core)
    torch.manual_seed(args.seed)
    family = StateCollection(
        [
            SpinAdaptedNNBF(
                H.space,
                two_s=0,
                hidden_sizes=(args.width,),
                n_orbital_sets=args.sets,
                decomposition="singlet_quadrature",
            )
            for _ in range(args.states)
        ]
    ).to("cuda" if cuda else "cpu")
    family.cuda_graph_safe = True
    moves = CompositeRule(
        (UniformExcitationRule(include_doubles=False), SpinExchangeRule()),
        probabilities=(0.85, 0.15),
    )
    sampler = NESMetropolis(
        mode="born",
        rule=moves,
        replica_order="random",
        guide_jump_prob=0.0,
        n_chains=args.chains,
        n_discard=256,
        n_rethermalize=16,
    )
    action = dict(
        action_method="systematic", action_threshold=args.threshold, action_draws=args.draws
    )
    state = MultiState(
        H.space,
        model=family,
        sampling=sampler,
        n_samples=parallel.size * args.chains,
        seed=args.seed + 1,
        parallel=parallel,
        **action,
    )
    optimizer = torch.optim.AdamW(family.parameters(), lr=args.lr, weight_decay=0.0, eps=2e-8)
    loop = ExcitedVMC(
        H,
        state=state,
        objective=NES(born_estimator="marginal"),
        optimizer=optimizer,
        preconditioner=MinSR(diag_shift=0.01, memory_budget_bytes="auto"),
    )
    for step in range(1, args.steps + 1):
        t = max(0.0, step / args.steps - 0.4) / 0.6
        optimizer.param_groups[0]["lr"] = args.lr * 0.03**t
        record = loop.step()
        if parallel.rank == 0 and (step in (1, args.steps) or step % 100 == 0):
            print(
                "update",
                record.iteration,
                "sampled trace",
                record.loss,
                "solve residual",
                record.solver_residual,
                flush=True,
            )

    # The training trace cannot resolve physical roots. Use independent rows and RNG.
    exact = args.input is None
    physical = (
        ExactSum()
        if exact
        else GuidedMixture(rule=moves, guide_jump_prob=0.0, n_chains=args.chains, n_discard=512)
    )
    estimate = estimate_subspace(
        H,
        states=family,
        sampling=physical,
        measure_spin=True,
        parallel=parallel,
        require_full_rank=True,
        n_samples=None if exact else args.audit_samples,
        seed=args.seed + 2,
        **({} if exact else action),
    )
    if parallel.rank == 0:
        e = estimate.energies
        print("Ritz energies (Eh)", e.tolist())
        print("Excitation gaps (mEh)", ((e[1:] - e[0]) * 1000).tolist())
        print("S²", estimate.spin_squared.tolist())
        if not exact:
            print(
                "Independent MC estimate. Increase sampling and check uncertainty before drawing conclusions."
            )
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
