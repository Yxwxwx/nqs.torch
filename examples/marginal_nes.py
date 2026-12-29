"""Train equal-weight states of fixed total spin with marginal Born tuples and audit on fresh physical samples.

    python examples/marginal_nes.py --steps 25
    python examples/marginal_nes.py --two-s 2 --steps 3
    torchrun --standalone --nproc-per-node=2 examples/marginal_nes.py --steps 25
    torchrun --standalone --nproc-per-node=2 examples/marginal_nes.py --input FCIDUMP \
        --steps 4000 --chains 384 --width 512 --sets 4 --threshold 0.004 --draws 1024 \
        --orbital-init --warmup 1024 --rethermalize 12 --lr 0.002 \
        --final-lr-factor 0.02 --final-shift 0.0003

The default is a half-filled four-site Hubbard chain (no extra dependencies).
``FCIDUMP`` import requires ``pip install 'nqs-torch[pyscf]'``. Alternatively pass an
``.npz`` with real spatial integrals ``h``, ``g`` in chemist notation, an optional scalar
``ecore``, and either a scalar ``nelec`` or ``--electrons``.
"""

import argparse
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from nqs_torch import HamiltonianDriver
from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import ExcitedVMC
from nqs_torch.models import SpinAdaptedNNBF, StateCollection
from nqs_torch.objective import NES
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import ExactSum, GuidedMixture, NESMetropolis
from nqs_torch.sampler.rules import CompositeRule, SpinExchangeRule, UniformExcitationRule
from nqs_torch.vqs import MultiState


def integrals(path, electrons, two_sz):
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
    from pyscf.ao2mo import restore
    from pyscf.tools.fcidump import read

    data = read(str(path))
    if data["MS2"] not in (0, two_sz):
        raise ValueError("choose a spin-free FCIDUMP with MS2=0 or the requested projection")
    g = restore(1, data["H2"], data["NORB"])
    return data["H1"], g, data["NELEC"], data.get("ECORE", 0.0)


@torch.no_grad()
def open_shell_orbitals(h, g, ne):
    """Localize the maximum-spin open shell and split it by exchange coupling."""
    n = len(h)
    if h.shape != (n, n) or g.shape != (n,) * 4 or h.is_complex() or g.is_complex():
        raise ValueError("orbital initialization requires dense real chemist integrals")
    eye = torch.eye(n, device=h.device, dtype=h.dtype)
    # Above half filling the alpha density is the identity. Solve for beta.
    holes = ne > n
    count = ne - n if holes else ne
    core = h + torch.einsum("pqrr->pq", g) if holes else h

    def project(fock):
        c = torch.linalg.eigh(fock).eigenvectors[:, :count]
        return c @ c.T

    p = project(core)
    for _ in range(512):
        f = core + torch.einsum("pqrs,rs->pq", g, p) - torch.einsum("prqs,rs->pq", g, p)
        updated = project(f)
        if (updated - p).norm() < 1e-11:
            break
        p = 0.55 * p + 0.45 * updated
    else:
        raise RuntimeError("maximum-spin SCF did not converge, omit --orbital-init")

    # Pivoted Cholesky chooses independent anchors. The polar factor preserves
    # the two complementary spaces while staying close to the original basis.
    density = eye + updated if holes else updated
    c = torch.linalg.eigh(density).eigenvectors[:, -count:]
    projector = c @ c.T
    residual = projector.clone()
    selected = torch.zeros(n, dtype=h.dtype, device=h.device)
    for _ in range(count):
        j = residual.diagonal().argmax()
        column = residual[:, j].clone()
        residual -= torch.outer(column, column) / residual[j, j]
        selected[j] = 1
    u, d, vh = torch.linalg.svd(projector * selected + (eye - projector) * (1 - selected))
    if d.min() < 1e-10:
        raise ValueError("linearly dependent anchor orbitals")
    basis = u @ vh
    order = (basis.T @ density @ basis).diagonal().argsort(descending=not holes)
    active = basis[:, order[: min(ne, 2 * n - ne)]]
    exchange = torch.einsum("pqrs,pi,qj,ri,sj->ij", g, active, active, active, active)
    laplacian = torch.diag(exchange.sum(1)) - exchange
    v = torch.linalg.eigh(laplacian).eigenvectors[:, 1]
    v = v * v[v.abs().argmax()].sign()
    return active[:, v.argsort()].contiguous()


@torch.no_grad()
def seed_backflow(family, h, g, ne):
    device = next(family.parameters()).device
    orbitals = open_shell_orbitals(
        torch.as_tensor(h, device=device).double(), torch.as_tensor(g, device=device).double(), ne
    )
    if dist.is_initialized():
        dist.broadcast(orbitals, src=0)
    for head in family.states:
        layer = head.backbone[-2]
        layer.weight.mul_(0.2)
        layer.bias.mul_(0.2).view(-1, *orbitals.shape).add_(orbitals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--electrons", type=int)
    parser.add_argument("--states", type=int, default=3)
    parser.add_argument("--two-s", type=int, default=0, help="target 2S, e.g. 2 for triplets")
    parser.add_argument("--two-sz", type=int, help="target 2M, defaults to 2S")
    parser.add_argument("--chains", type=int, default=48, help="tuple chains per rank")
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument(
        "--orbital-init",
        action="store_true",
        help="seed the default backbone from exchange-grouped high-spin orbitals",
    )
    parser.add_argument("--warmup", type=int, default=256)
    parser.add_argument("--rethermalize", type=int, default=12)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--sets", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--sampling-seed", type=int, help="independent seed for the physical chains"
    )
    parser.add_argument("--lr", type=float, default=0.0025)
    parser.add_argument(
        "--decay-start",
        type=float,
        default=0.4,
        help="fraction of training before LR and shift decay",
    )
    parser.add_argument("--final-lr-factor", type=float, default=0.03)
    parser.add_argument("--final-shift", type=float, default=0.01)
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--draws", type=int, default=256)
    parser.add_argument(
        "--weak-at",
        action="append",
        nargs=3,
        metavar=("STEP", "THRESHOLD", "DRAWS"),
        help="change the weak-edge budget before this update, repeat in increasing order",
    )
    parser.add_argument(
        "--adaptive-draws",
        action="store_true",
        help="allocate more weak draws to small physical amplitudes during training",
    )
    parser.add_argument("--audit-samples", type=int, default=8192)
    args = parser.parse_args()
    if not 0 <= args.decay_start < 1:
        parser.error("use a decay start in [0, 1)")
    schedule = {}
    for stage in args.weak_at or ():
        try:
            step, threshold, draws = int(stage[0]), float(stage[1]), int(stage[2])
        except ValueError:
            parser.error("expected --weak-at STEP THRESHOLD DRAWS")
        if not max(schedule, default=1) < step <= args.steps:
            parser.error("weak stages must increase strictly from update 2 through --steps")
        if not 0 <= threshold < float("inf") or draws < 1:
            parser.error("each weak stage needs a finite nonnegative threshold and positive draws")
        schedule[step] = (threshold, draws)
    if not 0 < args.final_lr_factor <= 1 or not 0 < args.final_shift < float("inf"):
        parser.error("use a final LR factor in (0, 1] and a finite positive final shift")
    sampling_seed = args.seed + args.states if args.sampling_seed is None else args.sampling_seed
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    if "RANK" in os.environ:
        dist.init_process_group("nccl" if cuda else "gloo")
    parallel = SampleParallel(dist.group.WORLD)
    # A. Compile the physical sector. Hole projection is handled by the model.
    two_sz = args.two_s if args.two_sz is None else args.two_sz
    h, g, ne, core = integrals(args.input, args.electrons, two_sz)
    if not 0 < ne < 2 * len(h) or args.steps < 1 or args.states < 1:
        raise ValueError("use a partially filled sector and positive steps and states")
    if (
        (ne - two_sz) % 2
        or (ne - args.two_s) % 2
        or not abs(two_sz) <= args.two_s <= min(ne, 2 * len(h) - ne)
    ):
        parser.error("incompatible particle count, total spin or spin projection")
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(len(h), target=driver.Q(ne, two_sz))
    H = driver.get_qc_hamiltonian(h1e=h, g2e=g, ecore=core)

    # B. Use the original singlet plan at S=0 and real Gauss-Jacobi products at higher spin.
    heads = []
    for i in range(args.states):
        torch.manual_seed(args.seed + i)
        heads.append(
            SpinAdaptedNNBF(
                H.space,
                two_s=args.two_s,
                hidden_sizes=(args.width,),
                n_orbital_sets=args.sets,
                decomposition="spin_quadrature" if args.two_s else "singlet_quadrature",
                memory_budget_bytes=4 << 30 if cuda else None,
            )
        )
    family = StateCollection(heads).to("cuda" if cuda else "cpu")
    if args.orbital_init:
        if np.iscomplexobj(h) or np.iscomplexobj(g):
            raise ValueError("--orbital-init requires real integrals")
        seed_backflow(family, h, g, ne)
    family.cuda_graph_safe = True
    moves = CompositeRule(
        (UniformExcitationRule(include_doubles=False), SpinExchangeRule()),
        probabilities=(0.9, 0.1),
    )
    sampler = NESMetropolis(
        mode="born",
        rule=moves,
        replica_order="random",
        guide_jump_prob=0.0,
        n_chains=args.chains,
        n_discard=args.warmup,
        n_rethermalize=args.rethermalize,
    )
    state = MultiState(
        H.space,
        model=family,
        sampling=sampler,
        n_samples=parallel.size * args.chains,
        seed=sampling_seed,
        parallel=parallel,
        action_method="systematic",
        action_threshold=args.threshold,
        action_draws=args.draws,
    )
    # C. Optimize the equal-weight NES trace with marginal Born row expectations.
    optimizer = torch.optim.AdamW(family.parameters(), lr=args.lr, weight_decay=0.0, eps=2e-8)
    solver = MinSR(diag_shift=0.01)
    loop = ExcitedVMC(
        H,
        state=state,
        objective=NES(born_estimator="marginal", adaptive_draws=args.adaptive_draws),
        optimizer=optimizer,
        preconditioner=solver,
    )
    for step in range(1, args.steps + 1):
        if step in schedule:
            state.action_threshold, state.action_draws = schedule[step]
        t = max(0.0, step / args.steps - args.decay_start) / (1.0 - args.decay_start)
        optimizer.param_groups[0]["lr"] = args.lr * args.final_lr_factor**t
        if args.final_shift != solver.diag_shift:
            shift = solver.diag_shift * (args.final_shift / solver.diag_shift) ** t
            loop.preconditioner = replace(solver, diag_shift=shift)
        record = loop.step()
        if parallel.rank == 0 and (step in (1, args.steps) or step % 100 == 0):
            print(
                f"Update {record.iteration:4d}   sampled trace {record.loss:+.8f} Eh   "
                f"MinSR residual {record.solver_residual:.2e}",
                flush=True,
            )

    # D. Resolve physical roots on independent physical samples and an isolated RNG stream.
    exact = args.input is None
    physical = (
        ExactSum() if exact else GuidedMixture(rule=moves, guide_jump_prob=0.0, n_discard=512)
    )
    report = loop.audit(
        sampling=physical,
        measure_spin=True,
        require_full_rank=True,
        n_samples=None if exact else args.audit_samples,
        # Each training rank already uses two consecutive seeds.
        seed=sampling_seed + 2 * parallel.size,
        action_method="exact" if exact else "systematic",
        action_threshold=0.0 if exact else state.action_threshold,
        action_draws=state.action_draws,
    )
    if parallel.rank == 0:
        estimate = report.estimate
        e = estimate.energies
        gaps_meh = ((e[1:] - e[0]) * 1000).tolist()
        assert estimate.spin_squared is not None
        for i, (e_i, s2_i) in enumerate(zip(e.tolist(), estimate.spin_squared.tolist())):
            gap_str = "0.000 mEh" if i == 0 else f"{gaps_meh[i - 1]:+.3f} mEh"
            print(f"Root {i}   Ritz {e_i:+.8f} Eh   gap {gap_str:>11s}   <S²> {s2_i:.3g}")
        if report.half_widths is not None and not exact:
            print(
                "Joint 95% half widths in mEh (roots then gaps)",
                (1000 * report.half_widths).tolist(),
            )
        if report.issues:
            print("Audit diagnostics", report.issues)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
