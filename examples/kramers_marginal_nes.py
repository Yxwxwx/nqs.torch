"""Odd electrons in adjacent spinors. Run the independent MC readout after fitting.

    python examples/kramers_marginal_nes.py --steps 2 --audit quick
    torchrun --standalone --nproc-per-node=2 examples/kramers_marginal_nes.py --steps 160 --audit full
    python examples/kramers_marginal_nes.py --h2s 4 --steps 120 --audit full
    python examples/kramers_marginal_nes.py --input H2S-5-1.npz --steps 10 --no-ed

    python examples/kramers_marginal_nes.py --shape-solver self_dual --fit-multiplier 2
    python examples/kramers_marginal_nes.py --sampler i2 --checkpoint run.h5
    python examples/kramers_marginal_nes.py --sampler i2 --audit-only run.h5 --audit full

Only --h2s needs PySCF. --ed is a separate, read-only mode for a tiny system.
"""

import argparse
import hashlib
import json
import os
from dataclasses import asdict
from math import comb, isfinite
from pathlib import Path
from time import perf_counter
from typing import cast

import numpy as np
import torch
import torch.distributed as dist
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch.checkpoint import load_checkpoint, save_checkpoint
from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import ExcitedVMC
from nqs_torch.kramers import check_kramers_hamiltonian
from nqs_torch.memory import MemoryPolicy
from nqs_torch.models import KramersAdaptedNNBF
from nqs_torch.objective import NES
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import PairPilot, PositivePairMetropolis, QuaternionicMetropolis
from nqs_torch.vqs import MultiState

LAYOUT = "adjacent:T(p)=pbar,T(pbar)=-p;chemist-s1"


def hund(detuning=0.0, alpha=0.01, remote=1.0):
    """Three electrons, scalar crossing and a controllable one-body SOC."""
    h = np.diag(np.repeat([0.0, 0.3, 0.7 + detuning], 2)).astype(complex)
    h[0, 4], h[1, 5] = 1j * alpha, -1j * alpha
    h[0, 3] = h[1, 2] = 0.7j * alpha * remote
    h[2, 5], h[3, 4] = 0.6 * alpha * remote, -0.6 * alpha * remote
    h += np.triu(h, 1).conj().T
    g = np.zeros((6,) * 4, complex)
    for p, q in np.ndindex(3, 3):
        for i, j in np.ndindex(2, 2):
            g[2 * p + i, 2 * q + i, 2 * q + j, 2 * p + j] = 0.5 if p == q else 0.1
    return h, g, 0.0, 3


def h2s(ncas=4, soc=1.0):
    """Distorted H2S+, one-body X2C and bare Coulomb. Energies in Hartree."""
    from pyscf import ao2mo, gto, scf
    from pyscf.scf.hf import SCF

    mol = gto.M(
        atom="S 0 0 0; H 1.32 0 0; H -0.11 1.42 0",
        basis="cc-pvdz",
        unit="Angstrom",
        charge=1,
        spin=1,
        symmetry=False,
        verbose=0,
    )
    mf = cast(SCF, scf.ROHF(mol).sfx2c1e())
    mf.conv_tol = 1.0e-11
    mf.kernel()
    if not mf.converged or mf.mo_coeff is None or mf.mo_occ is None or ncas not in (4, 5):
        raise ValueError("need converged 4 or 5 orbital H2S+ input")
    mo = np.array(mf.mo_coeff, copy=True)
    mo[:, mo[np.abs(mo).argmax(0), np.arange(mo.shape[1])] < 0] *= -1
    stop = np.count_nonzero(mf.mo_occ) + 2
    ncore = stop - ncas
    core, c = mo[:, :ncore], mo[:, ncore:stop]
    np.testing.assert_allclose(mo.T @ mf.get_ovlp() @ mo, np.eye(mo.shape[1]), atol=1e-10, rtol=0)
    np.testing.assert_equal(mf.mo_occ[:ncore], 2.0)
    ao = mol.GHF().x2c().get_hcore()
    n = mol.nao
    j = np.kron([[0, -1], [1, 0]], np.eye(n))
    tr = j @ ao.conj() @ j.T
    defects = [float(np.max(abs(ao - m))) for m in (tr, ao.conj().T)]
    if defects[0] > 1e-8 or defects[1] > 1e-10:
        raise ValueError(f"invalid X2C core {defects}")
    print(f"Raw X2C time reversal defect {defects[0]:.3g}, Hermiticity defect {defects[1]:.3g}")
    ao = (ao + tr + ao.conj().T + tr.conj().T) / 4
    h0 = (ao[:n, :n] + ao[n:, n:]).real / 2
    density = core @ core.T
    vj, vk = mf.get_jk(dm=density)
    potential = 2 * np.asarray(vj) - np.asarray(vk)
    ecore = float(mol.energy_nuc() + np.trace(density @ (2 * h0 + potential)))
    eff = c.T @ (h0 + potential) @ c
    coeff = np.kron(np.eye(2), c).reshape(2 * n, 2, ncas).transpose(0, 2, 1).reshape(2 * n, -1)
    h = np.kron(eff, np.eye(2)) + soc * coeff.T @ (ao - np.kron(np.eye(2), h0)) @ coeff
    eri = ao2mo.restore(1, ao2mo.kernel(mol, c), ncas)
    g = np.kron(eri, np.einsum("ab,cd->abcd", np.eye(2), np.eye(2))).astype(complex)
    return h, g, ecore, int(mol.nelectron - 2 * ncore)


def build(h, g, ecore, nelec):
    if h.ndim != 2 or h.shape[0] != h.shape[1] or len(h) % 2 or g.shape != (len(h),) * 4:
        raise ValueError("need a complete even spinor basis and full chemist-s1 matrices")
    if type(nelec) is not int or not 0 < nelec < len(h) or not nelec % 2:
        raise ValueError("expected a fixed odd integer electron count")
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi")
    driver.initialize_system(n_sites=len(h), target=driver.Q(nelec))
    H = driver.get_qc_hamiltonian(
        h1e=h,
        g2e=g,
        ecore=ecore,
        orbital_layout="spinor",
        orbital_charges=[driver.Q(1)] * len(h),
        integral_layout="general_s1",
    )
    check_kramers_hamiltonian(H)
    return H


def read_spinors(path):
    """Read the declared adjacent layout. The QC builder validates the integrals."""
    with np.load(path, allow_pickle=False) as data:
        required = {"h", "g", "ecore", "nelec", "layout", "units"}
        if missing := required.difference(data.files):
            raise ValueError(f"missing spinor input fields {sorted(missing)}")
        if any(data[key].ndim for key in ("ecore", "nelec", "layout", "units")):
            raise ValueError("expected scalar metadata")
        if data["layout"].item() != LAYOUT or data["units"].item() != "Eh":
            raise ValueError(f"expected Hartree integrals with layout {LAYOUT}")
        if "phase" in data and data["phase"].item() != "T(p)=pbar,T(pbar)=-p":
            raise ValueError("inconsistent Kramers phase")
        e, n = data["ecore"].item(), data["nelec"].item()
        if type(e) not in (int, float) or not isfinite(e) or type(n) is not int:
            raise ValueError("expected finite real ecore and integer nelec")
        metadata = {
            k: data[k].item()
            for k in (
                "method",
                "ncore",
                "basis",
                "geometry",
                "soc",
                "pyscf",
                "orbital_source",
                "approximations",
            )
            if k in data
        }
        return (data["h"], data["g"], float(e), n), metadata


def integrals(args):
    if args.input is not None:
        return read_spinors(args.input)
    if args.h2s is None:
        return hund(), dict(method="Hund–SOC model")
    return h2s(args.h2s), dict(
        orbital_source="SF-X2C ROHF",
        ncore=11 - args.h2s,
        basis="cc-pvdz",
        geometry="S 0 0 0; H 1.32 0 0; H -0.11 1.42 0 (Angstrom)",
        method="One-body X2C and bare Coulomb",
        approximations="No screening or two-electron picture change",
    )


def write_spinors(path, inputs, metadata):
    h, g, ecore, nelec = inputs
    with path.open("xb") as f:
        np.savez(f, h=h, g=g, ecore=ecore, nelec=nelec, layout=LAYOUT, units="Eh", **metadata)


def digest(*arrays):
    sha = hashlib.sha256()
    for array in arrays:
        a = np.ascontiguousarray(array)
        sha.update(str((a.dtype.str, a.shape)).encode())
        sha.update(a)
    return sha.hexdigest()


def policy(args, law, molecule, local_chains, reheat, *, audit=False):
    if law == "volume":
        solver = (args.audit_shape_solver if audit else None) or args.shape_solver or "legacy"
        multiplier = (args.audit_fit_multiplier if audit else None) or args.fit_multiplier or 1
        return QuaternionicMetropolis(
            beta=args.beta,
            row_floor=1.0e-8,
            shape_solver=solver,
            fit_multiplier=multiplier,
            cache_rows=args.cache_rows,
            n_chains=local_chains,
            n_discard=25,
            n_rethermalize=reheat,
        )
    if law == "i2":
        return PositivePairMetropolis(
            pilot=PairPilot(samples=args.pilot_samples, beta=args.beta),
            n_chains=local_chains,
            n_discard=25,
            n_rethermalize=reheat,
        )
    offset = (0.04 if molecule else 0.05) if law == "i1" else 1.0e-8
    return PositivePairMetropolis(
        row_offset=offset, n_chains=local_chains, n_discard=25, n_rethermalize=reheat
    )


def finite_json(x):
    if isinstance(x, dict):
        return {key: finite_json(value) for key, value in x.items()}
    if isinstance(x, (list, tuple)):
        return [finite_json(value) for value in x]
    if isinstance(x, torch.Tensor):
        return finite_json(x.detach().cpu().tolist())
    if isinstance(x, float) and not isfinite(x):
        return None
    return x


def readout(audit, offset, units):
    pairs = len(audit.energies)
    names = [f"E{i}" for i in range(pairs)] + [f"E{i}-E{j}" for i in range(pairs) for j in range(i)]
    values = audit.values.clone()
    values[:pairs] += offset
    deletions = audit.jackknife_values.clone()
    deletions[:, :pairs] += offset
    info = dict(audit.diagnostics)
    cluster = info.get("cluster_bootstrap")
    if cluster and "centroid_quantiles" in cluster:
        info["cluster_bootstrap"] = dict(
            cluster,
            centroid_quantiles=[[e + offset for e in row] for row in cluster["centroid_quantiles"]],
        )
    scale = {units: 1.0}
    if units == "Eh":
        from scipy.constants import physical_constants

        scale.update(
            {
                "mEh": 1000.0,
                "cm^-1": physical_constants["hartree-inverse meter relationship"][0] / 100,
            }
        )
    se = audit.standard_errors
    for i, name in enumerate(names):
        print(
            name,
            ", ".join(f"{float(values[i]) * factor:.11g} {unit}" for unit, factor in scale.items()),
            f"(SE {float(se[i]):.3g} {units})" if se[i].isfinite() else "(uncertainty withheld)",
        )
    return dict(
        complete=audit.complete,
        seed=audit.seed,
        names=names,
        values={key: values * factor for key, factor in scale.items()},
        standard_errors=se,
        covariance=audit.covariance,
        bias=audit.bias,
        jackknife_values=deletions,
        raw_splittings=audit.raw_splittings,
        mixing=[asdict(stat) for stat in audit.mixing],
        diagnostics=info,
    )


@torch.no_grad()
def pilot_draws(model: KramersAdaptedNNBF, seed: int):
    """Reproduce the historical CPU draw order. All model evaluations are FP64."""
    torch.manual_seed(seed)
    for layer in model.orbital_net.modules():
        if isinstance(layer, nn.Linear):
            prior = nn.Linear(layer.in_features, layer.out_features, dtype=torch.float32)
            layer.load_state_dict(prior.state_dict())
    model.offset.copy_(torch.randn_like(model.offset) * 0.25)
    for j in range(min(model.offset.shape[1] // 2, model.offset.shape[2])):
        model.offset[:, 2 * j, j, 0] += 0.65


def run(args, device, parallel):
    request = None
    if parallel.rank == 0:
        try:
            inputs, metadata = integrals(args)
            if args.input is not None:
                with args.input.open("rb") as f:
                    metadata["archive_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
            request = (inputs, metadata)
        except (OSError, ValueError, TypeError, KeyError) as e:
            request = str(e)
    data = parallel.broadcast_object(request)
    if isinstance(data, str):
        raise ValueError(data)
    assert data is not None
    inputs, metadata = data
    h, g, offset, n = inputs
    H = build(h, g, 0.0, n)
    if args.write_input is not None:
        failure = None
        if parallel.rank == 0:
            try:
                write_spinors(
                    args.write_input,
                    inputs,
                    {k: v for k, v in metadata.items() if k != "archive_sha256"},
                )
            except OSError as error:
                failure = str(error)
        if message := parallel.broadcast_object(failure):
            raise OSError(message)
    if args.ed:
        if comb(len(h), n) > 56:
            raise ValueError("ED mode is limited to 56 determinants")
        if parallel.rank == 0:
            print("Unpaired ED", np.linalg.eigvalsh(H.to_scipy_csr().toarray()) + offset)
        return

    molecule = args.input is not None or args.h2s is not None
    units = "Eh" if molecule else "model units"
    holes = (n + 1) // 2
    pairs = args.pairs if args.pairs is not None else (min(holes, 3) if molecule else 3)
    use_holes = molecule and pairs <= holes
    if not molecule:
        chains, keep, reheat, lr, change, late, shift = 32, 4, 3, 0.38, 120, 0.12, 0.003
    elif n == 5:
        chains, keep, reheat, lr, change, late, shift = 16, 2, 4, 0.15, 10, 0.15, 0.005
    else:
        chains, keep, reheat, lr, change, late, shift = 48, 5, 4, 0.28, 80, 0.10, 0.002
    if chains % parallel.size:
        raise ValueError("split the global chains evenly across workers")
    torch.manual_seed(args.seed)
    family = KramersAdaptedNNBF(
        H.space,
        n_pairs=pairs,
        hidden_sizes=(12 if molecule else 10,),
        n_orbital_sets=pairs if use_holes else 2,
        accelerate_cofactors=args.accelerate_cofactors,
    )
    if args.pilot_init:
        pilot_draws(family, args.seed)
    if use_holes:
        family.initialize_holes(noise=0.06)
    family.to(device)
    sampler = policy(args, args.sampler, molecule, chains // parallel.size, reheat)
    state = MultiState(
        H.space,
        model=family,
        sampling=sampler,
        n_samples=chains * keep,
        parallel=parallel,
        seed=173 + args.seed,
        action_method=args.action_method,
        action_threshold=0.025 if molecule else 0.012,
        action_draws=12 if molecule else 8,
        memory=MemoryPolicy(4 << 30),
    )
    state.estimator_rng.manual_seed(1025 + args.seed + 2 * parallel.rank)
    optimizer = torch.optim.SGD(family.parameters(), lr=lr)
    loop = ExcitedVMC(
        H,
        state=state,
        optimizer=optimizer,
        preconditioner=MinSR(diag_shift=shift, memory_budget_bytes=1 << 30),
        objective=NES(
            born_estimator="marginal",
            energy_reduction="mean",
            coalesce_rows=True,
            marginal_diagnostics=True,
        ),
    )
    signature = digest(*inputs)
    schedule = dict(
        input=signature,
        units=units,
        pairs=pairs,
        seed=args.seed,
        lr=lr,
        change=change,
        late=late,
        action_method=args.action_method,
    )
    fingerprint = hashlib.sha256(json.dumps(schedule, sort_keys=True).encode()).hexdigest()
    restore = args.resume or args.audit_only
    if restore is not None:
        load_checkpoint(loop, restore, fingerprint=fingerprint)
    start = loop.iteration
    end = start if args.audit_only else args.steps
    if end < start:
        raise ValueError("--steps is the final committed step and precedes the checkpoint")

    def clock():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return perf_counter()

    def elapsed(begin):
        return float(
            parallel.max_(torch.tensor(clock() - begin, dtype=torch.float64, device=device))
        )

    record: dict[str, object] = dict(
        integrals=metadata,
        sha256=signature,
        units=units,
        ecore=offset,
        nelec=n,
        spinors=len(h),
        layout=LAYOUT,
        seed=args.seed,
        ranks=parallel.size,
        training=sampler.checkpoint_config(),
        sampler=sampler.mode,
        chains=chains,
        keep=keep,
        rethermalize=reheat,
        pilot_init=args.pilot_init,
        accelerate_cofactors=args.accelerate_cofactors,
        optimizer=dict(lr=lr, change=change, late=late, diag_shift=shift),
        primary_tuples=state.n_samples,
        action=args.action_method,
        draws=state.action_draws,
        threshold=state.action_threshold,
        start=start,
        pairs=pairs,
    )
    if not parallel.rank:
        print(
            f"Marginal NES (mean), {sampler.guide_identity}, {state.n_samples} global tuples, "
            f"{args.action_method}, {state.action_draws} weak draws, starting at step {start}"
        )
    begin = clock()
    for i in range(start, end):
        if i == change:
            optimizer.param_groups[0]["lr"] = late
        step = loop.step()
        if i == start:
            d = step.diagnostics
            totals = parallel.sum_(
                torch.tensor(
                    [d["n_action_centers_local"], d["weak_events_local"], d["n_fit_tuples_local"]],
                    device=device,
                )
            ).tolist()
            record.update(
                action_centers=totals[0], first_weak_events=totals[1], fit_tuples=totals[2]
            )
            if not parallel.rank:
                print(
                    f"{totals[0]} centers, {totals[1]} nonzero weak events, {totals[2]} fitting tuples, "
                    f"solver {d['shape_solver']}, Tyler iterations {d['marginal_iterations']}"
                )
        if parallel.rank == 0 and (i == start or i + 1 == end or (i + 1) % 20 == 0):
            print(f"step {i + 1} training mean {step.loss + offset:.10f} {units}", flush=True)
    training_seconds = elapsed(begin)
    record.update(
        training_seconds=training_seconds,
        iteration=loop.iteration,
        model_sha256=digest(*(v.cpu().numpy() for v in family.state_dict().values())),
    )
    if args.checkpoint:
        save_checkpoint(loop, args.checkpoint, fingerprint=fingerprint)
    audit_seconds = 0.0
    if args.audit != "off":
        full = args.audit == "full"
        measure = policy(
            args,
            args.audit_sampler or args.sampler,
            molecule,
            chains // parallel.size,
            reheat,
            audit=True,
        )
        audit_seed = (
            (10_000_000 if molecule else 20_000_000) + 1000 * args.seed
            if args.audit_seed is None
            else args.audit_seed
        )
        begin = clock()
        audit = loop.audit_kramers(
            seed=audit_seed,
            groups=12 if full else 3,
            n_chains=96 if full else 32,
            sweeps=8 if full else 4,
            n_discard=args.audit_discard
            if args.audit_discard is not None
            else (40 if full else 12),
            sampling=measure,
            batch_groups=args.batch_groups,
        )
        audit_seconds = elapsed(begin)
        record["audit_seconds"] = audit_seconds
        if not parallel.rank:
            info = audit.diagnostics
            print(
                f"Audit {measure.guide_identity}, {info['n_primary_tuples']} tuples, "
                f"{info['n_action_centers']} centers, {info['n_fit_tuples']} fitting tuples, complete={audit.complete}"
            )
            record["audit"] = readout(audit, offset, units)
            record["audit_sampler"] = measure.mode
    if not parallel.rank:
        print(
            f"Model step {loop.iteration}, sha256 {record['model_sha256']}, "
            f"training {training_seconds:.4f} s, audit {audit_seconds:.4f} s"
        )
        if args.output is not None:
            with args.output.open("x") as f:
                json.dump(finite_json(record), f, allow_nan=False, indent=2)
                f.write("\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group()
    src.add_argument("--h2s", type=int, choices=(4, 5), help="Number of active spatial orbitals")
    src.add_argument("--input", type=Path, help="Adjacent-spinor NPZ, chemist s1, Hartree")
    p.add_argument(
        "--steps",
        type=int,
        default=2,
        help="Final committed update count, including restored steps",
    )
    p.add_argument("--output", type=Path, help="New JSON result file")
    p.add_argument("--write-input", type=Path, help="Write a new chemistry NPZ")
    p.add_argument("--checkpoint", type=Path, help="Write the accepted endpoint atomically")
    restore = p.add_mutually_exclusive_group()
    restore.add_argument("--resume", type=Path)
    restore.add_argument("--audit-only", type=Path, help="Restore without taking a training step")
    laws = ("volume", "i1", "qr", "i2")
    p.add_argument("--sampler", choices=laws, default="volume")
    p.add_argument("--audit-sampler", choices=laws)
    p.add_argument("--audit-seed", type=int)
    p.add_argument("--audit-discard", type=int)
    p.add_argument("--cache-rows", action="store_true")
    p.add_argument("--accelerate-cofactors", action="store_true")
    p.add_argument("--batch-groups", action="store_true")
    p.add_argument(
        "--pilot-samples", type=int, default=512, help="I2 uniform pilot, 0 for identity guide"
    )
    for prefix in ("--", "--audit-"):
        p.add_argument(prefix + "shape-solver", choices=("legacy", "self_dual"))
        p.add_argument(prefix + "fit-multiplier", type=int, choices=(1, 2, 4, 8, 16))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pairs", type=int)
    p.add_argument("--beta", type=float, default=0.85)
    p.add_argument(
        "--action-method",
        choices=("systematic", "exact", "direct", "semistochastic"),
        default="systematic",
    )
    p.add_argument("--audit", choices=("quick", "full", "off"), default="quick")
    p.add_argument(
        "--ed", action=argparse.BooleanOptionalAction, default=False, help="Run ED only and exit"
    )
    p.add_argument(
        "--pilot-init", action="store_true", help="Use the historical CPU parameter draws"
    )
    args = p.parse_args()
    if args.steps < 1:
        p.error("steps must be positive")
    if args.sampler != "volume" and (args.shape_solver or args.fit_multiplier):
        p.error("Tyler fitting requires --sampler volume")
    if (args.audit_sampler or args.sampler) != "volume" and (
        args.audit_shape_solver or args.audit_fit_multiplier
    ):
        p.error("audit fitting requires the volume law")
    if args.audit_only and (args.audit == "off" or args.checkpoint):
        p.error("audit-only needs a measurement and cannot save a training checkpoint")
    if args.ed and (args.resume or args.audit_only or args.checkpoint or args.output):
        p.error("ED is a separate diagnostic")
    if args.write_input and args.h2s is None and args.input is None:
        p.error("only chemistry integrals have Hartree units")
    targets = [
        path.resolve()
        for path in (args.input, args.checkpoint, args.write_input, args.output)
        if path
    ]
    if len(targets) != len(set(targets)):
        p.error("input and output files must be distinct")
    device = torch.device("cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda", int(os.getenv("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
    if int(os.getenv("WORLD_SIZE", "1")) > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        run(
            args,
            device,
            SampleParallel(dist.group.WORLD) if dist.is_initialized() else SampleParallel(),
        )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
