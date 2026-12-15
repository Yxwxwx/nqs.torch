"""Non-enumerating FP64 validation of fixed-shift molecular targets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from nqs_torch import HamiltonianDriver
from nqs_torch._precision.failure import NumericalSolverError
from nqs_torch.local_energy._api import _unique_state_rows
from nqs_torch.models import SpinAdaptedNNBF
from nqs_torch.optimizer.solver import positive_definite, relative_norm


def molecular_problem(directory: Path, case: str):
    spec = json.loads((directory / f"{case}.json").read_text())
    source = directory / f"{case}.npz"
    if hashlib.sha256(source.read_bytes()).hexdigest() != spec["npz_sha256"]:
        raise ValueError("physical input changed")
    with np.load(source, allow_pickle=False) as archive:
        if set(archive.files) != {"h1e", "g2e", "ecore"}:
            raise ValueError("expected sanitized integrals")
        h1, g, core = (archive[k] for k in ("h1e", "g2e", "ecore"))
    n, ne, ms = (spec[k] for k in ("n_sites", "n_electrons", "two_sz"))
    npair = n * (n + 1) // 2
    if (
        h1.shape != (n, n)
        or g.shape != (npair * (npair + 1) // 2,)
        or float(core) != spec["ecore"]
        or ms != spec["two_s"]
        or spec["case"] != case
        or any(x.dtype != np.float64 or not np.isfinite(x).all() for x in (h1, g, core))
    ):
        raise ValueError("inconsistent spatial s8 or sector")
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(n, target=driver.Q(ne, ms))
    return driver.get_qc_hamiltonian(h1e=h1, g2e=g, ecore=float(core)), spec


def network(h, seed, width, device):
    """Retain two explicitly coupled unpaired orbitals even for singlets."""
    _, ne, ms = h.space.fermion_layout
    effective = min(ne, 2 * len(h.space.dims) - ne)
    active = max(ms, 2 if effective % 2 == 0 else 1)
    torch.manual_seed(seed)
    return SpinAdaptedNNBF(
        h.space,
        two_s=ms,
        n_core_pairs=(effective - active) // 2,
        hidden_sizes=(width,),
        dtype=torch.float64,
        device=device,
        memory_budget_bytes=512 << 20,
    ).eval()


@torch.enable_grad()
def _factors(model, x):
    """Amplitude derivatives before ket reduction, including cofactor terms at nodes."""
    inputs, outputs = [], []

    def spatial(occ):
        for layer in model.backbone:
            value = layer(occ)
            if isinstance(layer, (torch.nn.Linear, torch.nn.Embedding)):
                inputs.append(occ.detach())
                outputs.append(value)
            occ = value
        return occ

    amp = model._evaluate(x, x.new_zeros(len(x), dtype=torch.float64), orbital_fn=spatial)
    if amp.is_complex() or len(outputs) % 3:
        raise ValueError("expected real embedding and two affine layers")
    grad = torch.autograd.grad(amp.sum(), outputs)
    args = [torch.cat(inputs[i::3]) for i in range(3)]
    delta = [torch.cat(grad[i::3]) for i in range(3)]
    table = amp.new_zeros((len(x), model.backbone[0].num_embeddings, delta[0].shape[-1]))
    table.scatter_add_(1, args[0].unsqueeze(-1).expand_as(delta[0]), delta[0])
    return amp.detach(), table.flatten(1), args[1], delta[1], args[2], delta[2]


class Action:
    """Reuse only the signed, frozen bra map. Re-evaluate amplitudes after every update."""

    def __init__(self, h, batch, omega):
        self.batch = batch
        self.omega = omega
        x = batch.configurations
        n = len(x)
        if not n or any(
            v is not None for v in (batch.counts, batch.weights, batch.chain_ids, batch.time_ids)
        ):
            raise ValueError("ordered quadrature probe batch required")
        self.weight = (-0.5 * batch.log_measure).exp()
        diagonal, offset, neighbors, hxy = h.connections(x)
        self.values = torch.cat((omega - diagonal, -hxy))
        ids = torch.arange(n, device=x.device)
        self.bra = torch.cat((ids, ids.repeat_interleave(offset.diff(), output_size=len(hxy))))
        self.states, self.index = _unique_state_rows(
            torch.cat((x, neighbors)), h.space.dims, "auto"
        )
        self.centers = self.index[:n]
        self.offset = offset
        self.edges = len(hxy)
        self.n = n

    def measure(self, amp):
        f = amp[self.centers] * self.weight
        a = f.new_zeros(self.n).index_add_(0, self.bra, self.values * amp[self.index]) * self.weight
        d = a.square().sum()
        mass = f.square().sum()
        if not torch.isfinite(d + mass) or min(d, mass) <= 0:
            raise ArithmeticError("zero or nonfinite shifted norm")
        shares = torch.stack([f.square() / mass, a.square() / d])
        bound = f.new_zeros(self.n).index_add_(0, self.bra, self.values.abs()).max()
        ess = shares.square().sum(1).reciprocal().tolist()
        peak = shares.amax(1).tolist()
        diag = dict(
            omega=self.omega,
            eta=0.0,
            near_pole=bool((d / mass).sqrt() <= torch.finfo(d.dtype).eps ** 0.5 * bound),
            physical_ess=ess[0],
            action_ess=ess[1],
            physical_max_share=peak[0],
            action_max_share=peak[1],
            ket_rows_local=len(amp),
            edges=self.edges,
        )
        return SimpleNamespace(f=f, a=a, batch=self.batch, scale=d.new_zeros(()), diagnostics=diag)

    @torch.no_grad()
    def evaluate(self, model):
        return self.measure(torch.cat([model.amplitude(x) for x in self.states.split(65536)]))

    @torch.no_grad()
    def design(self, model):
        """Fuse row-wise affine derivatives into batched contractions over bra segments."""
        if not isinstance(model, SpinAdaptedNNBF) or not isinstance(
            model.backbone, torch.nn.Sequential
        ):
            raise TypeError("this contraction requires the real SA-NNBF embedding backbone")
        degree = int(self.offset.diff().max()) + 1
        if degree * self.n > 4_000_000:
            raise MemoryError("derivative segments exceed workspace")
        blocks = [_factors(model, x) for x in self.states.split(32768)]
        amp, embed, x, d, y, e = (torch.cat(parts) for parts in zip(*blocks, strict=True))
        del blocks
        data = self.measure(amp)
        if data.diagnostics["near_pole"]:
            raise ArithmeticError("near spectral pole")
        positions = torch.arange(self.edges, device=x.device)
        dst = self.bra[self.n :]
        packed = torch.cat(
            (
                torch.arange(self.n, device=x.device) * degree,
                dst * degree + 1 + positions - self.offset[dst],
            )
        )
        lookup = self.index.new_zeros(degree * self.n)
        lookup[packed] = self.index
        coeff = self.values.new_zeros(degree * self.n)
        coeff[packed] = self.values

        def tile(t):
            return t[lookup].reshape(self.n, degree, -1)

        weights = coeff.view(self.n, degree, 1)
        pieces = [(tile(embed) * weights).sum(1)]
        for features, delta in ((x, d), (y, e)):
            back = tile(delta) * weights
            pieces.extend([(back.mT @ tile(features)).flatten(1), back.sum(1)])
        jac = torch.cat(pieces, 1) * self.weight[:, None]
        if jac.shape[1] != sum(p.numel() for p in model.parameters() if p.requires_grad):
            raise ValueError("unexpected parameter layout in the validation backbone")
        a = data.a
        norm = a.norm()
        q = a / norm
        design = (jac - q[:, None] * (q @ jac)) / norm
        target = 2 * (data.f - q * (q @ data.f)) / norm
        return data, design, target


def step_direction(design, target, ridge):
    if (
        design.ndim != 2
        or target.shape != design.shape[:1]
        or not design.numel()
        or design.dtype != torch.float64
        or target.dtype != torch.float64
        or not np.isfinite(ridge)
        or ridge <= 0
        or not torch.isfinite(target).all()
        or not torch.isfinite(design).all()
    ):
        raise ValueError("finite real design, target and positive ridge required")
    gram = design @ design.T
    gram.diagonal().add_(ridge)
    force = design.T @ target

    def checked(u):
        error = design.T @ (design @ u) + ridge * u - force
        return u, float(relative_norm(error, force)), float(error.norm())

    try:
        result = checked(design.T @ positive_definite(gram, target))
    except NumericalSolverError:
        result = None
    if result is None or not result[1] <= 1e-8:
        # Thin SVD recomputes the same regularized system without forming normal equations.
        left, s, right = torch.linalg.svd(design, full_matrices=False)
        u = right.T @ ((s / (s.square() + ridge)) * (left.T @ target))
        result = checked(u)
    if not result[1] <= 1e-8:
        raise ArithmeticError(f"invalid primal residual {result[1]}")
    return result


def localized_head(h, seed, width, device, ref, *, couple_all=False):
    """Choose occupied spatial columns from the dominant local open-shell pattern."""
    _, ne, ms = h.space.fermion_layout
    holes = ne > len(ref)
    ref = 3 - ref if holes else ref
    up = torch.where(ref == 1)[0].tolist()
    dn = torch.where(ref == 2)[0].tolist()
    pairs = torch.where(ref == 3)[0].tolist()
    if len(up) < len(dn):
        up, dn = dn, up
    active = len(up) + len(dn) if couple_all else max(ms, 2 if (ne % 2 == 0) else 1)
    if len(up) + len(dn) < active:
        i = pairs.pop()
        up.append(i)
        dn.append(i)
    singles = (active + ms) // 2
    selected = up[:singles] + dn[: active - singles]
    torch.manual_seed(seed)
    model = SpinAdaptedNNBF(
        h.space,
        two_s=ms,
        n_core_pairs=len(pairs) + len(up) - singles,
        hidden_sizes=(width,),
        dtype=torch.float64,
        device=device,
        memory_budget_bytes=512 << 20,
    )
    with torch.no_grad():
        if not isinstance(model.backbone, torch.nn.Sequential):
            raise TypeError("expected an orbital backbone")
        orbital = model.backbone[-2]
        if not isinstance(orbital, torch.nn.Linear) or orbital.bias is None:
            raise TypeError("expected an affine orbital readout")
        orbital.weight.mul_(0.025)
        base = orbital.bias.view(len(ref), -1)
        base.mul_(0.03)
        for i, site in enumerate(selected + pairs):
            base[site, i] += 1.0
        for i, (site, partner) in enumerate(
            zip(up[singles:], dn[active - singles :], strict=True), start=active + len(pairs)
        ):
            base[site, i] += 2**-0.5
            base[partner, i] += 2**-0.5
    return model.eval()


@torch.no_grad()
def sparse_guide(h, model, x, ref, core_size, *, uniform=0.02):
    """Pool prior, predicted mass and signed off-diagonal paths from selected rows."""
    from _st_strata import TableCoreGuide

    device = next(model.parameters()).device
    top = ref.abs().topk(min(len(x), max(core_size, 64))).indices
    seed = x[top].to(device)
    _, off, neighbor, coupling = h.connections(seed)
    rows, idx = _unique_state_rows(torch.cat([x.to(device), neighbor]), h.space.dims, "auto")
    amp = torch.cat([model.amplitude(t) for t in rows.split(32768)])

    def norm(value):
        total = value.sum()
        if not torch.isfinite(total):
            raise ValueError("nonfinite guide mass")
        return value / total if total > 0 else value

    def pool(ids, values):
        # Atomic adds of colliding paths can change the frozen proposal hash.
        # Sort once at construction, never during the repeated IID draws.
        out = values.new_zeros(len(rows))
        if ids.numel():
            order = ids.argsort(stable=True)
            keys, sizes = torch.unique_consecutive(ids[order], return_counts=True)
            out[keys] = torch.segment_reduce(values[order], "sum", lengths=sizes)
        return out

    p = amp.square()
    mass = norm(p)
    v = pool(idx[: len(x)], ref.to(device).square())
    mass += norm(v)
    use = amp[idx[: len(x)][top.to(device)]]
    edge = coupling * use.repeat_interleave(off.diff(), output_size=len(coupling))
    field = pool(idx[len(x) :], edge)
    mass += norm(field.square())
    core = mass.topk(core_size).indices
    mask = torch.ones_like(mass)
    mask[core] = 0.0
    mass = norm(mask * p) + norm(mask * v) + norm(mask * field.square())
    # A modest tempering covers small amplitudes and their derivatives.
    return TableCoreGuide(
        h.space,
        rows[core].cpu(),
        h.space.index.rank(rows).cpu(),
        mass.pow(0.8).cpu(),
        uniform=uniform,
    )


def fit_start(model, x, ref, *, iterations=40):
    """Fit signed projected amplitudes on bounded, frozen low-cost support only."""
    device = next(model.parameters()).device
    ids = ref.abs().topk(min(len(ref), 4096)).indices
    inputs = x[ids].to(device)
    y = ref[ids].to(device)
    y = y / y.norm()
    opt = torch.optim.LBFGS(
        model.parameters(),
        lr=0.25,
        max_iter=iterations,
        history_size=8,
        line_search_fn="strong_wolfe",
    )
    history = []

    def loss():
        opt.zero_grad()
        v = model.amplitude(inputs)
        overlap = (y @ v) / v.norm()
        cost = 1 - overlap.square()
        cost.backward()
        history.append(float(cost.detach()))
        return cost

    opt.step(loss)
    opt.zero_grad()
    return dict(loss_initial=history[0], loss_final=history[-1], calls=len(history), rows=len(y))


@torch.no_grad()
def confirmed_step(h, model, guide, omega, *, seed, attempt, count, rate, epoch=0, ridge=1e-3):
    """One paired validation step for a fixed real spatial SA-NNBF.

    The caller owns the epoch and strictly increasing attempt index. Reusing
    either after a rejected proposal would reuse the confirmation draws.
    """
    from _st_paired import ordered_draw, paired, proposal_record

    if not 0 < rate < float("inf") or not np.isfinite(omega):
        raise ValueError("expected finite shift and positive finite step size")
    params = tuple(model.parameters())
    theta = torch.nn.utils.parameters_to_vector(params)
    draws = []

    def assign(values):
        # Preserve optimizer references and parameter storage even on failure.
        for param, value in zip(params, values.split([p.numel() for p in params]), strict=True):
            param.copy_(value.view_as(param))

    def probe(role, size):
        batch = ordered_draw(guide, size, seed, epoch, attempt, role, theta.device)
        draws.append(proposal_record(batch, seed, epoch, attempt, role))
        return Action(h, batch, omega)

    training = probe("T", count)
    before, design, target = training.design(model)
    direction, relative, absolute = step_direction(design, target, ridge)
    del design, target
    checks = []
    trials = []
    decision = "unresolved"
    try:
        for factor in (1.0, 0.5, 0.25):
            lr = factor * rate
            assign(theta - lr * direction)
            data = training.evaluate(model)
            trials.append((float((data.f @ data.a) / (data.a @ data.a)), lr))
        del training
        _, lr = min(trials)
        candidate = theta - lr * direction
        for role, size in (("B1", count), ("B2", count + 256)):
            test = probe(role, size)
            assign(theta)
            old = test.evaluate(model)
            assign(candidate)
            new = test.evaluate(model)
            checks.append(paired(old, new, 1.0, 2.48988))
            del test
            decision = checks[-1]["decision"]
            if decision != "unresolved":
                break
    finally:
        assign(theta)
    if decision == "accept":
        if torch.equal(candidate, theta):
            decision = "no_update"
        else:
            assign(candidate)
    return dict(
        decision=decision,
        draws=draws,
        checks=checks,
        relative=relative,
        absolute=absolute,
        lr=lr,
        trials=trials,
        training=before.diagnostics,
    )


def score_endpoint(directory: Path, *, reference_directory: Path | None = None, clusters=()):
    """Re-score sealed ordered rows without reopening a training process or a sector basis."""
    from _st_endpoint import evaluate

    def verify(file, expected):
        if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError(f"checksum mismatch for {file.name}")

    meta = json.loads((directory / "F.json").read_text())
    raw = directory / "raw.npz"
    verify(raw, meta["raw_sha"])
    with np.load(raw, allow_pickle=False) as batch:
        action = batch["action"]
        core = int(batch["core"])
        columns = batch["columns"].tolist()
        measure = batch["log_measure"]
    if len(set(columns)) != len(columns) or action.shape != (3, len(measure), len(columns)):
        raise ValueError("expected distinct root labels and common ordered rows")
    groups = {"all": (list(range(len(columns))), columns)}
    for group in clusters:
        if set(group) <= set(columns):
            groups[",".join(map(str, group))] = ([columns.index(k) for k in group], list(group))
    reference = None
    if reference_directory is not None:
        info = json.loads((reference_directory / "reference.json").read_text())
        pair = info["samples"][directory.name]
        if pair["source"] != meta["raw_sha"]:
            raise ValueError("the reference used different samples")
        path = reference_directory / (directory.name + ".npy")
        verify(path, pair["amp"])
        samples = len(measure) - core
        if samples < 32 or not np.allclose(measure[:core], -np.log(samples), rtol=0, atol=1e-12):
            raise ValueError("invalid core normalization")
        reference = (
            np.load(path, allow_pickle=False) * np.exp(-0.5 * measure[:, None]) / np.sqrt(samples)
        )
    result = evaluate(action, core, reference=reference, clusters=groups)
    return dict(columns=columns, raw_sha=meta["raw_sha"], **result)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Recheck sealed ST-NQS full-space measurements")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--cluster", nargs="+", type=int, action="append", default=[])
    args = parser.parse_args()
    result = score_endpoint(
        args.directory, reference_directory=args.reference, clusters=args.cluster
    )
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
