"""Cold full-network controls for the direct block validation. No reference data."""

from pathlib import Path
from typing import cast

import numpy as np
import torch
from shifted_full import molecular_problem
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch._dispatch import use_triton_cofactors
from nqs_torch.hamiltonian._local_rows import _row_capacity
from nqs_torch.models import SharedBackboneStates, SpinAdaptedNNBF, StateCollection
from nqs_torch.models.spin import Couple, Spin
from nqs_torch.objective._block_shifted import BlockShiftedTarget


def problem(config, case):
    if case in config["molecules"]:
        return molecular_problem(Path(config["full_inputs"]), case)[0]
    driver = HamiltonianDriver()
    if case == "o6":
        with np.load(config["reduced_input"]) as a:
            driver.set_symmetry_groups("U1Fermi", "U1")
            driver.initialize_system(len(a["occ"]), target=driver.Q(int(a["ne"]), int(a["ms2"])))
            return driver.get_qc_hamiltonian(h1e=a["h"], g2e=a["g"], ecore=float(a["core"]))
    if case == "hubbard":
        n = 4
        h = -np.eye(n, k=1) - np.eye(n, k=-1)
        g = np.zeros((n,) * 4)
        i = np.arange(n)
        g[i, i, i, i] = 4.0
        driver.set_symmetry_groups("U1Fermi", "U1")
        driver.initialize_system(n, target=driver.Q(n, 0))
        return driver.get_qc_hamiltonian(h1e=h, g2e=g)
    with np.load(Path(config["small_inputs"]) / (case + ".npz")) as a:
        n, ne, ms = map(int, (a["n"], a["ne"], a["ms"]))
        driver.set_symmetry_groups("U1Fermi", "U1", "AbelianPG")
        driver.initialize_system(n, target=driver.Q(ne, ms, 0), orb_sym=a["pg"].tolist())
        return driver.get_qc_hamiltonian(h1e=a["h1e"], g2e=a["g2e"], ecore=float(a["ecore"]))


class SpatialOrbitals(nn.Module):
    real_orbitals = True
    rowwise_occupations = True

    def __init__(self, n, active, width, sets):
        super().__init__()
        self.hidden = nn.Linear(n, width, dtype=torch.float64)
        self.output = nn.Linear(width, sets * n * active, dtype=torch.float64)
        self.shape = (sets, n, active)

    def encode(self, x):
        return torch.nn.functional.silu(self.hidden(2.0 * (x.double() - 1)))

    def decode(self, hidden):
        return self.output(hidden).reshape(len(hidden), *self.shape)

    def forward(self, x):
        return self.decode(self.encode(x))


class SharedOrbitals(nn.Module):
    """One hidden vector per occupation, followed by distinct spin-adapted polynomials."""

    amplitude_supports_matrix_scale = True
    real_amplitudes = True

    def __init__(self, heads):
        super().__init__()
        self.heads = nn.ModuleList(heads)
        for head in heads[1:]:
            del head.backbone.hidden

    def _columns(self, x, scale):
        # Compute shared features once. Each orbital decoder receives the same rows.
        local = 3 - x if self.heads[0].representation == "hole" else x
        hidden = cast(SpatialOrbitals, self.heads[0].backbone).encode((local & 1) + (local >> 1))
        columns = []
        for i, head in enumerate(cast(list[SpinAdaptedNNBF], list(self.heads))):
            shift = None if scale is None else scale[:, i]
            offset = 0

            def decode(occupations):
                nonlocal offset
                start = offset
                offset += len(occupations)
                return cast(SpatialOrbitals, head.backbone).decode(hidden[start:offset])

            columns.append(head._evaluate(x, shift, orbital_fn=decode))
            if offset != len(x):
                raise RuntimeError("decoder row order changed")
        return torch.stack(columns, dim=1)

    def forward(self, x):
        return self._columns(x, None)

    def amplitude(self, x, *, log_scale=0.0):
        scale = torch.as_tensor(log_scale, device=x.device, dtype=torch.float64)
        return self._columns(x, scale.expand(len(x), len(self.heads)))


def family(h, seed, width, m, *, shared=False, sets=3, device="cpu", execution="torch"):
    space = h.space
    n = len(space.dims)
    _, ne, ms = space.fermion_layout
    active = min(ne, 2 * n - ne)
    tree = Couple(Spin(active // 2), Spin(active // 2), ms)
    heads = []
    for i in range(m):
        torch.manual_seed(seed + i)
        backbone = SpatialOrbitals(n, active, width, sets)
        head = SpinAdaptedNNBF(
            space,
            two_s=ms,
            two_sz=ms,
            spin_tree=tree,
            backbone=backbone,
            n_orbital_sets=sets,
            decomposition="real_interpolation",
            execution=execution,
        )
        heads.append(head)
    if shared:
        model = SharedBackboneStates(SharedOrbitals(heads), n_states=m, space=space)
    else:
        model = StateCollection(heads)
    return model.to(device).eval()


@torch.no_grad()
def _spatial_pull(spatial, rows, factors, weights, scale, phase, terms):
    """Unit-amplitude cotangent on real occupied rows, including rank N-1 nodes."""
    from nqs_torch._backend import nvidia_arch
    from nqs_torch._kernels.triton.models.cofactors import cofactors
    from nqs_torch.models._ops._spin_slater import _tiles

    # Keep the pivot reductions within a warp for small FP64 tiles on Ada.
    warps = 1 if spatial.shape[-1] <= 16 and nvidia_arch(spatial.device) == (8, 9) else 4
    result = torch.zeros_like(spatial)
    sites = rows // 2
    for index, orbitals in enumerate(spatial.unbind(1)):
        lookup = sites[..., None].expand(-1, -1, orbitals.shape[-1])
        occupied = orbitals.gather(1, lookup)
        back = torch.zeros_like(occupied)
        for matrix, spin, w in _tiles(occupied, rows & 1, factors, weights, terms):
            derivative = cofactors(matrix, w.expand(matrix.shape[:2]), scale, num_warps=warps)
            back.add_((derivative * spin).sum(1))
        if phase is not None:
            back.mul_(phase[:, None, None])
        result[:, index].scatter_add_(1, lookup, back)
    return result


@torch.enable_grad()
def _factors(head, hidden, x, scale):
    """Rowwise VJP with respect to both affine preactivations, including determinant nodes."""
    inputs = []
    outputs = []

    def decode(occ):
        raw = 2.0 * (occ.double() - 1)
        z = hidden(raw)
        h = torch.nn.functional.silu(z)
        u = head.backbone.output(h)
        inputs.extend((raw, h.detach()))
        outputs.extend((z, u))
        return u.reshape(len(u), *head.backbone.shape)

    # Scale is already fixed by BlockRows. No determinant value is needed
    # for the derivative of a scaled amplitude, even at a node.
    factors, weights = head._spin_tensors()
    limit, terms = head._tile_sizes(len(x))
    if (
        x.is_cuda
        and not len(head._core_spin)
        and head.n_effective_electrons == head.n_spatial_columns
        and use_triton_cofactors(factors, factors, head.execution)
    ):
        occupations, rows, phase = head._encode_rows(x, False)
        spatial = decode(occupations)
        cotangent = torch.cat(
            [
                _spatial_pull(
                    spatial[i : i + limit],
                    rows[i : i + limit],
                    factors,
                    weights,
                    scale,
                    None if phase is None else phase[i : i + limit],
                    terms,
                )
                for i in range(0, len(x), limit)
            ]
        )
        grad = torch.autograd.grad(spatial, outputs, cotangent)
    else:
        value = head._evaluate(x, scale, orbital_fn=decode)
        grad = torch.autograd.grad(value.sum(), outputs)
    return tuple(torch.cat(parts[i::2]) for parts in (inputs, grad) for i in range(2))


@torch.no_grad()
def _affine_design(rows, base, physical):
    """One-row derivative factors for this validation model, checked against generic AD."""

    model = rows.layout.model
    shared = isinstance(model, SharedBackboneStates)
    heads = cast(list[SpinAdaptedNNBF], model.module.heads if shared else model.states)
    p = rows.layout.n_parameters
    raw = base.new_zeros((*base.shape, p))
    offsets = {}
    col = 0
    for param in rows.layout.parameters:
        offsets[id(param)] = slice(col, col + param.numel())
        col += param.numel()
    start = 0
    for block, states in rows._inputs(physical):
        rows.stats["factor_rows"] = rows.stats.get("factor_rows", 0) + len(states)
        count = len(states) if block is None else len(block.order)
        lookup = coeff = None
        if block is not None:
            # Pack edges by bra to contract the two affine factors with bmm.
            # Padding entries have zero coefficient and a valid ket index.
            n = len(block.centers)
            lengths = torch.bincount(block.bra, minlength=n)
            degree = int(lengths.max()) + 1
            pos = torch.arange(n, device=states.device)
            offset = lengths.cumsum(0) - lengths
            slot = torch.arange(len(block.bra), device=states.device) - offset[block.bra] + 1
            lookup = pos.new_zeros((n, degree))
            coeff = base.new_zeros((n, degree))
            lookup[:, 0] = block.centers
            lookup[block.bra, slot] = block.ket
            coeff[:, 0] = rows.shift - block.diag
            coeff[block.bra, slot] = -block.values
        for j, head in enumerate(heads):
            hidden = cast(SpatialOrbitals, (heads[0] if shared else head).backbone).hidden
            chunks = [
                _factors(head, hidden, x, rows.scale[0, j])
                for x in states.split(min(rows.chunk, 4096))
            ]
            inputs, features, delta, output = (torch.cat(v) for v in zip(*chunks, strict=True))
            del chunks

            target = raw[start : start + count, j]
            for layer, f, d in (
                (hidden, inputs, delta),
                (cast(SpatialOrbitals, head.backbone).output, features, output),
            ):
                if block is None:
                    back = d * rows.weights[:, None]
                    weight = (back[:, :, None] * f[:, None, :]).flatten(1)
                    bias = back
                else:
                    assert lookup is not None and coeff is not None
                    degree = lookup.shape[1]
                    # Bound repeated-edge temporaries independently of the parameter count.
                    tile = max(1, (8 << 20) // (degree * (d.shape[1] + f.shape[1])))
                    pieces = []
                    for ids, weights in zip(lookup.split(tile), coeff.split(tile), strict=True):
                        back = d[ids] * weights[:, :, None]
                        pieces.append(((back.mT @ f[ids]).flatten(1), back.sum(1)))
                    w, b = (torch.cat(v) for v in zip(*pieces, strict=True))
                    weight = w[block.order] * block.scale[:, None]
                    bias = b[block.order] * block.scale[:, None]
                target[:, offsets[id(layer.weight)]] = weight
                target[:, offsets[id(layer.bias)]] = bias
        start += count
    return raw


def _project(raw, metric):
    q = metric.q
    assert q is not None and metric.z is not None
    flat = raw.flatten(1)
    horizontal = (flat - q @ (q.mH @ flat)).reshape_as(raw)
    return (horizontal.transpose(1, 2) @ metric.z).transpose(1, 2).reshape(-1, raw.shape[-1])


class DirectTrial(BlockShiftedTarget):
    """Use bra derivatives to replay a fixed small design, never an edge Jacobian."""

    def _linearize(self, rows, pair, base, need_tangent, metric, target):
        physical = self.metric == "physical"
        p = rows.layout.n_parameters
        size = base.numel() * p * 8
        # Include retained unprojected bra derivatives and both affine layers'
        # factors. The independent rank-generic path handles other workloads.
        count = len(base) if physical else rows.stats["kets"]
        fixed = 6 * size + (256 << 20)
        per_ket = 8 * 4096
        peak = fixed + count * per_ket
        if (
            not need_tangent
            or rows.parallel.size != 1
            or base.is_complex()
            or rows.plan is None
            or rows.plan["preconditioner"] == "MatrixFreeSR"
        ):
            return super()._linearize(rows, pair, base, need_tangent, metric, target)
        # The generic planner cannot predict the number of unique neighbor kets.
        # Record the extra solver workspace as soon as the action supplies it.
        plan = rows.plan
        budget = plan["solver_budget_bytes"]
        if peak > budget:
            # The forward pass already fixed the global column scales. Replay
            # smaller bra stencils for factors only, retaining one joint design.
            degree = _row_capacity(rows.h)
            if physical or degree is None:
                return super()._linearize(rows, pair, base, need_tangent, metric, target)
            tile = (budget - fixed) // ((degree + 1) * per_ket)
            if tile < 1:
                return super()._linearize(rows, pair, base, need_tangent, metric, target)
            rows.cache = None
            rows.tile = min(rows.tile, tile)
            rows.paths["factor_tile"] = rows.tile
            peak = fixed + rows.tile * (degree + 1) * per_ket
        stages = plan["stage_peaks_bytes"]
        used = stages["objective"] + peak
        stages["design_and_solver"] = max(stages["design_and_solver"], used)
        plan["planned_peak_bytes"] = max(stages.values())
        plan["bra_factor_workspace_bytes"] = peak
        tangent = rows.tangent(base, physical, metric, general_rhs=target is None)
        if physical:
            force = rows.pull(pair)
            raw = _affine_design(rows, base, True)
        elif target is not None:
            raw = _affine_design(rows, base, False)
            force = raw.flatten(0, 1).T @ pair[1].flatten()
            rows.paths["shifted_only"] = True
        else:
            center = _affine_design(rows, base, True)
            force = center.flatten(0, 1).T @ pair[0].flatten()
            del center
            raw = _affine_design(rows, base, False)
            force.add_(raw.flatten(0, 1).T @ pair[1].flatten())

        # Check the primal equation through push/pull on the original
        # derivatives rather than reusing the projected sample Gram.
        def push(direction):
            return metric.push(raw @ direction)

        def pull(cotangent):
            return raw.flatten(0, 1).T @ metric.pull(cotangent).flatten()

        tangent.jvp_fn = push
        tangent.adjoint_fn = pull
        tangent.design_fn = lambda: _project(raw, metric)
        tangent.design_construction_peak_bytes = peak
        rows.paths["bra_factors"] = True
        return force, tangent
