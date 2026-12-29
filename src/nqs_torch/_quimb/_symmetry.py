"""Exact selected contractions of quimb networks containing symmray sparse blocks."""

from collections import defaultdict
from math import prod
from operator import index
from typing import Any, cast

import torch


class ConfigurationRows(torch.autograd.Function):
    """Expose integer rows to symmray, keeping only their output indices mapped."""

    @staticmethod
    def forward(x):
        return x.view_as(x), torch.arange(len(x), device=x.device)

    @staticmethod
    def setup_context(ctx, inputs, output):
        pass

    @staticmethod
    def vmap(info, in_dims, *args):
        (x,), (dim,) = args, in_dims
        if dim is None:
            return ConfigurationRows.apply(x), (None, None)
        batch = x.movedim(dim, 0)
        # Recurse through outer maps. Integer selection never wraps the trainable leaves.
        rows, ids = ConfigurationRows.apply(batch.flatten(0, 1))
        return (rows, ids.view(batch.shape[:2])), (None, 0)


def _charge(values, groups, symmetry):
    if symmetry == "Z2" and any(group.endswith("Fermi") for group in groups):
        return sum(v for v, g in zip(values, groups, strict=True) if g.endswith("Fermi")) % 2
    if symmetry == "U1" and len(groups) == 1 and groups[0] in ("U1", "U1Fermi"):
        return values[0]
    if symmetry == "U1U1":
        if groups == ("U1Fermi", "U1"):
            n, ms2 = values
            if (n + ms2) % 2:
                raise ValueError("SZ occupation and doubled spin must have the same parity")
            return ((n + ms2) // 2, (n - ms2) // 2)
        if groups in (("U1", "U1"), ("U1Fermi", "U1Fermi")):
            return tuple(values)
    raise ValueError("symmray requires matching U1/U1U1 charges or Z2 parity from Fermi groups")


class SparseContraction:
    def __init__(self, tn, skeleton, space, site_inds, site_basis, optimize, *, plan_path=True):
        import cotengra as ctg  # pyright: ignore[reportMissingImports]
        import symmray as sr  # pyright: ignore[reportMissingImports]

        self.skeleton = skeleton
        self.inds = site_inds
        self.tids = tuple(tn.tensor_map)
        tensors = tuple(tn.tensor_map.values())
        first = tensors[0].data
        if not isinstance(first, (sr.AbelianArray, sr.FermionicArray)):
            raise TypeError("only symmray sparse layout supports trainable Abelian blocks")
        fermionic = first.fermionic
        symmetry = type(first.symmetry).__name__
        groups = space.charges[0][0].types
        if len(space.axes) != len(groups):
            raise ValueError("sparse tensor networks require an explicit complete target sector")
        target = _charge(space.target, groups, symmetry)
        if site_basis is None:
            if fermionic:
                raise ValueError(
                    "specify site_basis (external ID, local sign) in declared Fock order"
                )
            site_basis = [[(k, 1) for k in range(dim)] for dim in space.dims]
        if len(site_basis) != len(site_inds):
            raise ValueError("site_basis must describe every physical index")
        self.basis = tuple(tuple((index(k), index(sign)) for k, sign in row) for row in site_basis)
        edges = defaultdict(list)
        charges = []
        self.metadata = []
        shapes = []
        inputs = []
        for t in tensors:
            a = t.data
            if (
                not isinstance(a, (sr.AbelianArray, sr.FermionicArray))
                or a.fermionic != fermionic
                or type(a.symmetry) is not type(first.symmetry)
            ):
                raise TypeError("all tensors must have the same symmray sparse algebra")
            a.check()
            charges.append(a.charge)
            for name, idx in zip(t.inds, a.indices, strict=True):
                edges[name].append(idx)
            bonds = [(i, n) for i, n in enumerate(t.inds) if n not in site_inds]
            inputs.append(tuple(n for _, n in bonds))
            shapes.append(tuple(t.shape[i] for i, _ in bonds))
            self.metadata.append(
                dict(
                    symmetry=symmetry,
                    fermionic=fermionic,
                    charge=a.charge,
                    indices=[(ix.dual, getattr(ix, "linearmap")) for ix in a.indices],
                    sectors=sorted(a.blocks),
                    label=a.label,
                    phases=sorted(getattr(a, "phases", {}).items()),
                    dummy_modes=[m.to_pytree() for m in getattr(a, "dummy_modes", ())],
                )
            )
        for name, endpoints in edges.items():
            if name in site_inds:
                continue
            if (
                len(endpoints) != 2
                or endpoints[0].dual == endpoints[1].dual
                or endpoints[0].chargemap != endpoints[1].chargemap
            ):
                raise ValueError("sparse bonds require matching charge blocks and opposite duals")
        orientations = set()
        for row, name, local in zip(self.basis, site_inds, space.charges, strict=True):
            (ix,) = edges[name]
            orientations.add(ix.dual)
            if sorted(k for k, _ in row) != list(range(len(local))) or any(
                sign not in (-1, 1) for _, sign in row
            ):
                raise ValueError("each site_basis must be a signed permutation of local IDs")
            for (k, _), q in zip(row, local, strict=True):
                external = getattr(ix, "linearmap")[k][0]
                if external != _charge(q.values, groups, symmetry) or (
                    fermionic and first.symmetry.parity(external) != q.is_fermion
                ):
                    raise ValueError("physical basis charge or fermion parity does not match Space")
        if len(orientations) != 1 or first.symmetry.combine(*charges) != first.symmetry.sign(
            target, next(iter(orientations))
        ):
            raise ValueError("network boundary charge or physical duals disagree with the target")
        self.locations = tuple(
            next((tid, t.inds.index(ind)) for tid, t in tn.tensor_map.items() if ind in t.inds)
            for ind in site_inds
        )
        if not plan_path:
            return
        tree = cast(
            ctg.ContractionTree,
            ctg.array_contract_tree(inputs, (), shapes=shapes, optimize=optimize),
        )
        self.path = tree.get_path()
        self.row_bytes = 128 * (len(site_inds) + len(tensors)) + 64 * (
            sum(prod(s) for s in shapes) + int(tree.total_write()) + 1
        )
        self.fixed_bytes = 48 * sum(
            block.size if not isinstance(block, torch.Tensor) else block.numel()
            for t in tensors
            for block in t.data.blocks.values()
        )

    @torch.compiler.disable(reason="symmray uses configuration-dependent sparse block layouts")
    def __call__(self, arrays, x, exponent, corrections=None):
        if corrections is not None:
            # Irregular sectors and odd dummy modes retain the full symmray algebra.
            values, scales = [], []
            for i in range(len(x)):
                row = []
                for blocks, delta in zip(arrays, corrections, strict=True):
                    pieces = delta[i].split([v.numel() for v in blocks.values()])
                    row.append(
                        {
                            k: v + d.reshape_as(v)
                            for (k, v), d in zip(blocks.items(), pieces, strict=True)
                        }
                    )
                value, scale = self(row, x[i : i + 1], exponent)
                values.append(value)
                scales.append(scale)
            return torch.cat(values), torch.stack(scales)

        import quimb.tensor as qtn  # pyright: ignore[reportMissingImports]

        blocks = {}
        scale = exponent
        for tid, params in zip(self.tids, arrays, strict=True):
            with torch.no_grad():
                magnitude = torch.stack([a.abs().amax() for a in params.values()]).amax()
                factor = torch.where(magnitude == 0, 1.0, magnitude)
            blocks[tid] = {k: v / factor for k, v in params.items()}
            scale = scale + factor.log()
        network = cast(qtn.TensorNetwork, qtn.unpack(blocks, self.skeleton))
        # The adapter applies the decimal network exponent once in the returned scale.
        network.exponent = 0.0
        zero = next(iter(arrays[0].values())).reshape(-1)[0] * 0
        if torch._C._are_functorch_transforms_active():
            rows = [[int(x[i, j]) for j in range(x.shape[1])] for i in range(len(x))]
        else:
            rows = x.tolist()
        result = []
        for row in rows:
            selections = [basis[k] for basis, k in zip(self.basis, row, strict=True)]
            # Keep each selected physical leg as a one-dimensional block until the
            # final ordered output. Squeezing odd legs early changes the Fock ordering.
            selected = network.copy()
            for (tid, axis), (k, _) in zip(self.locations, selections, strict=True):
                tensor = selected.tensor_map[tid]
                data = tensor.data
                charge, offset = data.indices[axis].linearmap[k]
                tensor.modify(data=data.select_charge(axis, charge, subselect=(offset,)))
            if any(t.data.num_blocks == 0 for t in selected):
                value = zero
            else:
                # With preserve_tensor=True quimb returns a Tensor containing symmray blocks.
                tensor = cast(
                    qtn.Tensor,
                    selected.contract(
                        all,  # pyright: ignore[reportArgumentType]
                        output_inds=self.inds,
                        optimize=self.path,
                        preserve_tensor=True,
                    ),
                )
                data = cast(Any, tensor.data)
                if data.fermionic:
                    data = data.phase_sync()
                value = next(iter(data.blocks.values())).reshape(()) if data.num_blocks else zero
            value = value + zero
            result.append(value * prod(sign for _, sign in selections))
        return torch.stack(result), scale
