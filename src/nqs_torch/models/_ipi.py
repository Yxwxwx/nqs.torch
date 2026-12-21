"""Spin-adapted residual amplitudes with a fixed spatial envelope."""

from copy import deepcopy
from typing import Any

import torch
from torch import nn

from .multistate import StateCollection
from .spin import Couple, Spin
from .spin_adapted_nnbf import SpinAdaptedNNBF


class _Orbitals(nn.Module):
    real_orbitals = True
    rowwise_occupations = True

    def __init__(self, sites, active, width, sets):
        super().__init__()
        self.hidden = nn.Linear(sites, width, dtype=torch.float64)
        self.output = nn.Linear(width, sets * sites * active, dtype=torch.float64)
        self.shape = (sets, sites, active)

    def forward(self, x):
        y = torch.nn.functional.silu(self.hidden(2 * (x.double() - 1)))
        return self.output(y).view(len(x), *self.shape)


def spin_heads(space, n_states, seed, *, shared, width=32, sets=3, device="cpu"):
    """Clone the same initial features across heads, optionally tying their parameters."""
    sites = len(space.dims)
    bits, ne, ms = space.fermion_layout
    active = min(ne, 2 * sites - ne)
    if bits != 2 or not active or active % 2 or ms is None or ms < 0:
        raise ValueError("the molecular builder needs an even-electron highest-weight sector")
    tree = Couple(Spin(active // 2), Spin(active // 2), ms)
    heads = []
    trunk = None
    with torch.random.fork_rng(devices=[]):
        for j in range(n_states):
            torch.default_generator.manual_seed(seed + j)
            net = _Orbitals(sites, active, width, sets)
            if trunk is None:
                trunk = net.hidden
            else:
                net.hidden.load_state_dict(trunk.state_dict())
            heads.append(
                SpinAdaptedNNBF(
                    space,
                    two_s=ms,
                    spin_tree=tree,
                    backbone=net,
                    n_orbital_sets=sets,
                    decomposition="real_interpolation",
                )
            )
    model = StateCollection(heads).to(device).eval()
    if shared:
        # Bind parameters after device migration. Repeated references to the same
        # Linear module would cause functional_call to restore the same slot twice.
        for head in heads[1:]:
            for name in ("weight", "bias"):
                setattr(head.backbone.hidden, name, getattr(heads[0].backbone.hidden, name))
    return model


def _factors(head: Any, x, shift):
    """Pull unit amplitude covectors through the native node-safe spin polynomial."""
    inputs = []
    outputs = []

    def decode(occ):
        f = 2 * (occ.double() - 1)
        z = head.backbone.hidden(f)
        if not z.requires_grad:
            z.requires_grad_()
        h = torch.nn.functional.silu(z)
        y = head.backbone.output(h)
        inputs.extend((f, h.detach()))
        outputs.extend((z, y))
        return y.reshape(len(y), *head.backbone.shape)

    with torch.enable_grad():
        y = head._evaluate(x, shift, orbital_fn=decode)
        back = torch.autograd.grad(y.sum(), outputs)
    return tuple(torch.cat(parts[i::2]) for parts in (inputs, back) for i in range(2))


class AnchoredAmplitudes(nn.Module):
    """Q0 + beta g (F - F0), including raw derivatives at exact amplitude nodes."""

    amplitude_supports_matrix_scale = True
    core: torch.Tensor
    targets: torch.Tensor
    beta: torch.Tensor
    occupations: torch.Tensor
    envelope: torch.Tensor
    powers: torch.Tensor
    transport_identity: tuple
    slopes: tuple
    lower: int
    support_identity: str

    def __init__(self, live, core, targets, beta, occupations, values, floor):
        super().__init__()
        self.live = live
        self.initial = deepcopy(live).requires_grad_(False)
        self.register_buffer("core", core)
        self.register_buffer("targets", targets)
        self.register_buffer("beta", beta)
        self.floor = float(floor)
        self.real_amplitudes = not targets.is_complex() and live.real_amplitudes
        # A base-three key groups all spin partners. Do not silently wrap large keys.
        if core.shape[1] > 39:
            raise ValueError("the spatial envelope supports at most 39 orbitals")
        powers = 3 ** torch.arange(core.shape[1], device=core.device)
        self.register_buffer("powers", powers)
        keys, order = ((occupations * powers).sum(1)).sort()
        self.register_buffer("occupations", keys)
        self.register_buffer("envelope", values[order])

    def multiplier(self, x):
        if self.floor == 1.0:
            return self.beta.expand(len(x), 1)
        code = (((x & 1) + (x >> 1)) * self.powers).sum(1)
        idx = torch.searchsorted(self.occupations, code).clamp_max(len(self.occupations) - 1)
        value = torch.where(self.occupations[idx] == code, self.envelope[idx], self.floor)
        return self.beta * value[:, None]

    def amplitude(self, x, *, log_scale=0.0):
        anchor = (x[:, None] == self.core).all(-1).to(self.targets.dtype) @ self.targets
        value = anchor + self.multiplier(x) * (self.live.amplitude(x) - self.initial.amplitude(x))
        scale = torch.as_tensor(log_scale, device=x.device, dtype=torch.float64)
        return value * (-scale).exp()

    def forward(self, x):
        value = self.amplitude(x)
        return torch.complex(value.abs().log(), value.angle())

    def amplitude_jacobian_blocks(self, x, scale, layout, chunk):
        """Materialize one layer for small stencils and sampled guards."""
        for j, cols, d, f in self.amplitude_jacobian_factors(x, scale, layout, chunk):
            yield j, cols, (d[:, :, None] * f[:, None, :]).flatten(1)

    def amplitude_jacobian_factors(self, x, scale, layout, chunk=4096):
        """Yield node-safe affine factors for one bounded ket tile."""
        offsets = {}
        k = 0
        for param in layout.parameters:
            offsets[id(param)] = slice(k, k + param.numel())
            k += param.numel()
        factor = self.multiplier(x)
        for j, head in enumerate(self.live.states):
            pieces = [_factors(head, part, scale[0, j]) for part in x.split(min(4096, chunk))]
            inputs, features, delta, output = (torch.cat(v) for v in zip(*pieces, strict=True))
            for layer, f, d in (
                (head.backbone.hidden, inputs, delta),
                (head.backbone.output, features, output),
            ):
                back = d * factor
                if layer.weight.requires_grad:
                    yield j, offsets[id(layer.weight)], back, f
                if layer.bias.requires_grad:
                    yield j, offsets[id(layer.bias)], back, f.new_ones((len(f), 1))
