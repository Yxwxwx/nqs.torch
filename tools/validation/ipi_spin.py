"""FP64 transport adapter for the pinned single-branch Ising experiments."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from nqs_torch.gradient._amplitude import realify_residual
from nqs_torch.gradient._ipi import IPILinearSystem, real_rows


def coefficients(branch):
    """Bit x + 4*y is spin (x,y)."""
    kx, ky = {
        "gs": (0, 0),
        "k00": (0, 0),
        "k10": (1, 0),
        "k11": (1, 1),
        "k21": (2, 1),
        "k22": (2, 2),
    }[branch]
    i = torch.arange(16)
    roots = torch.tensor([1, 1j, -1, -1j], dtype=torch.complex128)
    return roots[(kx * (i % 4) + ky * (i // 4)) % 4] / 4


class TransportRBM(nn.Module):
    """Periodic residual real encoder and complex Fourier RBM with real parameters."""

    anchor: torch.Tensor
    patch: torch.Tensor

    def __init__(self, path, branch):
        super().__init__()
        with np.load(path) as data:
            self.weights = nn.ParameterList(
                [nn.Parameter(torch.from_numpy(data[f"arr_{i}"])) for i in range(22)]
            )
            anchor = (
                coefficients(branch)
                if branch != "chain"
                else torch.from_numpy(data["anchor"]).to(torch.complex128)
            )
        self.register_buffer("anchor", anchor)
        self.ground = branch == "gs"
        self.grid = tuple(self.weights[5].shape)
        self.axes = tuple(range(-len(self.grid), 0))
        n = anchor.numel()
        indices = torch.arange(n).reshape(self.grid)
        radius = self.weights[1].shape[-1] // 2
        patches = [
            indices.roll(tuple(radius - s for s in shifts), self.axes)
            for shifts in np.ndindex(*self.weights[1].shape[2:])
        ]
        self.register_buffer("patch", torch.stack(patches, -1).flatten())

    def initial(self, x):
        if self.ground:
            return self.anchor.new_full((len(x),), 1.0001).log()
        return ((x.to(self.anchor.dtype) * self.anchor).sum(-1) + 1e-4).log()

    def forward(self, x):
        w = self.weights
        n = self.anchor.numel()

        def conv(h, weight, bias):
            windows = h.flatten(2).index_select(2, self.patch).view(len(x), h.size(1), n, -1)
            matrix = windows.transpose(1, 2).flatten(2)
            return (
                F.linear(matrix, weight.flatten(1), bias.flatten())
                .transpose(1, 2)
                .reshape(len(x), -1, *self.grid)
            )

        def norm(h, i):
            return F.layer_norm(h, self.grid, w[i], w[i + 1])

        spins = x.double().reshape(len(x), 1, *self.grid)
        h = spins * w[0].reshape(1, -1, *([1] * len(self.grid)))
        for j in (1, 7):
            hidden = conv(norm(h, j + 4), w[j], w[j + 1])
            h = h + conv(F.silu(hidden), w[j + 2], w[j + 3])
        encoded = F.softsign(norm(h, 13))

        def project(y, j):
            return torch.einsum(
                "bi...,oi...->bo...",
                torch.fft.fftn(y, dim=self.axes),
                torch.complex(w[j], w[j + 1]),
            )

        field = project(encoded, 15) + project(spins, 17)
        v = torch.fft.ifftn(field, dim=self.axes) + torch.complex(w[19], w[20])
        v = torch.where(v.real.signbit(), -v, v)
        h = (v + torch.log1p(torch.exp(-2 * v)) - np.log(2.0)).mean(1).flatten(1).sum(1)
        return w[21][0] * self.initial(x) + w[21][1] * h

    @torch.no_grad()
    def derivatives(self, spins, chunk=1024):
        def one(params, x):
            val = torch.func.functional_call(self, params, (x.unsqueeze(0),)).squeeze(0)
            return torch.view_as_real(val), val

        jac = torch.func.vmap(torch.func.jacrev(one, has_aux=True), in_dims=(None, 0))
        pars = dict(self.named_parameters())
        values = []
        matrices = []
        for x in spins.split(chunk):
            grads, log = jac(pars, x)
            values.append(log)
            full = torch.cat([a.flatten(2) for a in grads.values()], dim=2)
            matrices.append(torch.complex(full[:, 0], full[:, 1]))
        return torch.cat(values), torch.cat(matrices)


def author_system(jac, center, local, acted, shift):
    """The pinned complex VJP subtracts mean(real O)+mean(imag O), a real row."""
    rows = jac[center]
    mean = rows.mean(0)
    if mean.is_complex():
        mean = mean.real + mean.imag
    x = rows - mean
    y = acted - local[:, None] * mean - shift * x
    scale = len(center) ** 0.5
    return IPILinearSystem(
        real_rows(x) / scale,
        real_rows(y) / scale,
        realify_residual(local - local.mean()) / scale,
        False,
        author=True,
    )


def spin_action(spins, lam):
    n = spins.shape[1]
    if n == 10:
        return -lam * (spins * spins.roll(1, 1)).sum(1)
    grid = spins.reshape(-1, 4, 4)
    return -lam * (grid * (grid.roll(1, 1) + grid.roll(1, 2))).sum((1, 2))


def basis(bits, n):
    return 1 - 2 * ((bits[:, None] >> torch.arange(n, device=bits.device)) & 1).double()


@torch.no_grad()
def linearize(model, x, lam, shift):
    n = x.shape[1]
    mask = 1 << torch.arange(n, device=x.device)
    idx = ((x < 0).long() * mask).sum(1)
    ids, inv = torch.cat([idx[:, None], idx[:, None] ^ mask], 1).unique(return_inverse=True)
    log, jac = model.derivatives(basis(ids, n))
    center, flip = inv[:, 0], inv[:, 1:]
    ratio = -(log[flip] - log[center, None]).exp()
    diag = spin_action(x, lam)
    local = diag + ratio.sum(1)
    acted = jac[center] * diag[:, None]
    for i in range(n):
        acted.addcmul_(jac[flip[:, i]], ratio[:, i, None])
    return author_system(jac, center, local, acted, shift), local, len(ids)


class AuthorIPI:
    """The original scalar log equation on independently sampled Ising chains."""

    ipi_method = "author"
    channels_per_state = 1

    def __init__(self, omega):
        self.omega = omega

    def checkpoint_metadata(self):
        return dict(omega=self.omega, algorithm="db4583f", action_method="exact")

    @torch.no_grad()
    def evaluate(self, H, state, *, need_tangent=True, diagnostics=True):
        from nqs_torch.gradient._amplitude import RealParameterLayout
        from nqs_torch.objective import ObjectiveEvaluation

        if state.n_states != 1 or state.parallel.size != 1 or state.action_method != "exact":
            raise ValueError("author transport needs single-state, single-rank exact action")
        layout = RealParameterLayout(state.model)
        net = state.model.state_view(0)
        x = state.sampling.sample(net, state.sampler_rng)
        system, local, unique = linearize(net, x, H, self.omega)
        energy = local.mean()
        return ObjectiveEvaluation(
            system.r.square().sum(),
            energy.real,
            energy.imag,
            system.force,
            layout,
            diagnostics={
                "unique_kets": unique,
                "observations": len(x),
                "hj_columns": system.t.shape[1],
                "edges": x.numel(),
                "centers": x,
                "h_actions": 1,
            },
            revision=layout.version_signature(),
            ipi=system,
        )


class SpinChains:
    """Independent cold starts. Cache only log probabilities for these small spin spaces."""

    def __init__(self, n):
        self.n = n
        self.chains, self.draws = (4, 64) if n == 10 else (32, 32)

    @torch.no_grad()
    def sample(self, net, rng, initial=False):
        n = self.n
        steps = (max(n, self.draws // 5) + self.draws) * n
        device = rng.device
        values = net.initial if initial else net
        scores = (
            2
            * torch.cat(
                [
                    values(basis(rows, n)).real
                    for rows in torch.arange(1 << n, device=device).split(8192)
                ]
            )
            .cpu()
            .numpy()
        )
        if not np.isfinite(scores).all():
            raise ArithmeticError("nonfinite spin table")
        state = torch.randint(1 << n, (self.chains,), generator=rng, device=device).cpu().numpy()
        masks = (
            1 << torch.randint(n, (steps, self.chains), generator=rng, device=device).cpu().numpy()
        )
        thresholds = (
            torch.rand(masks.shape, generator=rng, device=device, dtype=torch.float64)
            .log()
            .cpu()
            .numpy()
        )
        history = []
        for i, (mask, threshold) in enumerate(zip(masks, thresholds, strict=True), 1):
            proposal = state ^ mask
            state = np.where(scores[proposal] - scores[state] > threshold, proposal, state)
            if i > steps - n * self.draws and i % n == 0:
                history.append(state)
        return basis(torch.as_tensor(np.stack(history, 1).flatten(), device=device), n)
