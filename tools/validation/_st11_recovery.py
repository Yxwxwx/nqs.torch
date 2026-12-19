"""Label-free paired controls for Direct BST and physical resolvent descent."""

from types import SimpleNamespace
from typing import Any

import torch
from _st11_sampled import _EdgeTable
from _st_direct import _affine_design, _project
from _st_step import pole_limited_rate

from nqs_torch.distributed import SampleParallel
from nqs_torch.gradient._amplitude import RealParameterLayout
from nqs_torch.gradient._grassmann import whiten
from nqs_torch.objective._block_shifted import _measure, _trace


def generator(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def plain(obj) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [plain(v) for v in obj]
    return obj


class Panel:
    """Draw each CSR once and keep one quadrature through the entire solve."""

    def __init__(self, h, model, batch, omega, *, threshold=0.001, tile=16):
        self.model = model
        self.batch = batch
        self.h = h
        self.x = batch.configurations
        self.shift = omega
        self.threshold = threshold
        self.execution = "auto"
        self.stats = {}
        self.chunk = 4096
        self.layout = RealParameterLayout(model)
        self.scale = self.x.new_zeros((1, model.n_states), dtype=torch.float64)
        logw = batch.normalized_weights().log() - batch.log_measure
        self.weights = ((logw - logw.max()) * 0.5).exp()
        if not self.weights.isfinite().all() or ((self.weights == 0) & logw.isfinite()).any():
            raise ArithmeticError("quadrature range exceeded")
        self.tables = [
            _EdgeTable(self, x, w)
            for x, w in zip(self.x.split(tile), self.weights.split(tile), strict=True)
        ]

    def draw(self, draws, seed, name):
        rng = generator(self.x.device, seed)
        return [table.draw(draws, rng, name) for table in self.tables]

    def values(self, ops):
        parts = []
        for op in ops:
            f = torch.cat([self.model.amplitude(x) for x in op.states.split(8192)])
            if f.is_complex():
                raise TypeError("real SA-NNBF expected")
            parts.append(op.apply(f, self.shift))
        return torch.cat(parts, dim=1)

    def jacobian(self, ops=None):
        def inputs(physical):
            if physical:
                yield None, self.x
            else:
                assert ops is not None
                for block in ops:
                    yield block, block.states

        kwargs = SimpleNamespace(**vars(self), _inputs=inputs)
        return _affine_design(
            kwargs, self.weights.new_empty((len(self.x), self.scale.shape[1])), ops is None
        )

    def diagnostics(self, x, y):
        loss, _, zx, metric, diag, r = _trace(x, y, None, horizontal=True)
        assert r is not None
        diag.update(_measure(x, y, zx, metric.z, self.shift, SampleParallel(), self.batch))
        diag.update(loss=loss, inverse_residual=r.norm(dim=0))
        return diag


def solve(raw, metric, residual, *, ridge=0.1):
    t = _project(raw, metric)
    target = (2 * residual).flatten()
    force = t.T @ target
    k = t @ t.T
    k.diagonal().add_(ridge)
    alpha = torch.linalg.solve(k, target)
    d = t.T @ alpha
    norm = force.norm()
    if not 0 < norm < float("inf"):
        raise ArithmeticError("no finite nonzero projected force")
    primal = (t.T @ (t @ d) + ridge * d - force).norm() / norm
    if not primal <= 1e-8:
        raise ArithmeticError(f"primal defect {float(primal):.4g}")
    info = dict(
        force_norm=norm,
        sr_primal=primal,
        direction_norm=d.norm(),
        ridge=ridge,
        target_norm=target.norm(),
        fit_norm=(t @ d).norm(),
        effective_fit=(t @ d).norm() / target.norm(),
    )
    return force, d, info


def direct(x, y, raw, *, ridge=0.1):
    loss, _, _, metric, diag, r = _trace(x, y, None, horizontal=True)
    assert r is not None
    g, d, info = solve(raw, metric, r, ridge=ridge)
    info.update(loss=loss, poles=diag["poles"], inverse_residual=r.norm(dim=0))
    return g, d, info


def limited(d, rate, cap, poles=None):
    pole_rate = pole_limited_rate(rate, poles) if poles is not None else rate
    applied = min(pole_rate, cap / float(d.norm()))
    return applied, dict(
        rate=applied,
        pole_cap=pole_rate < rate,
        l2_cap=applied < pole_rate,
        displacement=d.norm() * applied,
    )


def change(layout, base, delta):
    for p, x, dp in zip(layout.parameters, base, layout.unflatten(delta), strict=True):
        p.copy_(x + dp)


def mix_jacobian(raw, mix):
    return raw if mix is None else (raw.transpose(1, 2) @ mix).transpose(1, 2)


def subspace(a, b):
    q = a @ whiten(a)[0]
    p = b @ whiten(b)[0]
    return (p - q @ (q.mH @ p)).norm()


def frame(x, y):
    z, _ = whiten(x)
    a = (x @ z).mH @ (y @ z)
    return torch.linalg.eigh(-0.5 * (a + a.mH)), z


class Centers:
    """A persistent physical chain bank and a disjoint pilot for fixed head scales."""

    def __init__(self, h, model, scheme, rows, seed, *, initial=None):
        from nqs_torch.sampler import MeasureSamplerState

        self.h, self.model, self.scheme, self.rows = h, model, scheme, rows
        self.n = min(36, rows)
        if rows % self.n or scheme not in ("original", "fixed", "long", "pool"):
            raise ValueError("invalid configuration of physical chain experiment")
        self.device = next(model.parameters()).device
        self.rng = generator(self.device, seed)
        self.pilot_rng = generator(self.device, seed + 100000003)
        self.scales = self.weights = self.ess = None
        self.state = None
        self.bank = initial
        self.refreshes = 0
        if initial is not None:
            selected = torch.randint(
                len(initial), (self.n,), generator=self.rng, device=self.device
            )
            self.state = MeasureSamplerState(configurations=initial[selected].clone())

    def build(self, n, *, pilot=False):
        from nqs_torch.sampler import GuidedMixture

        return GuidedMixture(
            mode="metropolis",
            guide=self.h.space.constrained_proposal,
            n_chains=n,
            guide_strength=0.001,
            n_discard=64 if pilot or self.scheme == "long" else 16,
            sweep_size=2,
            component_weights=None if pilot else self.weights,
            fixed_component_log_scales=None if pilot else self.scales,
        )

    def calibrate(self):
        from tools.nes_sa_nnbf import balanced_component_weights

        s = self.build(self.n, pilot=True)
        b, _ = s.sample_measure(
            self.h.space, self.model, n_samples=self.n * 8, generator=self.pilot_rng
        )
        self.scales = self.model(b.configurations).real.amax(0).tolist()
        if self.bank is not None:
            other = self.model(self.bank).real.amax(0).tolist()
            self.scales = list(map(max, self.scales, other))
        p = self.build(self.n)
        fit, _ = p.sample_measure(
            self.h.space, self.model, n_samples=self.n * 8, generator=self.pilot_rng
        )
        self.weights, self.ess = balanced_component_weights(
            self.model, fit, self.scales, SampleParallel(), 4096
        )
        if self.weights is None:
            raise ArithmeticError("insufficient pilot coverage")
        self.refreshes += 1

    @torch.no_grad()
    def draw(self, step):
        if self.scheme == "pool":
            from shifted_campaign import make_pool

            if not hasattr(self, "pool"):
                self.pool = make_pool(self.h, SimpleNamespace(seed=self.rng.initial_seed()))
            views = [self.model.state_view(i) for i in range(self.model.n_states)]
            batch, _ = self.pool.sample_measure(
                self.h.space,
                views,
                n_samples=self.rows,
                generator=self.rng,
                parallel=SampleParallel(),
                chunk_size=4096,
            )
            return batch, dict(scheme=self.scheme, support=len(batch.configurations))
        if self.scheme != "original" and step % 128 == 0:
            self.weights = None
            self.calibrate()
        s = self.build(self.n)
        extra = 0
        if self.state is not None and self.scheme == "long":
            extra = 64 if step == 0 else 7
            self.state, _ = s.warmup_measure(
                self.h.space, self.model, n_sweeps=extra, generator=self.rng, state=self.state
            )
        discarded = s.n_discard if self.state is None else extra
        b, self.state = s.sample_measure(
            self.h.space, self.model, n_samples=self.rows, generator=self.rng, state=self.state
        )
        d = s.diagnostics
        v = self.model(b.configurations).real
        terms = 2 * v - b.log_measure[:, None]
        counts = (terms - terms.amax(dim=0)).exp()
        return b, dict(
            scheme=self.scheme,
            support=len(b.configurations.unique(dim=0)),
            pilot_ess=self.ess,
            scales=d["component_log_scales"],
            mixture=self.weights,
            acceptance=d["acceptance_rate"],
            refreshes=self.refreshes,
            attempts=(discarded + self.rows // self.n) * 2,
            component_ess=counts.sum(0).square() / counts.square().sum(0),
            dominant=torch.bincount((terms - terms.logsumexp(0)).argmax(1), minlength=v.shape[1]),
        )


def matched(h, a, source=None, *, guard=False):
    """Use the same affine maps, including every original network for a warm readout."""
    import json

    from shifted_campaign import family, param_sha, sha

    from nqs_torch.checkpoint import load_model_state
    from tools.nes_sa_nnbf import build_states

    count = a.heads + int(guard)
    net = family(h, 16 * a.seed, a.width, count, sets=a.sets, device=a.device, execution="auto")
    if not a.full:
        return net
    spec = json.loads((a.inputs / f"{a.case}.json").read_text())
    recipe = json.loads((a.inputs / f"{a.case}.nes.json").read_text())
    recipe.update(seed=16 * a.seed)
    other = build_states(h.space, recipe, spec, torch.device(a.device)).eval()
    if source:
        seal = json.loads(
            source.with_name("seal-" + source.stem.split("-")[-1] + ".json").read_text()
        )
        if sha(source) != seal["checkpoint_sha"]:
            raise ValueError("wrong source checkpoint")
        if guard:
            other.load_state_dict(load_model_state(source))
            for p, v in zip(net.parameters(), other.parameters(), strict=True):
                p.copy_(v)
        else:
            net.load_state_dict(load_model_state(source))
            for v, p in zip(other.parameters(), net.parameters()):
                v.copy_(p)
        if param_sha(net) != seal["parameter_sha"]:
            raise ValueError("wrong source parameter fingerprint")
    if count > other.n_states:
        raise ValueError("unmatched extra neural heads")
    assert hasattr(net, "states") and isinstance(net.states, torch.nn.ModuleList)
    for head, ref in zip(net.states, other.states[:count], strict=True):
        for p, v in zip(head.parameters(), ref.parameters(), strict=True):
            torch.testing.assert_close(p, v, rtol=0, atol=0)
    witness = h.space.constrained_proposal.sample(96, generator=generator(a.device, 181))[0]
    torch.testing.assert_close(
        net.amplitude(witness), other.amplitude(witness)[:, :count], rtol=1e-10, atol=1e-13
    )
    return net
