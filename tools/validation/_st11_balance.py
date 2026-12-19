"""Independent calibration and physical sampling for sealed and development models."""

import torch

from nqs_torch.distributed import SampleParallel
from nqs_torch.sampler import GuidedMixture, MeasureSamplerState
from nqs_torch.sampler.rules import CompositeRule, UniformExcitationRule
from tools.nes_sa_nnbf import balanced_component_weights, physical_proposal


@torch.no_grad()
def balanced(h, model, seed, bank, *, chains=8, sweeps=16, burn=128, device="cuda"):
    """Fit scales independently of production and freeze both proposal and measure."""

    def rng(i):
        return torch.Generator(device=device).manual_seed(seed + i)

    guide = h.space.constrained_proposal

    def initial(i, n):
        g = rng(i)
        n0 = n // 2 if bank is not None else 0
        x = guide.sample(n - n0, generator=g)[0]
        if bank is not None:
            idx = torch.randint(len(bank), (n0,), device=device, generator=g)
            x = torch.cat((x, bank[idx]))
        return MeasureSamplerState(configurations=h.space.check(x))

    def sampler(n, scales=None, weights=None):
        return GuidedMixture(
            mode="metropolis",
            guide=guide,
            rule=CompositeRule(
                (UniformExcitationRule(include_doubles=False), UniformExcitationRule())
            ),
            fixed_component_log_scales=scales,
            component_weights=weights,
            n_chains=n,
            guide_strength=0.001,
            guide_jump_prob=0.02,
            sweep_size=4,
            n_discard=burn,
        )

    def sample(s, g, state, steps):
        state, _ = s.warmup_measure(h.space, model, n_sweeps=burn, generator=g, state=state)
        return s.sample_measure(
            h.space, model, n_samples=s.n_chains * steps, generator=g, state=state
        )[0]

    boot = sample(sampler(chains * 4), rng(2), initial(1, chains * 4), 16)
    seeds = boot.configurations if bank is None else torch.cat((bank, boot.configurations))
    scales = model(seeds).real.amax(0).tolist()
    table = dict(max_rows=200000, max_centers=16, rule_probability=0.5, table_probability=0.8)
    pilot = sampler(chains * 4, scales)
    physical_proposal(h, model, pilot, seeds, table, 4096)
    fit = sample(pilot, rng(4), initial(3, chains * 4), 32)
    weights, ess = balanced_component_weights(model, fit, scales, SampleParallel(), 4096)
    if weights is None:
        raise ArithmeticError("pilot could not resolve all heads")
    frozen = sampler(chains, scales, weights)
    table_info, log_mass = physical_proposal(
        h, model, frozen, torch.cat((seeds, fit.configurations)), table, 4096
    )
    blocks = []
    accept = []
    origin = []
    for i in range(8):
        st = initial(10 + 2 * i, chains)
        origin.append(st.configurations.clone())
        blocks.append(sample(frozen, rng(11 + 2 * i), st, 2 * sweeps))
        accept.append(frozen.diagnostics["acceptance_rate"])
    x = torch.cat([b.configurations for b in blocks])
    log_u = torch.cat([b.log_measure for b in blocks])
    torch.testing.assert_close(
        frozen.fixed_log_measure(h.space, model, x), log_u, atol=1e-9, rtol=1e-10
    )
    return dict(
        x=x,
        log_u=log_u,
        chain=torch.cat([b.chain_ids for b in blocks]),
        index=torch.cat([b.time_ids for b in blocks]),
        batch=torch.arange(8, device=device).repeat_interleave(chains * 2 * sweeps),
        acceptance=accept,
        anchors=scales,
        mixture=weights,
        pilot_ess=ess,
        starts=torch.stack(origin),
        pilot_x=fit.configurations,
        pilot_log_u=fit.log_measure,
        table_sha=table_info["table_sha256"],
        log_mass=log_mass,
        seed=seed,
        chains=chains,
        burn=burn,
        sweeps=sweeps,
    )
