"""IID error versus global draw count, with frozen parameters and an independent dense reference."""

import argparse
import json

import torch
from shifted_target import C, Table, basis, hubbard

from nqs_torch.objective import ShiftedTarget
from nqs_torch.sampler import GuidedMixture
from nqs_torch.vqs import MultiState


def run(replicas):
    h = hubbard()
    torch.manual_seed(734)
    model = Table(h.space)
    target = ShiftedTarget(-0.65, 0.08)
    x = basis(h)
    psi = model.amplitude(x, log_scale=0.0)
    action = target.omega * psi - torch.as_tensor(h.to_scipy_csr().toarray(), dtype=C) @ psi
    z = torch.vdot(psi, action) / torch.vdot(psi, psi)
    v = (action - z * psi).abs().square().sum() / psi.abs().square().sum()
    loss = z.real / (z.abs().square() + v + target.eta**2)
    grad = torch.autograd.grad(loss, model.values)[0].flatten()
    reference = torch.cat((torch.stack((target.omega - z.real, loss, v)), grad)).detach()
    for n in (128, 1024, 8192):
        observations = []
        for i in range(replicas):
            state = MultiState(
                h.space,
                model=model,
                sampling=GuidedMixture(mode="importance"),
                n_samples=n,
                seed=70000 + i,
            )
            result = target.evaluate(h, state)
            variance = result.force.new_tensor(result.diagnostics["variance_phys"])
            values = torch.stack((result.physical_energy, result.loss, variance))
            observations.append(torch.cat((values, result.force)))
        errors = torch.stack(observations) - reference

        def report(data):
            return dict(
                bias=data.mean(0).tolist(),
                rmse=float((data.square().sum(1).mean()).sqrt()),
                standard_error=float((data.var(0).sum() / replicas).sqrt()),
            )

        print(
            json.dumps(
                dict(
                    draws=n,
                    replicas=replicas,
                    energy=report(errors[:, :1]),
                    loss=report(errors[:, 1:2]),
                    variance=report(errors[:, 2:3]),
                    force=report(errors[:, 3:]),
                    reference=reference.tolist(),
                    errors=errors.tolist(),
                )
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicas", type=int, default=128)
    run(parser.parse_args().replicas)
