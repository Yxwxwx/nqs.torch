"""D9 offline source ablation. No configurations are added during optimization."""

import os
import sys
from pathlib import Path
from time import perf_counter

import torch
from common import dev_case, save
from torch import nn

from nqs_torch.driver import ExcitedVMC
from nqs_torch.driver._ipi_path import _candidates, stream_key
from nqs_torch.driver._ipi_trial import PhysicalPanel, RejectedStep, Trial, physical_frame
from nqs_torch.models import SharedBackboneStates
from nqs_torch.models._ipi import AnchoredAmplitudes
from nqs_torch.objective import BlockIPI
from nqs_torch.optimizer import IPISolver
from nqs_torch.vqs import MultiState


class Scalar(nn.Module):
    """One common coefficient for the same frozen perturbative direction."""

    real_amplitudes = True
    head: torch.Tensor
    change: torch.Tensor
    core: torch.Tensor
    amplitude_supports_matrix_scale = True

    def __init__(self, core, head, change):
        super().__init__()
        self.register_buffer("core", core)
        self.register_buffer("head", head)
        self.register_buffer("change", change)
        self.coeff = nn.Parameter(torch.ones((), dtype=torch.float64))

    def amplitude(self, x, *, log_scale=0.0):
        design = (x[:, None] == self.core).all(2).double()
        return (
            design
            @ (self.head + self.coeff * self.change)
            * torch.as_tensor(-log_scale, device=x.device).exp()
        )

    def forward(self, x):
        a = self.amplitude(x)
        return torch.complex(a.abs().log(), a.angle())

    def amplitude_jacobian_blocks(self, x, scale, layout, chunk):
        value = (x[:, None] == self.core).all(2).double() @ self.change * (-scale).exp()
        for i, col in enumerate(value.T):
            yield i, slice(0, 1), col[:, None]


def predict(support, cap):
    tic = perf_counter()
    path = support.path
    rows = _candidates(support.first, path.ms, cap, set(support.target.anchors), whole=True)
    ids = {tuple(x): i for i, x in enumerate(support.source_rows.tolist())}
    z = torch.cat((support.first_order, torch.zeros_like(support.first_order[:1])))
    z = z[[ids.get(x, -1) for x in rows]]
    x = torch.tensor(rows, dtype=torch.long)
    keys, y, _, edges = path._source(x, z)
    mask = torch.tensor([tuple(row) not in support.first_hop for row in keys.tolist()])
    second = keys[mask]
    z2 = -y[mask] / (path.diagonal(second) - support.metadata["energy"])[:, None]
    return (
        x,
        z,
        second,
        z2,
        dict(
            rows=len(x),
            edges=edges,
            kets=len(keys),
            seconds=perf_counter() - tic,
            second_mass=float(z2.norm()),
        ),
    )


@torch.no_grad()
def run(seed):
    folder = Path(os.environ["IPI_RUN"]) / "frozen" / f"D9-{seed}"
    support, (n, k, _, m), _ = dev_case("D9", seed, second=False)
    path = support.path
    data = {cap: predict(support, cap) for cap in (64, 345)}
    idx = path.space.index
    # Read-only, post-fit scoring rows. Never used by a step or trial.
    all_x = idx.unrank(torch.arange(idx.dimension))
    table = torch.cat([support.core, data[64][0]])
    outside = torch.ones(idx.dimension, dtype=torch.bool)
    outside[idx.rank(table)] = False
    distant = torch.tensor([tuple(row) not in support.first_hop for row in all_x.tolist()])
    sampling = support.sampling(n, first=k, capacity=m)
    records = []
    for lam in (0.25, 0.75):
        h = path(lam)
        csr = h.to_scipy_csr(chunk_size=256)

        def score(q):
            hq = torch.from_numpy(csr @ q.numpy())
            frame = physical_frame(q, hq, 0.0)
            res = hq @ frame.rotation - (q @ frame.rotation) * frame.energies
            return dict(
                res=float(res.norm()),
                exterior=float(res[outside].norm()),
                beyond_first=float(res[distant].norm()),
                new_mass=float(frame.q[outside].norm()),
                distant_mass=float(frame.q[distant].norm()),
                max_root=float(frame.residuals.max()),
            )

        for cap, (x, z, second, z2, meta) in data.items():
            q = torch.zeros((idx.dimension, len(support.target.roots)), dtype=torch.float64)
            q[idx.rank(support.core)] = support.coefficients
            q[idx.rank(x)] = lam * z
            records.append(dict(lam=lam, cap=cap, method="first", cost=meta, **score(q)))
            q[idx.rank(second)] += lam**2 * z2
            records.append(dict(lam=lam, cap=cap, method="second", cost=meta, **score(q)))
        target = torch.cat([support.coefficients, lam * data[64][1]])
        fixed = target.clone()
        fixed[len(support.core) :] = 0.0
        for mode in ("scalar", "output", "full"):
            tic = perf_counter()
            if mode == "scalar":
                net = SharedBackboneStates(
                    Scalar(table, fixed, target - fixed), n_states=3, space=path.space
                ).cuda()
            else:
                net = support.model(seed, floor=0.02, device="cuda")
                net.module.core = table.cuda()
                net.module.targets = target.cuda()
                if mode == "output":
                    assert isinstance(net.module, AnchoredAmplitudes)
                    for component in net.module.live.states:
                        component.backbone.hidden.requires_grad_(False)
            st = MultiState(path.space, model=net, n_samples=n, sampling=sampling, seed=seed)
            params = [p for p in net.parameters() if p.requires_grad]
            d = ExcitedVMC(
                h,
                state=st,
                objective=BlockIPI(),
                optimizer=torch.optim.SGD(params, lr=1.0),
                preconditioner=IPISolver(rcond=1e-3),
            )
            snapshots = []
            actions = hj = edges = 0
            for i in range(8):

                def draw(name):
                    return sampling.draw(
                        st.space, stream_key(seed, "sources/" + name, i), device=st.device
                    )

                panel = PhysicalPanel(h, st, draw("B"))
                st.set_fixed_batch(draw("A"))
                d.objective = trial = Trial(panel=panel)
                try:
                    d.step()
                except RejectedStep:
                    pass
                st.set_fixed_batch(None)
                stats = trial.log["design"]
                actions += 1 + panel.calls
                hj += stats["jvp_rows"]
                edges += stats["edges"] + panel.cost()["edges"]
                torch.cuda.synchronize()
                snapshots.append(
                    (
                        i + 1,
                        d.iteration,
                        actions,
                        hj,
                        edges,
                        perf_counter() - tic,
                        [p.detach().clone() for p in params],
                    )
                )
            # No feedback from validation into the optimizer.
            for steps, hits, calls, rows, nnz, seconds, weights in snapshots:
                for p, b in zip(params, weights, strict=True):
                    p.copy_(b)
                q = torch.cat([net.amplitude(x.cuda()).cpu() for x in all_x.split(2048)])
                records.append(
                    dict(
                        lam=lam,
                        cap=64,
                        method=mode,
                        cost=data[64][-1],
                        p=sum(p.numel() for p in params),
                        steps=steps,
                        accepted=hits,
                        calls=calls,
                        hj=rows,
                        edges=nnz,
                        seconds=seconds,
                        **score(q),
                    )
                )
            print(seed, records[-1], flush=True)
    save(folder / f"sources-{os.environ['SLURM_JOB_ID']}.json", records)


if __name__ == "__main__":
    run(int(sys.argv[1]))
