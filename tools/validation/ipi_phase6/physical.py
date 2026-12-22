"""Phase VI direct physical controls with the frozen single-state heads.

The multi-head control contracts the NES determinant norm and all one-body
insertions by Cauchy--Binet on a fresh importance panel. This is stochastic
physical quadrature, not a determinant-tuple Markov chain. Every head acts
on the same sampled rows, including exact zeros. All quantities are real FP64.
"""

import argparse
import json
import math
import os
from pathlib import Path

import torch
from torch import nn

from nqs_torch.estimator._product_forms import pool_forms, row_action
from nqs_torch.models._vibronic_response import oscillator_responses
from nqs_torch.models.vibronic import Features, low_products, product_values
from nqs_torch.sampler.vibronic import ProductGuide, ProductPanels

from .banks import prepare
from .step import sync
from .systems import operator


class SurfaceHeads(nn.Module):
    """Batch the original scalar heads, with the same seed per feature map."""

    products: torch.Tensor
    theta: nn.Parameter

    def __init__(self, op, count, width, seed):
        super().__init__()
        local = op.local_matrices()
        energies = torch.linalg.eigvalsh(local)
        starts = low_products(energies, op.offset, op.parity, count)
        if len(starts) != count:
            raise ValueError("not enough distinct anchors")
        self.labels = [label for _, label in starts]
        factors = [
            oscillator_responses(local, op.offset, op.parity, label, width + 1, total=op.total)
            for label in self.labels
        ]
        self.register_buffer("products", torch.stack(factors))
        gen = torch.Generator(device=local.device).manual_seed(seed)
        self.features = Features(op.modes, width, gen)
        self.theta = nn.Parameter(local.new_zeros((count, width)))

    def _evaluate(self, x, *, derivative):
        f = product_values(x, self.products.flatten(0, 1)).unflatten(1, self.products.shape[:2])
        hidden = self.features(x.double())[:, None, :]
        a = hidden * self.theta
        z = a.tanh()
        q = f[:, :, 0] + (f[:, :, 1:] * self.theta * (1 + 0.1 * z)).sum(-1)
        if derivative:
            return q, f[:, :, 1:] * (1 + 0.1 * (z + a * (1 - z.square())))
        return q, None

    def values(self, x):
        return self._evaluate(x, derivative=False)[0]

    def forward(self, x):
        return self.values(x).to(torch.complex128).log()

    def proposal(self, total):
        # Equal mass per anchor. The remaining channel mixture covers each
        # tangent and the uniform floor covers nodes of the current state.
        t = self.products.square()
        weights = t.new_full(t.shape[:2], 0.45 / (t.shape[1] - 1))
        weights[:, 0] = 0.50
        laws = t.flatten(0, 1)
        # Merge repeated distributions, preserving mixture weights exactly.
        unique, idx = torch.unique(laws, dim=0, return_inverse=True)
        p = t.new_zeros(len(unique)).index_add_(0, idx, weights.flatten() / len(t))
        return ProductGuide(
            torch.cat((p, p.new_tensor([0.05]))),
            torch.cat((unique, torch.ones_like(unique[:1]))),
            total=total,
        )


def build(cfg):
    family, n, target = cfg["family"], cfg["n"], cfg["target"]
    key = "gs" if family == "bedt" and target == "plus0" else target
    op = operator(family, n, cfg["levels"], key, cfg["device"])
    seed = cfg["seed"]
    if family == "ppp":
        model, e, v = prepare(op, key, cfg["capacity"], seed, response=True, conditioned=True)
    else:
        count = {"plus0": 1, "minus0to16": 17, "plus0to18": 19, "plus0to12": 13}[target]
        model = SurfaceHeads(op, count, cfg["capacity"], seed)
        e, v = None, model.proposal(getattr(op, "total", None))
    return op, model, ProductPanels(e, v, cfg["count"], seed + 901)


def collapse(pool):
    rows, p = pool
    x, inv = torch.unique(rows, dim=0, return_inverse=True)
    w = p.new_zeros(len(x)).index_add_(0, inv, (-p).exp()) / len(p)
    return x, w


def nes_system(overlap, action, k):
    """Contract the joint NES force and horizontal metric from weak forms.

    Columns are the k physical states followed by their head-major tangents.
    Only the first k columns of H are needed. Projection uses the original
    (generally asymmetric) sampled bra--ket matrix.
    """
    s = overlap[:k, :k]
    e, u = torch.linalg.eigh(s)
    if not (e[0] > 1.0e-12 * e[-1] and e[-1] > 0):
        raise ArithmeticError("rank_deficient_nes")
    inv = (u / e) @ u.T
    root = (u / e.sqrt()) @ u.T
    cross = overlap[k:, :k] @ inv
    horizontal = overlap[k:, k:] - cross @ overlap[:k, k:]
    # Tr(T_i^T T_j) contains the full head coupling from S^{-1}.
    m = len(horizontal) // k
    metric = horizontal.view(k, m, k, m) * inv[:, None, :, None]
    residual = (action[k:, :k] - cross @ action[:k, :k]) @ inv
    force = 2 * residual.view(k, m, k).diagonal(dim1=0, dim2=2).T.flatten()
    small = root @ action[:k, :k] @ root
    roots = torch.linalg.eigvalsh((small + small.T) / 2)
    return metric.reshape_as(horizontal), force, roots, e


def surface_forms(op, model, pool):
    x, w = collapse(pool)
    k = model.theta.shape[0]
    width = k + model.theta.numel()
    gram = w.new_zeros(width, width)
    action = w.new_zeros(width, k)
    for block, wt in zip(x.split(512), w.split(512), strict=True):
        # Stream the tangent by physical row. No Jacobian over all rows or
        # derivative through the one-hop Hamiltonian is needed.
        q, j = model._evaluate(block, derivative=True)
        assert j is not None
        basis = torch.cat((q, j.flatten(1)), 1)
        left = basis.T * wt
        gram.addmm_(left, basis)
        _, hq = row_action(op, block, model.values, 1.0, edge_chunk=2048)
        action.addmm_(left, hq)
    return gram, action, len(x), 0


def chain_forms(op, model, pools):
    chart = model.chart()

    def compact(pool):
        rows, w = collapse(pool)
        return rows, -(w * len(w)).log()

    d, v = map(compact, pools)
    gram, action = pool_forms(op, chart.left, chart.right, chart.mix, d, v, 1.0)
    return gram, action, len(d[0]), len(v[0])


def solve(metric, force, ridge):
    system = (metric + metric.T) * 0.5
    system.diagonal().add_(ridge)
    update = torch.cholesky_solve(force[:, None], torch.linalg.cholesky(system)).flatten()
    err = (system @ update - force).norm() / force.norm().clamp_min(torch.finfo(force.dtype).tiny)
    if not (err < 1.0e-8 and update.isfinite().all()):
        raise ArithmeticError("sr_residual")
    return update, err


@torch.no_grad()
def run(cfg, out):
    start = sync(cfg["device"])
    out.mkdir(parents=True, exist_ok=True)
    with (out / "config.json").open("x") as f:
        json.dump(cfg, f, sort_keys=True)
    op, model, panels = build(cfg)
    chain = cfg["family"] == "ppp"
    k = 1 if chain else len(model.theta)
    checkpoints = {}
    limit = cfg["steps"]
    init = sync(cfg["device"]) - start
    reason = "step_limit"
    done = 0
    with (out / "segments.jsonl").open("x") as trace:
        for i in range(limit):
            before = panels.cursor
            try:
                if chain:
                    gram, action, n1, n2 = chain_forms(op, model, panels.pools())
                else:
                    gram, action, n1, n2 = surface_forms(op, model, panels.joint())
                metric, force, roots, eig = nes_system(gram, action, k)
                update, err = solve(metric, force, cfg["ridge"])
                rate = cfg["rate"] * min(1.0, (limit - i) / (limit * 0.4))
                scale = min(rate, cfg["cap"] * math.sqrt(k) / max(float(update.norm()), 1e-30))
                proposed = model.theta - scale * update.reshape_as(model.theta)
                if not (proposed.isfinite().all() and roots.isfinite().all()):
                    raise ArithmeticError("nonfinite_update")
            except (ArithmeticError, getattr(torch.linalg, "LinAlgError")) as exc:
                reason = "numerical_failure"
                print(
                    json.dumps(dict(step=i + 1, cursor=before, accepted=False, error=str(exc))),
                    file=trace,
                )
                break
            model.theta.copy_(proposed)
            done = i + 1
            elapsed = sync(cfg["device"]) - start
            event = dict(
                step=done,
                cursor=before,
                next_cursor=panels.cursor,
                seconds=elapsed,
                accepted=True,
                rate=scale,
                sr_residual=float(err),
                norm=float(update.norm()) * scale,
                min_eig=float(eig[0]),
                max_eig=float(eig[-1]),
                roots_before=roots.tolist(),
                unique_rows=n1,
                unique_phonon_rows=n2,
            )
            print(json.dumps(event, allow_nan=False), file=trace, flush=True)
            if done == 1 or done % 25 == 0:
                checkpoints[done] = model.theta.cpu().clone()
                print(done, elapsed, float(roots[0]), float(roots[-1]), flush=True)
            if elapsed >= cfg["seconds"] - max(1.0, 2 * elapsed / done):
                reason = "time_limit"
                break
    checkpoints[done] = model.theta.cpu().clone()
    torch.save(
        dict(
            model=model.state_dict(),
            checkpoints=checkpoints,
            cursor=panels.cursor,
            labels=getattr(model, "labels", None),
        ),
        out / "branch.pt",
    )
    summary = dict(
        tau=1.0,
        wall=sync(cfg["device"]) - start,
        initial_seconds=init,
        job=os.environ["SLURM_JOB_ID"],
        reason=reason,
        steps=done,
        states=k,
        parameters=model.theta.numel(),
        cursor=panels.cursor,
    )
    with (out / "summary.json").open("x") as f:
        json.dump(summary, f, allow_nan=False)
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("family")
    p.add_argument("n", type=int)
    p.add_argument("levels", type=int)
    p.add_argument("target")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=104109)
    p.add_argument("--capacity", type=int, default=144)
    p.add_argument("--count", type=int, default=8192)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--seconds", type=int, default=900)
    p.add_argument("--ridge", type=float, default=1.0e-3)
    p.add_argument("--cap", type=float, default=0.15)
    p.add_argument("--rate", type=float, default=0.2)
    args = vars(p.parse_args())
    dest = args.pop("out")
    run(args, dest)
