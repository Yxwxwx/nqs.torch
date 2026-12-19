"""Held-row tests of full and residual resolvent fits on the same physical state."""

import json
import os

import _st11_recovery as r
import _st11_residual as rc
import _st11_resolvent as b
import shifted_campaign as w
import torch
from _st11_window import Window, clock, equation
from shifted_window import inputs
from shifted_window_study import options


def projection(eq, model):
    x, mx = eq.evaluate(model)
    return rc.ritz(x, eq.center * x - mx.real, eq.center, eq.eta)


def audit(fit, panel, source):
    # Do not refit coefficients, renormalize the trained RHS or align using labels.
    rows = [panel.evaluate(model) for model in fit.models]
    x = rows[0][0]
    c = fit.coefficients
    value = torch.cat([row[0] for row in rows], 1).to(c.dtype) @ c
    lhs = torch.cat([row[1] for row in rows], 1) @ c
    result = b.check_equation(x, value, lhs, panel.eta)
    z = source.basis.to(c.dtype)
    q = x @ source.basis
    hq = (panel.center * x - rows[0][1].real) @ source.basis
    residual = hq - q * source.energies
    rhs = residual * source.diagonal()
    defect = (lhs - panel.eta * x) @ z
    sizes = rhs.norm(dim=0)
    result.update(
        physical_residual=residual.norm(dim=0),
        rd_norm=sizes,
        column_error=defect.norm(dim=0),
        correction_error=[
            float(n / d) if d > 0 else None for n, d in zip(defect.norm(dim=0), sizes, strict=True)
        ],
        actions=len(rows),
        kets=len(rows) * panel.counts()["kets"],
        edges=len(rows) * panel.counts()["edges"],
    )
    return result


@torch.no_grad()
def study(a):
    torch.set_default_dtype(torch.float64)
    start = clock(a.device)
    h = inputs(a)
    model = r.matched(h, a)
    trial = Window(h, model, a)
    root = a.root / a.case / str(a.seed)
    root.mkdir(parents=True, exist_ok=True)
    path = root / ("exact.jsonl" if a.exact else "sampled.jsonl")
    panel = equation(h, model, trial.draw("basis"), a, a.seed * 1000, a.exact)[0]
    outer = trial.draw("outer")
    held = [equation(h, model, trial.draw(k), a, 0, True)[0] for k in ("audit", "repeat")]
    weight = outer.normalized_weights().sqrt()
    ox = outer.configurations
    x = model.amplitude(ox) * weight[:, None]
    jac = b.center_design(model, ox, weight)
    f = projection(panel, model)
    identity = w.param_sha(model)
    with path.open("x") as output:

        def write(data):
            output.write(json.dumps(r.plain(data), allow_nan=False) + "\n")
            output.flush()

        write(
            dict(
                case=a.case,
                device=a.device,
                seed=a.seed,
                job=os.environ["SLURM_JOB_ID"],
                source=identity,
                window=a.window,
                panel=panel.counts(),
                support=len(panel.x),
                audit=[p.counts() for p in held],
                energies=f.energies,
                residual=f.residual.norm(dim=0),
                skew=f.skew,
                setup_actions=1,
                setup_s=clock(a.device) - start,
            )
        )
        base = None
        for arm in ("full", "raw", "scaled", "adaptive", "full8"):
            begin = clock(a.device)
            if arm in ("full", "full8"):
                fit = b.fit(model, panel, panel, 4 if arm == "full" else 8, ridge=0.1)
                actions = len(fit.models)
                stats = fit.info[-1]
            else:
                sol = rc.fit(
                    model,
                    panel,
                    normalize=arm != "raw",
                    adaptive=arm == "adaptive",
                    ridge=0.1,
                    export=True,
                )
                fit = sol.response
                assert fit is not None
                actions = sol.info["h_actions"]
                stats = sol.info
                # Check the independently evaluable response in the source gauge.
                phi = fit.response(panel.x) * panel.weights[:, None]
                expect = sol.frame.q * sol.frame.diagonal() + sol.delta
                torch.testing.assert_close(
                    phi @ sol.frame.basis.to(phi.dtype), expect, rtol=1e-7, atol=1e-9
                )
            elapsed = clock(a.device) - begin
            begin = clock(a.device)
            kx = b.window_action(x, fit.response(ox) * weight[:, None])
            d, g, info = b.physical(x, kx, jac, 0.1)
            if base is None:
                base = d
            cosine = d @ base / (d.norm() * base.norm())
            sr = clock(a.device) - begin
            begin = clock(a.device)
            checks = [audit(fit, p, f) for p in [panel, *held]]
            write(
                dict(
                    arm=arm,
                    fit=stats,
                    updates=fit.inner,
                    actions=actions,
                    kets=actions * panel.counts()["kets"],
                    edges=actions * panel.counts()["edges"],
                    outer=info,
                    cosine_full=cosine,
                    force=g.norm(),
                    sr=d.norm(),
                    training=checks[0],
                    held=checks[1:],
                    times=dict(response=elapsed, physical=sr, audit=clock(a.device) - begin),
                )
            )
    assert w.param_sha(model) == identity


if __name__ == "__main__":
    study(options())
