"""Bounded response expansion and complementary folded-spectrum probes."""

from __future__ import annotations

import torch
from _st_block import extract, whiten
from _st_radial import fit_readout


def _complement(x, basis, heads):
    """Remove the current span twice before revealing the remaining tangent rank."""
    q = x @ basis
    norms = torch.linalg.vector_norm(x @ heads, dim=0)
    for _ in range(2):
        heads = heads - basis @ (q.mH @ (x @ heads))
    a = x @ heads
    keep = torch.linalg.vector_norm(a, dim=0) > 1.0e-8 * norms
    if not keep.any():
        return heads[:, :0]
    return heads[:, keep] @ whiten(a[:, keep], truncate=True, rtol=1.0e-8)[0]


def expand(data, start, request, *, diagonal, rounds, limit, heads=None):
    """Train signed heads on one-hop labels, compressing the active space as needed.

    Coefficients refer to a common bank of neural features, including columns
    not yet in the active search. This also works for complex features.
    """
    x, hx = data
    basis = start @ whiten(x @ start, truncate=True)[0]
    if heads is None:
        heads = torch.eye(x.shape[1], device=x.device, dtype=x.dtype)
    if rounds < 0 or basis.shape[1] > limit:
        raise ValueError("invalid expansion or active rank budget")
    c = basis
    history = []
    for k in range(rounds + 1):
        spec = extract(*(data @ basis))
        e = spec.energy
        first, last = request.interval(e)
        if last < first or last + 1 >= len(e) or limit < last + 2:
            raise ArithmeticError("missing guard or insufficient active rank")
        c = basis @ spec.coeff
        r = hx @ c - (x @ c) * e
        entry: dict = dict(round=k, energy=e, residual=r.norm(dim=0), coeff=c, rank=len(e))
        history.append(entry)
        if k == rounds:
            break
        # Train the requested interval plus its immediate lower and upper guards.
        focus = slice(max(0, first - 1), last + 2)
        span = min(len(e), max(last + 2, limit - (last + 2 - focus.start)))
        retained = c[:, :span]
        try:
            against, readout, error = fit_readout(
                x @ retained,
                hx @ retained,
                x @ heads,
                torch.eye(span, dtype=x.dtype, device=x.device)[:, focus],
                e[focus],
                diagonal=diagonal,
            )
        except ArithmeticError as exc:
            entry.update(stop=str(exc))
            break
        new = retained @ against + heads @ readout
        new = _complement(x, retained, new)
        entry.update(prediction_error=error, added=new.shape[1], retained=span)
        if not new.shape[1] or span == limit:
            entry.update(stop="no independent residual direction")
            break
        basis = torch.cat((retained, new[:, : limit - span]), 1)
    return c, history


def boundary_heads(data, basis, edges, *, heads=None):
    """Minimize full-row folded residuals on unseen *directions*, not a projected H squared.

    Return the joint span. The caller must test this span against the original
    one on independent draws, including the prefix below the lower boundary.
    """
    x, hx = data
    if heads is None:
        heads = torch.eye(x.shape[1], device=x.device, dtype=x.dtype)
    locked = basis @ whiten(x @ basis)[0]
    alt = _complement(x, locked, heads)
    if not alt.shape[1]:
        return locked, []
    columns = []
    log = []
    for edge in edges:
        if edge is None:
            continue
        residual = (hx - edge * x) @ alt
        _, s, right = torch.linalg.svd(residual, full_matrices=False)
        vectors = alt @ right[-2:].mH
        columns.append(vectors)
        log.append(dict(edge=edge, residual=s[-2:], coeff=vectors))
    if not columns:
        return locked, []
    fresh = _complement(x, locked, torch.cat(columns, 1))
    return torch.cat([locked, fresh], 1), log
