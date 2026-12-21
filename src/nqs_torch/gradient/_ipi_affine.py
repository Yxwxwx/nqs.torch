"""Exact local HJ by ket tiles and affine output stripes."""

import torch


def _segments(block, tile):
    """Group only existing edges. One metadata transfer per stencil."""
    m = len(block.centers)
    key = (block.ket // tile) * m + block.bra
    order = key.argsort(stable=True)
    ids, counts = key[order].unique_consecutive(return_counts=True)
    segments = {}
    offset = 0
    for code, size in torch.stack((ids, counts), 1).tolist():
        k, i = divmod(code, m)
        segments.setdefault(k, []).append((i, slice(offset, offset + size)))
        offset += size
    return block.ket[order] % tile, block.values[order], segments


def contract_affine(rows, block, view, factors, source, limit, *, tile=16384, stripe=256):
    """Compute (J, (shift-H)J) before horizontal projection. No conjugation on H."""
    tile = min(tile, rows.chunk)
    ket, edge, segments = _segments(block, tile)
    centers = block.centers[block.order]
    # Index the selected guard once, in exactly the order used by GuardDesign.
    selected = None
    if limit and rows.cache is block and rows.parallel.size == 1:
        _, _, selected, _ = source.select(limit)
        if selected is None:
            selected = torch.arange(len(block.states), device=centers.device)
    cache = {}

    def parts(indices):
        order = indices.argsort()
        counts = torch.bincount(indices // tile, minlength=(len(block.states) + tile - 1) // tile)
        return list(
            zip(
                order.split(counts.tolist()),
                (indices[order] % tile).split(counts.tolist()),
                strict=True,
            )
        )

    positions = parts(centers)
    guarded = parts(selected) if selected is not None else []
    # First reduce over unique bras. Repeated draws receive the same derivative.
    for k, states in enumerate(block.states.split(tile)):
        dst, src = positions[k]
        for j, cols, d, f in factors(states, rows.scale, rows.layout):
            d = d.to(view.dtype)
            f = f.to(view.dtype)
            width = f.shape[1]
            if selected is not None:
                key = (j, cols.start)
                if key not in cache:
                    cache[key] = view.new_empty((len(selected), cols.stop - cols.start))
                gd, gs = guarded[k]
                cache[key][gd] = (d[gs, :, None] * f[gs, None, :]).flatten(1)
            view[0, dst, j, cols] = (d[src, :, None] * f[src, None, :]).flatten(1)
            for i, sl in segments.get(k, ()):
                idx = ket[sl]
                weighted = f[idx] * edge[sl, None].to(view.dtype)
                target = view[1, i, j, cols].view(-1, width)
                for start in range(0, d.shape[1], stripe):
                    cut = slice(start, start + stripe)
                    target[cut].addmm_(d[:, cut].index_select(0, idx).T, weighted, alpha=-1)
    # Reorder in parameter tiles so the scratch does not scale as a second full design.
    for j in range(view.shape[2]):
        for y in view[:, :, j].split(8192, dim=-1):
            y[1].copy_(y[1, block.order] + (rows.shift - block.diag[block.order, None]) * y[0])
            y.mul_(block.scale[None, :, None])
    for (j, start), v in cache.items():
        source.cached.append((j, slice(start, start + v.shape[1]), v))
    if cache:
        source.cache_limit = limit
