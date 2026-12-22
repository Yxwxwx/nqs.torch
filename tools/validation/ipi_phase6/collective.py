"""Small response dictionary with correlated relaxation of spectator modes."""

import torch


@torch.no_grad()
def return_products(op, products, label):
    """Preserve the first ladder and append products on the returning surface.

    Use positive-gap propagation only for the first hop. On return, replace
    each passive-mode Hamiltonian by a convex interpolation between the two
    local matrices. Neither operation evaluates an inverse or uses root data.
    """
    local = op.local_matrices().cpu()
    values, basis = torch.linalg.eigh(local)
    active = op.parity.cpu().nonzero().flatten()
    n = local.shape[1]
    modes = torch.arange(n)
    occ = torch.tensor(label)
    side = int(1 - int(occ[active].sum()) % 2)
    origin = basis[side, modes, :, occ]
    dest = 1 - side
    gap = (
        op.offset.cpu()[dest]
        - op.offset.cpu()[side]
        + values[dest, :, 0].sum()
        - values[side, modes, occ].sum()
    )
    if not (gap > 0 and len(active) < n):
        raise ValueError("a separated opposite surface and passive modes are required")
    if not torch.allclose((products[0].cpu() * origin).sum(1).abs(), origin.new_ones(n)):
        raise ValueError("wrong initial product")
    labels = []
    for a in active.tolist():
        for b in active.tolist():
            for delta in (-1, 1):
                for step in (-1, 1):
                    k = occ.clone()
                    k[a] += delta
                    if not 0 <= k[a] < op.levels:
                        continue
                    k[b] += step
                    if (
                        0 <= k[b] < op.levels
                        and (op.total is None or int(k.sum()) <= op.total)
                        and tuple(k.tolist()) not in labels
                    ):
                        labels.append(tuple(k.tolist()))
    u = basis[dest]
    coeff = (u.mT @ origin.unsqueeze(2)).squeeze(2)

    def filtered(t):
        damp = torch.exp(-t * (values[dest] - values[dest, :, :1]))
        vec = (u @ (coeff * damp).unsqueeze(2)).squeeze(2)
        return vec / vec.norm(dim=1, keepdim=True)

    def products_on_return():
        # Static displaced basis functions account for the bath moving
        # collectively, even when many sites individually have low occupancy.
        for fraction in (0.005, 0.02, 0.08, 0.25, 0.5):
            _, z = torch.linalg.eigh(torch.lerp(local[side], local[dest], fraction))
            yield z[modes, :, occ]
        # The active oscillator double ladder returns with the full
        # relaxation profile generated on the other surface.
        for t in (0.1, 0.35, 0.75, 1.5, 2.5, 4.0, 6.0, 10.0):
            yield filtered(t)

    extra = []
    for v in products_on_return():
        for indices in labels:
            z = v.clone()
            z[active] = basis[side, active, :, torch.tensor(indices)[active]]
            extra.append(z)
            if len(extra) == len(products) // 3:
                break
        if len(extra) == len(products) // 3:
            break
    if not extra or len(extra) >= len(products):
        raise ValueError("insufficient bank capacity for return probes")
    return torch.cat((products[: -len(extra)], torch.stack(extra).to(products)))
