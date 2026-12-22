"""Finite oscillator response banks constructed without a product-space index."""

from collections import deque
from math import log

import torch


@torch.no_grad()
def oscillator_responses(local, offsets, flips, label, width, *, total=None):
    """Local products reachable from an anchor via linear vibronic couplings.

    Each free mode has two ordered local eigenbases. Positive-gap opposite
    surfaces also admit separable imaginary-time response *probes*. They do
    not enter the signed solve as an inverse or replace negative curvature.
    """
    if width < 1:
        raise ValueError("the anchor requires at least one channel")
    # The library is small, built once. Avoid a device sync at every queue pop.
    device = local.device
    energy, orbitals = torch.linalg.eigh(local.cpu())
    parity = flips.cpu().bool()
    modes = torch.arange(len(label))
    levels = energy.shape[-1]
    active = parity.nonzero().flatten().tolist()
    quiet = (~parity).nonzero().flatten().tolist()
    label = tuple(label)
    if (
        not active
        or not label
        or min(label) < 0
        or max(label) >= levels
        or (total is not None and sum(label) > total)
    ):
        raise ValueError("invalid oscillator anchor")

    def surface(occ):
        return 1 - sum(occ[i] for i in active) % 2

    def eigenproduct(occ):
        return orbitals[surface(occ), modes, :, list(occ)]

    anchor = eigenproduct(label)
    bank = [anchor]
    queue = deque([label])
    seen = {label}
    branches = []
    side = surface(label)
    other = 1 - side
    gap = float(offsets[other] - offsets[side]) + float(
        energy[other, :, 0].sum() - energy[side, modes, list(label)].sum()
    )

    def add_neighbors(occ, sites):
        for j in sites:
            for sign in (-1, 1):
                if not 0 <= occ[j] + sign < levels or (
                    total is not None and sum(occ) + sign > total
                ):
                    continue
                target = occ[:j] + (occ[j] + sign,) + occ[j + 1 :]
                if target not in seen:
                    queue.append(target)
                    seen.add(target)

    add_neighbors(label, active)
    queue.popleft()

    def propagated(occ, t):
        # Filter only on a surface separated by a strictly positive gap.
        # The source keeps its initial-surface basis on the passive sites.
        source = orbitals[side, modes, :, list(occ)]
        if t == 0.0:
            return source
        u = orbitals[other]
        coeff = (u.mT @ source.unsqueeze(-1)).squeeze(-1)
        z = (
            u @ (coeff * torch.exp(-t * (energy[other] - energy[other, :, :1]))).unsqueeze(-1)
        ).squeeze(-1)
        z /= z.norm(dim=1, keepdim=True)
        z[active] = source[active]
        return z

    if quiet and gap > 0:
        # The local exponential includes only the passive modes. The explicit
        # raising/lowering operation fixes the active-mode occupancy and parity.
        for t in (0.0, 0.75, 2.5, 6.0):
            for occ in queue:
                branches.append(propagated(occ, t))
        bank.extend(branches[: width - 1])

    # Prioritize the return to the original surface, including bath response.
    # Keep a bounded queue even if the number of sites is very large.
    first_shell = set(queue)
    if branches:
        # Keep the next two ladder layers even for a large passive bath.
        for _ in range(2):
            for occ in list(queue):
                if len(seen) < width:
                    add_neighbors(occ, active)
    if quiet:
        add_neighbors(label, quiet)
    while queue and len(bank) < width:
        occ = queue.popleft()
        if surface(occ) == side or not branches:
            bank.append(eigenproduct(occ))
        elif occ not in first_shell:
            # Later ladder returns have different active-mode occupancies.
            # Omitting their opposite-surface partners imposes false nodes.
            moved = sum(abs(occ[i] - label[i]) for i in quiet)
            for t in (0.0, 0.75, 2.5, 6.0) if moved == 0 else (0.0, 1.5):
                if len(bank) == width:
                    break
                bank.append(propagated(occ, t))
        if len(seen) < 4 * width:
            add_neighbors(occ, active)
            add_neighbors(occ, quiet)
    if len(bank) < width:
        raise ValueError("requested more response products than reachable local directions")
    return torch.stack(bank).to(device)


def chain_responses(n, levels, width, excited_end, *, device):
    """Balance zero-, one- and two-phonon tangents independently of chain size."""
    eye = torch.eye(levels, dtype=torch.float64, device=device)
    anchor = eye[0].expand(n, -1).clone()
    if excited_end:
        if levels < 2:
            raise ValueError("an end-mode excitation needs at least two levels")
        anchor[0] = eye[1]
        anchor *= 2 ** (0.5 / n)
    factors = [anchor]
    roles = [("anchor", 0)]
    for j in range(width - 1):
        kind, idx = j % 6, j // 6
        col = anchor.clone()
        if levels == 1 or kind < 2:
            role = ("charge", j if levels == 1 else 2 * idx + kind)
        elif kind == 2:
            role = ("bond", idx)
        elif kind in (3, 4):
            i = idx % (n // 2)
            if excited_end and i == 0:
                col[i] = eye[0]
            else:
                col[i] = eye[1]
            role = ("force" if kind == 3 else "asymmetric", idx)
        else:
            i = idx % (n // 2)
            col[i : i + 2] = eye[1]
            role = ("pair", idx)
        factors.append(col)
        roles.append(role)
    return torch.stack(factors), roles


class OpenShellBonds(torch.nn.Module):
    """Node-safe singlet amplitudes and one-body orbital tangents of an open chain.

    For the sine orbitals, the closed-shell Slater determinant is a weighted
    Vandermonde determinant. Replacing the highest occupied sine column by
    the next gives twice the sum of the occupied cosines. This evaluates
    the two spin components coherently, even at their cancellation nodes.
    """

    cos: torch.Tensor
    sine: torch.Tensor
    adjacent: torch.Tensor
    pairs: torch.Tensor

    def __init__(self, n, optical, *, device=None):
        super().__init__()
        if n < 2 or n % 2:
            raise ValueError("expected an even open chain")
        self.optical = optical
        phase = torch.arange(1, n + 1, dtype=torch.float64, device=device) * (torch.pi / (n + 1))
        x = phase.cos()
        pairs = (x[:, None] - x).abs().fill_diagonal_(1.0).log()
        self.register_buffer("cos", x)
        self.register_buffer("sine", phase.sin().log())
        self.register_buffer("pairs", pairs)
        self.register_buffer("adjacent", pairs.diagonal(offset=1).clone())
        m = n // 2
        self.log_scale = m * log(2 / (n + 1)) + m * (m - 1) * log(2.0)

    def forward(self, d):
        n = len(self.cos)
        z = d.reshape(len(d), 2, n).double()
        potential = z @ self.pairs
        logdet = self.log_scale + (z * (self.sine + 0.5 * potential)).sum((1, 2))
        jump = z[:, :, :-1] - z[:, :, 1:]
        action = logdet[:, None, None] + jump * (self.sine + potential).diff(dim=-1) - self.adjacent
        moved = torch.where(jump != 0, action.exp(), 0.0)
        amp = logdet.exp()
        if self.optical:
            weight = ((z[:, 0] + z[:, 1]) @ self.cos) * 2**0.5
            amp = amp * weight
            moved = moved * (weight[:, None, None] + 2**0.5 * jump * self.cos.diff())
        return amp, moved.sum(1)


class OrbitalResponse(torch.nn.Module):
    """One-body response to a local force in a free, open chain.

    Let h be the one-particle hopping matrix and B a spin-summed bond
    perturbation. Solve [h,T]+delta*T=delta*B elementwise in the sine frame.
    On a free many-body eigenstate q this yields
    (H0-E+delta) T q = delta*B q, away from resonant components. Only the proposal
    bank uses this construction. The projected IPI equation retains its signs.
    """

    matrices: torch.Tensor

    def __init__(self, omega, t, *, lowering=False):
        super().__init__()
        n = len(omega)
        modes = torch.arange(1, n + 1, device=omega.device, dtype=omega.dtype)
        angles = modes * torch.pi / (n + 1)
        u = (2 / (n + 1)) ** 0.5 * (modes[:, None] * angles).sin()
        eps = -2 * t * angles.cos()
        bond = u[:-1, :, None] * u[1:, None, :]
        bond = bond + bond.mT
        zero = torch.zeros_like(bond[:1])
        force = torch.cat((bond, zero)) - torch.cat((zero, bond))
        delta = omega
        if lowering:
            delta = torch.cat((delta, -delta[:1]))
            force = torch.cat((force, force[:1]))
        gaps = delta[:, None, None] + eps[:, None] - eps[None, :]
        # Drop unresolved poles in the probe only, never in the physical H.
        tol = 64 * torch.finfo(omega.dtype).eps * (4 * abs(t) + delta.abs().max())
        ratio = torch.where(gaps.abs() > tol, delta[:, None, None] / gaps, 0.0)
        value = u @ (force * ratio) @ u.T
        rev = value.flip((-1, -2))
        self.register_buffer("matrices", torch.cat((value + rev, value - rev)).flatten(1) * 0.5)

    def forward(self, d, frame):
        # <d|c_i† c_j|q> via the signed sine Vandermonde product. There is
        # no division by q(d), including on optical cancellation nodes.
        n = len(frame.cos)
        z = d.reshape(len(d), 2, n).double()
        p = frame.sine + z @ frame.pairs
        base = (z * (frame.sine + p)).sum((1, 2)) * 0.5 + frame.log_scale
        valid = z.unsqueeze(3).bool() & ~z.unsqueeze(2).bool()
        parity = 1 - 2 * ((z.cumsum(-1).unsqueeze(2) - z.cumsum(-1).unsqueeze(3)) % 2)
        # The prefix difference contains the origin when j<i.
        parity = parity * torch.where(frame.cos[:, None] < frame.cos[None, :], -1.0, 1.0)
        moved = base[:, None, None, None] + p.unsqueeze(2) - p.unsqueeze(3) - frame.pairs
        amp = torch.where(valid, moved.exp() * parity, 0.0).sum(1)
        diag = base.exp()[:, None] * z.sum(1)
        if frame.optical:
            weight = (z.sum(1) @ frame.cos) * 2**0.5
            amp = amp * (weight[:, None, None] + 2**0.5 * (frame.cos[None, :] - frame.cos[:, None]))
            diag = diag * weight[:, None]
        return (amp + torch.diag_embed(diag)).flatten(1) @ self.matrices.T


def conditioned_chain(n, levels, width, excited_end, *, device):
    """Include displacement and bond responses on both sides of the source."""
    if levels < 2:
        return chain_responses(n, levels, width, excited_end, device=device)
    eye = torch.eye(levels, dtype=torch.float64, device=device)
    vacuum = eye[0].expand(n, -1).clone()
    anchor = vacuum.clone()
    if excited_end:
        anchor[0] = eye[1]
        anchor *= 2 ** (0.5 / n)
    factors = [anchor]
    roles = [("anchor", 0)]

    def append(col, kind, i):
        if len(roles) < width:
            roles.append((kind, i))
            factors.append(col)

    # Reflection projects the other half of a symmetric vacuum anchor.
    # A localized end excitation needs both relative orientations.
    half = n // 2
    if excited_end:
        append(vacuum, "response", n)
        append(vacuum, "displace", 0)
    count = n if excited_end else half
    for i in range(count):
        for k in range(2):
            append(anchor, "charge", 2 * i + k)
        if i < half:
            append(anchor, "bond", i)
        if not excited_end or i != 0 or levels > 2:
            col = anchor.clone()
            col[i] = eye[1 + int(excited_end and i == 0)]
            append(col, "response", i)
            append(col, "response_odd", i)
            append(col, "displace", i)
        if i < n - 1:
            if not excited_end or i or levels > 2:
                col = anchor.clone()
                col[i] = eye[1 + int(excited_end and i == 0)]
                col[i + 1] = eye[1]
                append(col, "pair", 0)
            if excited_end and i == 0:
                col = vacuum.clone()
                col[1] = eye[1]
                append(col, "pair", 0)
    if len(roles) < width:
        extra, labels = chain_responses(n, levels, 2 * width, excited_end, device=device)
        for col, (kind, i) in zip(extra[1:], labels[1:], strict=True):
            if kind in ("charge", "bond", "pair") and i < (n if kind == "charge" else half):
                continue
            append(col, kind, i)
            if len(roles) == width:
                break
    return torch.stack(factors), roles


@torch.no_grad()
def complete_oscillator_bank(products, local, offsets, flips, *, total=None):
    """Reserve channels for low-energy products and a nonvanishing envelope.

    The readout multiplies each separable profile. Any common zero is then
    a fixed node for every value of the trainable parameters. A finite
    ladder expansion alone can impose such nodes on entire surfaces.
    Keep the analytic anchor and the channel count fixed. The implicit
    electronic state still enforces the requested joint parity at every row.
    """
    from .vibronic import low_products

    width, modes, levels = products.shape
    if width < 2 or levels < 2:
        raise ValueError("a trainable oscillator bank needs a second channel and two levels")
    # Use a local envelope rather than a global tuple index. The one-quantum
    # decay is set by the number of modes, with a nonzero tail at each site.
    n = torch.arange(levels, device=products.device, dtype=products.dtype)
    # Even the squared profile at the far corner must remain representable.
    exponent = min(
        log(1 + modes), -0.75 * log(torch.finfo(products.dtype).tiny) / (modes * (levels - 1))
    )
    envelope = torch.exp(-0.5 * n * exponent)
    envelope = envelope / envelope.norm()
    src = products.cpu()
    if float(envelope[-1]) ** (2 * modes) < torch.finfo(products.dtype).tiny:
        raise ArithmeticError("product density needs a scaled representation")
    result = [src[0], envelope.cpu().expand(modes, -1)]
    e, u = torch.linalg.eigh(local.cpu())
    flip = flips.cpu()
    sites = torch.arange(modes)
    count = min(width - 2, width // 3)
    added = 0
    # Keep oscillator neighbors close to the anchor, and include competing
    # low-energy eigenproducts before filling from more remote ladder shells.
    prefix = max(1, (width - 1 - count) // 2)
    result.extend(src[1:prefix])

    def key(z):
        # Canonicalize column signs without enumerating the product basis.
        largest = z.gather(1, z.abs().argmax(1, keepdim=True))
        return (z * largest.sign() + 0.0).numpy().tobytes()

    known = {key(z) for z in result}
    for _, occ in low_products(e, offsets.cpu(), flip, 2 * width) if count else ():
        if total is not None and sum(occ) > total:
            continue
        side = 1 - sum(i for i, on in zip(occ, flip.tolist(), strict=True) if on) % 2
        column = u[side, sites, :, list(occ)]
        stamp = key(column)
        if stamp in known:
            continue
        result.append(column)
        known.add(stamp)
        added += 1
        if added == count:
            break
    for z in src[prefix:]:
        if len(result) == width:
            break
        stamp = key(z)
        if stamp not in known:
            known.add(stamp)
            result.append(z)
    if len(result) < width:
        result.extend(src[-(width - len(result)) :])
    return torch.stack(result).to(products.device)
