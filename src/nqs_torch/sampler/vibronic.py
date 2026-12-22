"""Independent, normalized proposals for finite oscillator and determinant rows."""

import math

import torch


def _dpp(frame, size, generator):
    n, k = frame.shape
    kernel = (frame @ frame.T).expand(size, n, n).clone()
    x = torch.zeros((size, n), dtype=torch.int64, device=frame.device)
    batch = torch.arange(size, device=x.device)
    for _ in range(k):
        mass = kernel.diagonal(dim1=1, dim2=2).clamp_min(0) * (1 - x)
        pick = torch.multinomial(mass, 1, generator=generator).squeeze(1)
        x[batch, pick] = 1
        col = kernel[batch, pick]
        kernel -= col[:, :, None] * col[:, None, :] / col[batch, pick, None, None]
    return x


class DeterminantGuide:
    """Incoherent mixture of spin-resolved projection DPPs and uniform strings."""

    def __init__(self, frame, *, optical=False, uniform=0.1):
        n, k = frame.shape
        if n != 2 * (k - 1) or not 0 <= uniform < 1 or frame.dtype != torch.float64:
            raise ValueError("expected a half-filled orbital frame with one virtual orbital")
        if not torch.allclose(
            frame.T @ frame,
            torch.eye(k, device=frame.device, dtype=frame.dtype),
            atol=1e-12,
            rtol=1e-12,
        ):
            raise ValueError("DPP frame is not orthonormal")
        self.base = frame[:, :-1]
        self.other = torch.cat((frame[:, :-2], frame[:, -1:]), 1) if optical else self.base
        self.uniform = uniform
        self.log_flat = -2 * math.log(math.comb(n, n // 2))

    def draw(self, count, generator):
        n = len(self.base)
        if count == 0:
            return self.base.new_empty((0, 2 * n), dtype=torch.long)
        a = _dpp(self.base, count, generator)
        b = _dpp(self.other, count, generator)
        swap = torch.rand((count, 1), device=a.device, generator=generator) < 0.5
        x = torch.cat((torch.where(swap, b, a), torch.where(swap, a, b)), 1)
        if self.uniform:
            z = torch.rand((count, 2, n), dtype=torch.float64, device=x.device, generator=generator)
            flat = (z.argsort(2) < n // 2).reshape_as(x).long()
            use = (
                torch.rand((count, 1), dtype=torch.float64, device=x.device, generator=generator)
                < self.uniform
            )
            x = torch.where(use, flat, x)
        return x

    def log_prob(self, x):
        n = len(self.base)
        occ = x.reshape(len(x), 2, n).argsort(dim=-1, descending=True, stable=True)[:, :, : n // 2]
        ref = 2 * torch.linalg.slogdet(self.base[occ]).logabsdet
        alt = 2 * torch.linalg.slogdet(self.other[occ]).logabsdet
        logq = torch.logsumexp(ref + alt.flip(1), dim=1) - math.log(2)
        if self.uniform:
            logq = torch.logaddexp(
                logq + math.log1p(-self.uniform),
                logq.new_full((), self.log_flat + math.log(self.uniform)),
            )
        return logq


class ProductGuide:
    """Mixture of independent categorical distributions with an optional total cutoff.

    With a cutoff each component is conditioned separately. The suffix table
    gives the exact mass left after each prefix, including the uniform base.
    """

    def __init__(self, weights, tables, *, total=None):
        if tables.ndim != 3 or weights.shape != (len(tables),) or tables.dtype != torch.float64:
            raise ValueError("expected component weights and FP64 [components,modes,levels]")
        if not (
            torch.isfinite(weights).all()
            and torch.isfinite(tables).all()
            and (weights >= 0).all()
            and (tables >= 0).all()
            and (tables.sum(2) > 0).all()
            and weights.sum() > 0
        ):
            raise ValueError("invalid categorical law")
        self.weights = weights.double() / weights.double().sum()
        self.tables = tables / tables.sum(2, keepdim=True)
        self.logs = self.tables.log()
        self.total = total
        self.logw = self.weights.log()
        if total is not None:
            k, m, levels = tables.shape
            if not 0 <= total < levels:
                raise ValueError("invalid total cutoff")
            ids = torch.arange(total + 1, device=tables.device)
            self.remaining = ids[:, None] - torch.arange(levels, device=tables.device)
            values = [tables.new_ones(k, total + 1)]
            for j in reversed(range(m)):
                ways = values[-1][:, self.remaining.clamp_min(0)] * (self.remaining >= 0)
                values.append((ways * self.tables[:, j, None, :]).sum(2))
            if (values[-1][:, total] <= 0).any():
                raise ValueError("empty conditioned component")
            self.logw = self.logw - values[-1][:, total].log()
            self.suffix = list(reversed(values[:-1]))

    def draw(self, count, generator):
        _, m, _ = self.tables.shape
        if count == 0:
            return self.tables.new_empty((0, m), dtype=torch.long)
        comp = torch.multinomial(self.weights, count, replacement=True, generator=generator)
        u = torch.rand((count, m), device=comp.device, dtype=torch.float64, generator=generator)
        if self.total is None:
            cdf = self.tables.cumsum(2)[comp]
            return (cdf <= u[:, :, None] * cdf[:, :, -1:]).sum(2)
        left = torch.full_like(comp, self.total)
        rows = []
        for j in range(m):
            idx = self.remaining[left]
            probs = (
                self.tables[comp, j] * self.suffix[j][comp[:, None], idx.clamp_min(0)] * (idx >= 0)
            )
            cdf = probs.cumsum(1)
            value = (cdf <= u[:, j, None] * cdf[:, -1:]).sum(1)
            left -= value
            rows.append(value)
        return torch.stack(rows, 1)

    def log_prob(self, x):
        logp = self.logw.expand(len(x), -1)
        for j in range(x.shape[1]):
            logp = logp + self.logs[:, j, :].T[x[:, j]]
        out = torch.logsumexp(logp, 1)
        if self.total is not None:
            out = out.masked_fill(x.sum(1) > self.total, -torch.inf)
        return out


class ProductPanels:
    """Draw independent IID rows per stage using explicit stream cursors."""

    def __init__(self, electronic, vibration, count, seed):
        self.electronic = electronic
        self.vibration = vibration
        self.count = count
        self.seed = seed
        self.cursor = 0

    def _draw(self, law):
        gen = torch.Generator(device=self.vibration.tables.device)
        gen.manual_seed(self.seed + 1_000_003 * self.cursor)
        self.cursor += 1
        x = law.draw(self.count, gen)
        return x, law.log_prob(x)

    def pools(self):
        if self.electronic is None:
            raise ValueError("implicit surfaces have only a vibration pool")
        return self._draw(self.electronic), self._draw(self.vibration)

    def joint(self):
        if self.electronic is None:
            return self._draw(self.vibration)
        (d, p), (y, q) = self.pools()
        return torch.cat((d, y), 1), p + q


def stencil_guide(products, *, reflect=False, total=None, pair=False):
    """Cover the support of every column and of its oscillator ladder images.

    Squared product factors are proposal masses only. A single-site image mixes
    the two ladder directions *incoherently*, including cancellations at nodes.
    """
    tables = products.square()
    if reflect:
        tables = torch.cat((tables, tables.flip(1)))
    count, modes, levels = tables.shape
    k = torch.arange(1, levels, device=tables.device, dtype=tables.dtype)
    ladder = torch.zeros_like(tables)
    ladder[:, :, :-1] += k * tables[:, :, 1:]
    ladder[:, :, 1:] += k * tables[:, :, :-1]
    batch = [tables]
    for i in range(modes):
        z = tables.clone()
        z[:, i] = ladder[:, i]
        batch.append(z)
        if pair and i + 1 < modes:
            both = z.clone()
            both[:, i + 1] = ladder[:, i + 1]
            batch.append(both)
    tables = torch.cat(batch)
    masses = tables.sum(2)
    valid = (masses > 0).all(1)
    if total is not None:
        positions = torch.arange(levels, device=tables.device)
        valid &= torch.where(tables > 0, positions, levels).amin(2).sum(1) <= total
    weight = tables.new_full((count,), 0.55 / count)
    weight[0] += 0.45
    weights = weight.repeat(len(batch))
    weights[:count] *= len(batch) - 1
    weights = weights[valid]
    tables = tables[valid] / masses[valid, :, None]
    weights = weights / weights.sum() * 0.95
    flat = torch.ones_like(tables[:1]) / levels
    return ProductGuide(
        torch.cat((weights, weights.new_tensor([0.05]))), torch.cat((tables, flat)), total=total
    )


class PilotMixture:
    """A frozen mixture with a bounded table of high-residual rows."""

    def __init__(self, base, x, weights, *, mass=0.25, limit=128):
        self.base = base
        self.tables = base.tables if hasattr(base, "tables") else None
        if not (
            0 < mass < 1
            and limit > 0
            and weights.isfinite().all()
            and (weights >= 0).all()
            and weights.sum() > 0
        ):
            raise ValueError("invalid pilot mixture")
        unique, inv = torch.unique(x, dim=0, return_inverse=True)
        weights = weights.new_zeros(len(unique)).index_add_(0, inv, weights)
        vals, ids = weights.topk(min(limit, len(weights)))
        self.states = unique[ids]
        self.p = vals / vals.sum()
        self.mass = mass

    def draw(self, count, generator):
        x = self.base.draw(count, generator)
        if count:
            ids = torch.multinomial(self.p, count, replacement=True, generator=generator)
            replace = (
                torch.rand((count, 1), generator=generator, dtype=self.p.dtype, device=x.device)
                < self.mass
            )
            x = torch.where(replace, self.states[ids], x)
        return x

    def log_prob(self, x):
        # Joint tuple comparison, never a mixed-radix configuration ID.
        _, inv = torch.unique(torch.cat((self.states, x)), dim=0, return_inverse=True)
        density = self.p.new_zeros(len(inv))
        density[inv[: len(self.p)]] = self.p
        return torch.logaddexp(
            self.base.log_prob(x) + math.log1p(-self.mass),
            density[inv[len(self.p) :]].log() + math.log(self.mass),
        )
