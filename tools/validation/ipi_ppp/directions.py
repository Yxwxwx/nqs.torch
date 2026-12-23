"""Pilot-only fits for a bounded set of separable, evaluable correction factors."""

import torch

from nqs_torch.estimator._schmidt import SchmidtFrame, weighted_pair
from tools.validation.ipi_phase6.linked import fields
from tools.validation.ipi_ppp.recover import action, factors


def reflect(d):
    return d.unflatten(1, (2, -1)).flip(2).flatten(1)


def matching(y, rows, coeff):
    # Exact equality as a radial feature. Only pilot words, no full basis index.
    a = y.double()
    b = rows.double()
    dist = a.square().sum(1, keepdim=True) + b.square().sum(1) - 2 * (a @ b.T)
    return (dist == 0).double() @ coeff


class Bank:
    def __init__(self, m, op):
        self.n = op.n
        features = m.profiles.new.feats
        self.bonds = (
            features.ref.frame if hasattr(features, "ref") else features
        ).frame.bank.bank.bonds
        self.sign = -1 if self.bonds.optical else 1
        self.i, self.j = torch.triu_indices(op.n, op.n, device=op.omega.device)
        self.disp, self.pair = fields(op, self.bonds.optical)[1:]
        self.arms = {}

    def features(self, x):
        z = x.unflatten(1, (2, -1)).sum(1).double() - 1
        q, h = self.bonds(x)
        return torch.cat([q[:, None], q[:, None] * z[:, self.i] * z[:, self.j], h], 1)

    def modes(self, y):
        count = y.sum(1)
        a = y.double()
        single = (count == 1) * (a @ self.disp)
        double = (count == 2) * ((a[:, 1:] * a[:, :-1]) @ self.pair)
        return torch.stack([single, double], 1)

    def left(self, d, u):
        x = self.features(d)
        return x @ self.coef + u @ self.mix_e

    def right(self, y, v):
        out = matching(y, self.rows, self.rbf) + v @ self.mix_v
        out[:, self.arms["phonon"]] += self.modes(y)
        return out

    def train(self, op, m, p, tau, seed, *, orthogonalize=False):
        d, y, we, wv = factors(m, p, 2048, seed)
        # Pair each row with its reflection. The draw count remains unchanged.
        d = torch.cat([d, reflect(d)])
        we = we.repeat(2) / 2
        y, ix = torch.unique(torch.cat([y, y.flip(1)]), dim=0, return_inverse=True)
        wv = wv.new_zeros(len(y)).index_add_(0, ix, wv.repeat(2) / 2)
        mirror = torch.empty_like(ix[: len(ix) // 2]).new_empty(len(y))
        mirror[ix] = ix.roll(len(ix) // 2)
        character = (1 - 2 * (y.sum(1) % 2)).double()
        psi, h, ep, u, v = action(op, m, d, y, tau)
        q, r, e = weighted_pair(psi, h, we, wv)
        torch.testing.assert_close(
            q, q.roll(len(d) // 2, 0)[:, mirror] * character * self.sign, atol=1e-10, rtol=1e-8
        )
        norm = (psi * we.sqrt()[:, None] * wv.sqrt()).norm()
        wf = SchmidtFrame.decompose(q.cpu()).truncate(1e-6)
        left = wf.left.to(d.device)
        right = wf.right.to(y.device)
        f = SchmidtFrame(left, wf.values.to(d.device), right)
        both, el, vib, normal = f.blocks(r)
        projected = f.blocks(ep * we.sqrt()[:, None] * wv.sqrt() / norm)[-1]
        features = self.features(d) * we.sqrt()[:, None]
        # Project to spin-adapted density and bond features, never a replay of H psi.
        scales = features.norm(dim=0).clamp_min(1e-15)
        design = features / scales
        pinv = (
            torch.linalg.solve(
                design.T @ design
                + 1e-6 * torch.eye(design.shape[1], dtype=q.dtype, device=d.device),
                design.T,
            )
            / scales[:, None]
        )
        gen = torch.Generator(device=d.device).manual_seed(seed + 2)

        def rand(shape):
            return torch.randn(shape, dtype=q.dtype, device=d.device, generator=gen)

        def two(z):
            # Right-side subspace iteration on the bounded pilot, exact parity resolved below.
            x = rand((len(y), 8))
            for _ in range(5):
                x = torch.linalg.qr(z.T @ (z @ x), mode="reduced").Q
            a, b, c = torch.linalg.svd(z @ x, full_matrices=False)
            return a[:, :2], x @ c.T[:, :2], b[:2]

        def parity(right):
            return (right * right[mirror] * character[:, None]).sum(0).sign()

        def symmetric(vv, s):
            return (vv + vv[mirror] * character[:, None] * s) / 2

        def project(uu, s):
            return (uu + uu.roll(len(d) // 2, 0) * s * self.sign) / 2

        def to_v(vv):
            # Represent a right vector via the original factors, with no rank expansion.
            a = left @ ((right.T @ vv) / f.values[:, None])
            return (u.T @ (we.sqrt()[:, None] * a)) / norm

        def to_u(uu):
            a = right @ ((left.T @ uu) / f.values[:, None])
            return (v.T @ (wv.sqrt()[:, None] * a)) / norm

        C = []
        A = []
        B = []
        Y = []
        details = {}

        def add(name, c=None, a=None, b=None, z=None):
            k = 2
            self.arms[name] = list(range(k * len(C), k * (len(C) + 1)))
            C.append(c if c is not None else q.new_zeros(features.shape[1], k))
            A.append(a if a is not None else q.new_zeros(u.shape[1], k))
            B.append(b if b is not None else q.new_zeros(v.shape[1], k))
            Y.append(z / wv.sqrt()[:, None] if z is not None else q.new_zeros(len(y), k))

        for name, block in (("electronic", el), ("inside", both), ("normal", projected)):
            le, ri, sv = two(block)
            s = parity(ri)
            le, ri = project(le, s), symmetric(ri, s)
            assert s.abs().min() > 0
            details[name] = dict(s=sv.tolist(), parity=s.tolist())
            if name == "inside":
                add(name, a=to_u(le), b=to_v(ri))
                continue
            coeff = pinv @ le
            # Reflection-symmetric weights and ridge preserve parity.
            z = features @ coeff
            details[name]["projection"] = z.norm(dim=0).tolist()
            if name == "electronic":
                add(name, c=coeff, b=to_v(ri))
            else:
                # Regression onto electronic features can reintroduce tangent components.
                # Reproject on the pilot while retaining an evaluable extension off panel.
                correction = -to_u(z) if orthogonalize else None
                if orthogonalize:
                    z = z - left @ (left.T @ z)
                    details[name]["outside"] = z.norm(dim=0).tolist()
                add(name, c=coeff, a=correction, z=ri)
                # Use the same electronic features to modify the old vibration factors.
                old = right @ (right.T @ (r.T @ z))
                old = old / old.norm(dim=0).clamp_min(1e-16)
                add("replace", c=coeff, a=correction, b=to_v(symmetric(old, s)))
                noise = project(rand(le.shape), s)
                yy = symmetric(rand(ri.shape), s)
                yy = yy - right @ (right.T @ yy)
                rc = pinv @ noise
                add(
                    "random",
                    c=rc,
                    a=-to_u(features @ rc) if orthogonalize else None,
                    z=yy / yy.norm(dim=0),
                )
        vac = (y.sum(1) == 0).nonzero().item()
        add("phonon", a=v[vac, :, None].expand(-1, 2))
        self.rows = y
        self.rbf = torch.cat(Y, 1)
        self.coef = torch.cat(C, 1)
        self.mix_e = torch.cat(A, 1)
        self.mix_v = torch.cat(B, 1)
        # Explicitly project the electronic coefficients. Density pairs and hops reflect.
        ids = torch.arange(len(self.i), device=d.device)
        tab = self.i.new_zeros(self.n, self.n)
        tab[self.i, self.j] = ids
        rev = torch.cat(
            (
                ids[:1] * 0,
                1 + tab[self.n - 1 - self.j, self.n - 1 - self.i],
                1 + len(ids) + ids[: self.n - 1].flip(0),
            )
        )
        signs = q.new_ones(self.coef.shape[1])
        signs[self.arms["inside"]] = q.new_tensor(details["inside"]["parity"])
        for key in ("electronic", "normal", "replace", "random"):
            signs[self.arms[key]] = q.new_tensor(
                details["electronic" if key == "electronic" else "normal"]["parity"]
            )
        self.coef = (self.coef + self.coef[rev] * signs) / 2
        amplitudes = self.left(d, u)
        z = self.right(y, v)
        a = amplitudes * we.sqrt()[:, None]
        b = z * wv.sqrt()[:, None]
        n = a.norm(dim=0) * b.norm(dim=0)
        assert n.min() > 1e-13
        self.mix_e *= norm / n
        self.coef *= norm / n
        torch.testing.assert_close(
            amplitudes, amplitudes.roll(len(d) // 2, 0) * signs * self.sign, atol=1e-12, rtol=1e-6
        )
        torch.testing.assert_close(z, z[mirror] * character[:, None] * signs, atol=1e-8, rtol=1e-6)
        return dict(
            rank=len(f.values),
            norm=n.tolist(),
            energy=float(e),
            details=details,
            eta=float((normal.norm() / r.norm()) ** 2),
        )
