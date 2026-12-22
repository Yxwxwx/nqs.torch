"""Offline witnesses on a copy of the parity-adapted block2 state."""

from importlib import import_module

import numpy as np


def exchange(driver, n):
    # For M_S=0, S² = S- S+. In separate up/down strings a spin
    # exchange has a minus and the parity of *both* open intervals.
    b = driver.expr_builder()
    for i in range(n):
        b.add_term("p", [i], 1.0)
        for j in range(i + 1, n):
            for a, c in [("l", "o"), ("o", "l")]:
                b.add_term(a + "U" * (j - i - 1) + c, list(range(i, j + 1)), -1.0)
    return driver.get_mpo(b.finalize(adjust_order=False, fermionic_ops=""))


def blocks(driver, state, tag):
    copy, _ = driver.adjust_mps(driver.copy_mps(state, tag=tag), dot=1)
    raw = import_module("pyblock2.algebra.io").MPSTools.from_block2(copy)
    q = driver.bw.SX
    labels = [q(0, 0), q(0, 1), q(1, 0), q(-1, 0)]
    result = []
    for i, T in enumerate(raw.tensors):
        site = []
        for b in T.blocks:
            fields = list(b.q_labels)
            vals = b.reduced
            if i == 0:
                fields.insert(0, None)
                vals = vals[None]
            if i == state.n_sites - 1:
                fields.append(None)
                vals = vals[..., None]
            left, p, r = fields
            idx = labels.index(p)
            site.append((str(left), str(r), idx, vals.copy()))
        result.append(site)
    return result


def overlap(a, b, reverse=False):
    # In fixed M_S=0 the two fermion strings have equal occupation.
    # Their order reversal signs multiply to +1 for every number sector.
    env = {("None", "None"): np.ones((1, 1))}
    for A, B in zip(a, b[::-1] if reverse else b, strict=True):
        nxt = {}
        for left, r, i, u in A:
            for c, d, j, v in B:
                if i != j:
                    continue
                if reverse:
                    c, d = d, c
                    v = v.transpose(2, 1, 0) * (1 - 2 * (np.arange(v.shape[1]) % 2))[None, :, None]
                if (left, c) not in env:
                    continue
                part = np.einsum("aib,ac,cid->bd", u, env[left, c], v, optimize=True)
                key = (r, d)
                nxt[key] = nxt.get(key, 0) + part
        env = nxt
    assert len(env) == 1
    return float(env["None", "None"].item())


def witness(driver, state, spin, tag):
    s2 = driver.expectation(state, spin, state)
    t = blocks(driver, state, tag)
    norm = overlap(t, t)
    inv = overlap(t, t, True) / norm
    assert abs(norm - 1) < 1e-7 and abs(inv) <= 1 + 1e-8 and s2 >= -1e-8
    return dict(S2=s2, norm=norm, inversion=inv)
