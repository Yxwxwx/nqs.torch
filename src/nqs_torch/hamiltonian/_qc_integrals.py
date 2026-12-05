"""Validate and index numeric chemist integrals at molecular construction time."""

import numpy as np

# Roundoff policy for declared PG and permutation symmetry, in Hartree.
_INTEGRAL_ATOL = 1e-12


def _numeric_array(value, label, *, complex_ok=False):
    value = np.asarray(value)
    if value.dtype.kind not in ("iufc" if complex_ok else "iuf"):
        raise TypeError(
            f"{label} must be a {'real or complex' if complex_ok else 'real'} numeric array"
        )
    dtype = np.complex128 if np.iscomplexobj(value) else np.float64
    value = np.array(value, dtype=dtype, order="C", copy=True)
    if not np.isfinite(value).all():
        raise ValueError(f"{label} must be finite in {np.dtype(dtype).name}")
    return value


def _pair(a, b):
    hi, lo = np.maximum(a, b), np.minimum(a, b)
    return hi * (hi + 1) // 2 + lo


def _check_symmetry(left, right, name, *, slab=None):
    if not np.allclose(left, right, rtol=0, atol=_INTEGRAL_ATOL):
        delta = np.abs(left - right)
        where = tuple(map(int, np.unravel_index(delta.argmax(), delta.shape)))
        index = where if slab is None else (slab[0], slab[1] + where[0], *where[1:])
        raise ValueError(
            f"{name}{index} violates integral permutation symmetry: {delta[where]:.6g} Eh (limit 1e-12 Eh)"
        )


def _symmetrize(a, name):
    _check_symmetry(a, a.T, name)
    i, j = np.tril_indices(len(a), k=-1)
    lower, upper = a[i, j], a[j, i]
    # Averaging the difference preserves equal subnormals and large finite values.
    a[i, j] = a[j, i] = lower + 0.5 * (upper - lower)
    return a


def _forbidden_stats(array, mask):
    bad = array[mask]
    return int(np.count_nonzero(bad)), float(abs(bad).max(initial=0))


def _eri_pairs(g, n, p, q, orb, other=None):
    """Audit the supplied layout and canonicalize it to symmetric spatial pairs."""
    k = len(p)
    irrep = orb[p] ^ orb[q]
    right = irrep if other is None else other[p] ^ other[q]
    forbidden = irrep[:, None] != right
    if g.shape == (n,) * 4:
        full = orb[:, None] ^ orb
        full_right = full if other is None else other[:, None] ^ other
        stats = _forbidden_stats(g, full[:, :, None, None] != full_right[None, None, :, :])
        for partner in (g.swapaxes(0, 1), g.swapaxes(2, 3)):
            _check_symmetry(g, partner, "g2e")
        if other is None:
            _check_symmetry(g, g.transpose(2, 3, 0, 1), "g2e")
        for axis in (0, 2):
            g = g + 0.5 * (g.swapaxes(axis, axis + 1) - g)
        g = g[p[:, None], q[:, None], p, q]
    elif other is None and g.shape == (k * (k + 1) // 2,):
        stats = _forbidden_stats(g, forbidden[np.tril_indices(k)])
        pairs = np.arange(k)
        g = g[_pair(pairs[:, None], pairs)]
    elif g.shape == (k, k):
        stats = _forbidden_stats(g, forbidden)
    else:
        layouts = f"s1 {(n,) * 4} or s4 {(k, k)}"
        if other is None:
            layouts += f" or s8 {(k * (k + 1) // 2,)}"
        raise ValueError(f"g2e must be {layouts}")
    if other is None:
        g = _symmetrize(g, "g2e")
    g[forbidden] = 0
    return g, stats


def _legacy_integrals(h1e, g2e, irreps, restricted_spin):
    """Return the spin-mode one-body matrix, a Coulomb lookup, and PG statistics."""
    n = len(irreps[0])
    unrestricted = restricted_spin and np.ndim(h1e) == 3
    h = _numeric_array(h1e, "h1e", complex_ok=not restricted_spin)
    expected = (2, n, n) if unrestricted else (n, n)
    if h.shape != expected:
        raise ValueError(f"h1e must have shape {expected}")
    mode_pg = np.stack(irreps, axis=1, dtype=np.int32).ravel()
    if unrestricted:
        spin = np.arange(2 * n) & 1
        site = np.arange(2 * n) >> 1
        h = h[spin[:, None], site[:, None], site] * (spin[:, None] == spin)
    elif restricted_spin:
        h = np.kron(h, np.eye(2))

    forbidden_h = mode_pg[:, None] != mode_pg
    h_stats = _forbidden_stats(h, forbidden_h)
    if np.iscomplexobj(h):
        _check_symmetry(h, h.T.conj(), "h1e")
        h = h + 0.5 * (h.T.conj() - h)
    else:
        h = _symmetrize(h, "h1e")
    h[forbidden_h] = 0

    p, q = np.tril_indices(n)
    alpha = np.asarray(irreps[0])
    if unrestricted:
        beta = np.asarray(irreps[1])
        if (
            not isinstance(g2e, (tuple, list, np.ndarray))
            or (isinstance(g2e, np.ndarray) and not g2e.ndim)
            or len(g2e) != 3
        ):
            raise ValueError("unrestricted g2e must contain (aa, ab, bb)")
        aa, ab, bb = (_numeric_array(x, "g2e") for x in g2e)
        aa, sa = _eri_pairs(aa, n, p, q, alpha)
        ab, sx = _eri_pairs(ab, n, p, q, alpha, other=beta)
        bb, sb = _eri_pairs(bb, n, p, q, beta)
        g_stats = (sa, sx, sb)
        blocks = np.stack((np.stack((aa, ab)), np.stack((ab.T, bb))))

        def unrestricted_coulomb(a, i, b, j):
            return blocks[a & 1, b & 1, _pair(a >> 1, i >> 1), _pair(b >> 1, j >> 1)]

        coulomb = unrestricted_coulomb

    else:
        g = _numeric_array(g2e, "g2e", complex_ok=not restricted_spin)
        if np.iscomplexobj(g):
            if g.shape != (n,) * 4:
                raise ValueError("complex spin-orbital g2e must be a full s1 tensor")
            swap = (2, 3, 0, 1)
            adjoint = (1, 0, 3, 2)
            _check_symmetry(g, g.transpose(swap), "g2e")
            _check_symmetry(g, g.transpose(adjoint).conj(), "g2e")
            gamma = alpha[:, None] ^ alpha
            forbidden = gamma[:, :, None, None] != gamma
            g_stats = (_forbidden_stats(g, forbidden),)
            g = g + 0.5 * (g.transpose(swap) - g)
            g = g + 0.5 * (g.transpose(adjoint).conj() - g)
            g[forbidden] = 0

            def complex_coulomb(a, i, b, j):
                return g[a, i, b, j]

            coulomb = complex_coulomb

        else:
            g, stats = _eri_pairs(g, n, p, q, alpha)
            g_stats = (stats,)
            shift = int(restricted_spin)

            def packed_coulomb(a, i, b, j):
                return g[_pair(a >> shift, i >> shift), _pair(b >> shift, j >> shift)]

            coulomb = packed_coulomb

    stats = (h_stats, *g_stats)
    maximum = max(value for _, value in stats)
    if maximum > _INTEGRAL_ATOL:
        raise ValueError(f"PG-forbidden integral {maximum:.6g} Eh exceeds 1e-12 Eh")
    return h, coulomb, mode_pg, sum(count for count, _ in stats), maximum


def _general_block(
    data, name, n, channels, mode_ids, pair_ids, charges, bits, *, one_body, exchange
):
    """Audit untouched s1 input and project only roundoff into its exact symmetry.

    Tile the q index at fixed p. Each mask/partner temporary has at most
    max(n², 65536) elements, independent of the number of charge axes.
    """
    data = np.asarray(data)
    if data.shape != (n,) * (2 if one_body else 4):
        raise ValueError(f"{name} has incorrect general_s1 shape {data.shape}")
    if data.dtype not in (np.float64, np.complex128):
        raise TypeError(f"{name} general_s1 requires float64 or complex128")
    partner = data.T if one_body else data.transpose(1, 0, 3, 2)
    swapped = data.transpose(2, 3, 0, 1) if exchange else None
    swapped_partner = data.transpose(3, 2, 1, 0) if exchange else None
    result = np.empty_like(data, order="C")
    count, maximum = 0, 0.0
    rounded, correction = 0, 0.0
    step = n if one_body else max(1, 65536 // (n * n))
    channels = [
        (s, t, mode_ids[s::bits] if one_body else pair_ids[s::bits, t::bits]) for s, t in channels
    ]
    for p in range(n):
        for start in range(0, n, step):
            q = slice(start, min(start + step, n))
            raw = data[p, q]
            if not np.isfinite(raw).all():
                raise ValueError(f"{name} must be finite")
            adjoint = partner[p, q].conj()
            _check_symmetry(raw, adjoint, name, slab=(p, start))
            if swapped is not None:
                _check_symmetry(raw, swapped[p, q], name, slab=(p, start))
            forbidden = np.zeros(raw.shape, dtype=bool)
            for s, t, keys in channels:
                if one_body:
                    bad = keys[p] != keys[q]
                else:
                    # g[p,q,r,s] creates p,r and annihilates q,s.
                    bad = keys[p, :, None] != keys[q, None, :]
                forbidden |= bad
                if bad.any():
                    magnitude = np.where(bad, np.abs(raw), 0)
                    peak = float(magnitude.max())
                    if peak > _INTEGRAL_ATOL:
                        at = np.unravel_index(magnitude.argmax(), raw.shape)
                        i, j = bits * p + s, bits * (start + int(at[0])) + s
                        lhs, rhs = charges[i], charges[j]
                        modes = (i, j)
                        if not one_body:
                            r, last = bits * int(at[1]) + t, bits * int(at[2]) + t
                            lhs, rhs = lhs + charges[r], rhs + charges[last]
                            modes += (r, last)
                        axes = [
                            (i, group)
                            for i, group in enumerate(lhs.types)
                            if lhs.values[i] != rhs.values[i]
                        ]
                        raise ValueError(
                            f"{name} modes {modes} violate charge axes {axes}: {peak:.6g} Eh"
                        )
                    maximum = max(maximum, peak)
            count += int(np.count_nonzero(raw[forbidden]))
            if swapped is not None and swapped_partner is not None:
                cleaned = raw + 0.25 * (adjoint - raw)
                cleaned += 0.25 * (swapped[p, q] - raw)
                cleaned += 0.25 * (swapped_partner[p, q].conj() - raw)
            else:
                cleaned = raw + 0.5 * (adjoint - raw)
            cleaned[forbidden] = 0
            change = np.abs(cleaned - raw)
            change[forbidden] = 0
            rounded += int(np.count_nonzero(change))
            correction = max(correction, float(change.max(initial=0)))
            result[p, q] = cleaned
    return result, count, maximum, rounded, correction


def _general_integrals(h1e, g2e, bits, charges, mode_ids, pair_ids):
    """Prepare spatial or spinor blocks without expanding a spatial ERI into spin orbitals."""
    n = len(charges) // bits
    unrestricted = bits == 2 and np.ndim(h1e) == 3
    count, maximum = 0, 0.0
    rounded, correction = 0, 0.0

    def block(data, name, channels, *, one_body=False, exchange=False):
        nonlocal count, maximum, rounded, correction
        result, discarded, peak, changed, adjustment = _general_block(
            data,
            name,
            n,
            channels,
            mode_ids,
            pair_ids,
            charges,
            bits,
            one_body=one_body,
            exchange=exchange,
        )
        count += discarded
        maximum = max(maximum, peak)
        rounded += changed
        correction = max(correction, adjustment)
        return result

    if unrestricted:
        if (
            len(h1e) != 2
            or not isinstance(g2e, (tuple, list, np.ndarray))
            or (isinstance(g2e, np.ndarray) and not g2e.ndim)
            or len(g2e) != 3
        ):
            raise ValueError("unrestricted general_s1 needs (hα,hβ) and (gaa,gab,gbb)")
        ha, hb = (block(data, f"h1e[{s}]", [(s, s)], one_body=True) for s, data in enumerate(h1e))
        h = np.zeros((2 * n, 2 * n), dtype=np.result_type(ha, hb))
        h[::2, ::2], h[1::2, 1::2] = ha, hb
        # One array per independent spin block; ba is the pair transpose of ab.
        blocks = tuple(
            block(data, f"g2e[{s},{t}]", [(s, t)], exchange=s == t)
            for data, (s, t) in zip(g2e, ((0, 0), (0, 1), (1, 1)), strict=True)
        )

        def unrestricted_coulomb(a, i, b, j):
            a, i, b, j = np.broadcast_arrays(a, i, b, j)
            result = np.empty(a.shape, dtype=np.result_type(*blocks))
            for s, t in ((0, 0), (0, 1), (1, 0), (1, 1)):
                use = ((a & 1) == s) & ((b & 1) == t)
                g = blocks[s + t]
                if s > t:
                    g = g.transpose(2, 3, 0, 1)
                result[use] = g[a[use] >> 1, i[use] >> 1, b[use] >> 1, j[use] >> 1]
            return result

        coulomb = unrestricted_coulomb
    else:
        h = block(h1e, "h1e", [(s, s) for s in range(bits)], one_body=True)
        g = block(g2e, "g2e", [(s, t) for s in range(bits) for t in range(bits)], exchange=True)
        if bits == 2:
            h = np.kron(h, np.eye(2))

            def spatial_coulomb(a, i, b, j):
                return g[a >> 1, i >> 1, b >> 1, j >> 1]

            coulomb = spatial_coulomb
        else:

            def spinor_coulomb(a, i, b, j):
                return g[a, i, b, j]

            coulomb = spinor_coulomb

    return h, coulomb, count, maximum, (rounded, correction)
