"""Projected one-hop action for a shared multiplicative electronic tangent."""

import torch


@torch.no_grad()
def charge_forms(op, model, d, y, we, wv, tau, *, chunk=64, shells=1):
    """Accumulate <f_i psi | H | f_j psi> without a Cartesian derivative tensor.

    Only the ket factors need derivatives. Left and right factor ranks can
    differ inside factor_actions. Contract over all oscillator samples before
    applying the common electronic bra features, preserving node terms.
    """

    def features(z):
        return torch.cat([wv.new_ones((len(z), 1)), model.features(z)], 1)

    _, v, el, vib = model.factor_values(d[:1], y)

    def jet(z):
        return (features(z)[:, :, None] * el(z)[:, None, :]).flatten(1)

    # Construct one block for each disjoint oscillator shell. Transform the
    # individual shell intercepts back to one common amplitude at the end.
    def labels(z):
        return z.sum(1).clamp_max(shells - 1)

    def gated(z, values):
        if shells == 1:
            return values
        mask = torch.nn.functional.one_hot(labels(z), shells).to(values)
        return (mask[:, :, None] * values[:, None, :]).flatten(1)

    cache = []
    n = model.weight.numel() + 1
    right = gated(y, v)
    width = shells * n
    s = wv.new_zeros((width, width))
    k = torch.zeros_like(s)
    for x, wt in zip(d.split(chunk), we.split(chunk), strict=True):
        u = jet(x)
        amp = u[:, : v.shape[1]] @ v.T
        bra = amp * wv
        groups = labels(y)
        f = features(x)
        lhs = f.T * wt
        blocks = []
        for j in range(shells):
            sl = slice(j * n, (j + 1) * n)
            w = bra.masked_fill((groups != j)[None, :], 0)
            s[sl, sl] += lhs @ ((amp * w).sum(1, keepdim=True) * f)
            blocks.append(w)
        bras = torch.cat(blocks)
        # For fixed y the action on the right factors repeats for each
        # electronic tile, including multiplicities and boundary terms.
        cursor = 0

        def cached(z):
            nonlocal cursor
            if cursor == len(cache):
                cache.append((z, gated(z, vib(z))))
            words, result = cache[cursor]
            if not torch.equal(z, words):
                return gated(z, vib(z))
            cursor += 1
            return result

        for coeff, a, b in op.factor_actions(x, y, u, right, jet, cached, tau):
            aa = a.reshape(len(x), n, -1)
            projected = (bras @ b).reshape(shells, len(x), shells, -1)
            for j in range(shells):
                reduced = torch.bmm(aa, projected[j].transpose(1, 2))
                k[j * n : (j + 1) * n].addmm_(lhs, reduced.transpose(1, 2).flatten(1), alpha=coeff)
    if shells == 1:
        return s, k
    # psi = sum_s P_s psi, with one tangent for every (shell, lag).
    selector = torch.eye(width, device=k.device, dtype=k.dtype)
    offset = torch.arange(width, device=k.device) % n == 0
    basis = torch.cat((selector[:, offset].sum(1, keepdim=True), selector[:, ~offset]), 1)
    return basis.T @ s @ basis, basis.T @ k @ basis
