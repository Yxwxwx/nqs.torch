"""Device-resident restarted Hermitian block subspace iteration."""

import torch


def _gram(x, y):
    return x.mH @ y


def _norms(x):
    return x.norm(dim=0)


def _cholesky_qr2(x, basis, gram=_gram):
    """Use small Cholesky factors when the normalized tall block has full numerical rank."""
    eye = torch.eye(x.shape[1], device=x.device, dtype=x.dtype)
    factor, info = torch.linalg.cholesky_ex(gram(x, x))
    if not bool((info == 0) & (factor.diagonal().abs().amin() >= 0.1)):
        return None
    x = x @ torch.linalg.solve_triangular(factor.mH, eye, upper=True)
    if basis is not None:
        x = x - basis @ gram(basis, x)
    product = gram(x, x)
    if not bool((product - eye).norm() <= 1e-7):
        return None
    factor = torch.linalg.cholesky(product)
    return x @ torch.linalg.solve_triangular(factor.mH, eye, upper=True)


def _orthogonalize(x, basis=None, *, cholesky=False, shard=None):
    """Twice project off the existing basis, then remove dependent directions."""
    gram, norms = (_gram, _norms) if shard is None else (shard.gram, shard.norms)
    if basis is not None:
        for _ in range(2):
            x = x - basis @ gram(basis, x)
    magnitude = norms(x)
    keep = magnitude > 1e-30
    x = x[:, keep]
    if x.shape[1] == 0:
        return x
    x = x / magnitude[keep]
    if cholesky:
        q = _cholesky_qr2(x, basis, gram)
        if q is not None:
            return q
    if shard is None:
        q, r = torch.linalg.qr(x, mode="reduced")
        # QR diagonals alone can miss dependent columns followed by independent ones.
        u, s, _ = torch.linalg.svd(r, full_matrices=False)
        q = q @ u[:, s > torch.finfo(s.dtype).eps * 32 * x.shape[1]]
    else:
        q = shard.rank_revealing_qr(x)
    if basis is not None and q.shape[1]:
        q = q - basis @ gram(basis, q)
        q = torch.linalg.qr(q, mode="reduced").Q if shard is None else shard.rank_revealing_qr(q)
    return q


def _ritz_residual(basis, images, vectors, values):
    """Form Ritz vectors and their residuals in the current Krylov basis."""
    u = basis @ vectors
    return u, images @ vectors - u * values


def solve_block(
    apply, d, k, *, dtype, device, tol, maxiter, seed, subspace, cholesky=False, shard=None
):
    """Return lowest Ritz pairs, using residual expansion and thick restarts."""
    rng_device = device if device.type == "cuda" else torch.device("cpu")
    gram, norms = (_gram, _norms) if shard is None else (shard.gram, shard.norms)
    local_rows = d if shard is None else shard.size
    rng = torch.Generator(device=rng_device).manual_seed(
        seed if shard is None else seed + shard.rank
    )
    width = min(d, k + 2)

    def random():
        return torch.randn((local_rows, width), generator=rng, dtype=dtype, device=rng_device).to(
            device
        )

    basis = _orthogonalize(random(), cholesky=cholesky, shard=shard)
    # Each rank owns only its local rows. Append columns without copying the
    # entire Krylov space at each iteration, including after a thick restart.
    storage = basis.new_empty((2, subspace, local_rows))
    vectors, actions = storage.transpose(1, 2)
    used = basis.shape[1]
    vectors[:, :used] = basis
    actions[:, :used] = apply(basis)
    products = used
    restarts = 0
    for iteration in range(1, maxiter + 1):
        basis, images = vectors[:, :used], actions[:, :used]
        projected = gram(basis, images)
        e, v = torch.linalg.eigh((projected + projected.mH) * 0.5)
        u, errors = _ritz_residual(basis, images, v[:, :k], e[:k])
        scale = e[:k].abs().clamp_min(1)
        if bool((norms(errors) <= tol * scale).all()) or iteration == maxiter:
            errors = apply(u) - u * e[:k]
            products += k
            if bool((norms(errors) <= tol * scale).all()) or iteration == maxiter:
                return e[:k], u, iteration, products, restarts
        if basis.shape[1] + k > subspace:
            restarts += 1
            keep = min(k + 2, basis.shape[1], subspace - k)
            ritz = v[:, :keep]
            vectors[:, :keep] = basis @ ritz
            actions[:, :keep] = images @ ritz
            used = keep
            basis = vectors[:, :used]
        delta = _orthogonalize(errors, basis, cholesky=cholesky, shard=shard)
        if not delta.shape[1]:
            delta = _orthogonalize(random(), basis, cholesky=cholesky, shard=shard)
        free = subspace - used
        delta = delta[:, :free]
        if not delta.shape[1]:
            return e[:k], u, iteration, products, restarts
        end = used + delta.shape[1]
        actions[:, used:end] = apply(delta)
        vectors[:, used:end] = delta
        products += delta.shape[1]
        used = end
