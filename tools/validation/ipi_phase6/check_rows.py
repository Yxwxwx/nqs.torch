"""Offline cross-check against the supplied NumPy probes. No solver outcomes."""

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from nqs_torch.estimator._product_forms import evaluate_columns, joint_forms, pool_forms, row_action
from nqs_torch.hamiltonian.vibronic import PeierlsChain
from nqs_torch.models.vibronic import (
    low_products,
    orbital_frame,
    product_values,
    singlet_components,
)
from nqs_torch.optimizer._projected_correction import signed_step
from nqs_torch.sampler.vibronic import DeterminantGuide, ProductGuide

from .systems import bedt, pyrazine


def compare(a, b):
    x = a.detach().cpu().numpy() if torch.is_tensor(a) else a
    y = b.detach().cpu().numpy() if torch.is_tensor(b) else b
    np.testing.assert_allclose(x, y, atol=2.0e-10, rtol=2.0e-10)
    return float(np.max(abs(x - y)))


def check_chain(n, cap, device):
    anchor = importlib.import_module("ppp.anchor")
    rows = importlib.import_module("ppp.ppp_rows")
    forms = importlib.import_module("weak_forms")
    chain = PeierlsChain(n, nmax=cap, device=device)
    gen = torch.Generator(device=device).manual_seed(713)
    phi = orbital_frame(n, device=device)
    guide = DeterminantGuide(phi, optical=True, uniform=0)
    d = guide.draw(96, gen)
    gs, a, b = singlet_components(d, phi)
    ref, prob = anchor.head(d.cpu().numpy().reshape(-1, 2, n), anchor.orbitals(n))
    amp = compare(torch.stack([gs, (a + b) / 2**0.5], 1), ref)
    compare(guide.log_prob(d).exp(), prob[:, 1])
    y = torch.randint(cap + 1, (96, n), device=device, generator=gen)
    x = torch.cat((d, y), 1)
    z = x.cpu().numpy().reshape(-1, 3, n).astype(np.int16)
    moves = rows.Polyene(n, cap).rows(z)

    def angles(k):
        return torch.randn((k, 4), dtype=torch.float64, device=device, generator=gen)

    p = angles(2 * n)
    q = angles(n)

    def u(x):
        return torch.exp(1j * (x.double() @ p))

    def v(x):
        return torch.exp(1j * (x.double() @ q))

    cores = torch.randn((7, 4, 4), dtype=torch.complex128, device=device, generator=gen)

    def values(x):
        return evaluate_columns(u(x[:, : 2 * n]), v(x[:, 2 * n :]), cores)

    def oracle(z):
        return (
            values(torch.as_tensor(z.reshape(-1, 3 * n), device=device, dtype=torch.long))
            .cpu()
            .numpy()
        )

    expected = np.zeros((len(x), len(cores)), complex)
    np.add.at(expected, moves.owner, moves.coeff[:, None] * oracle(moves.kets(z)))
    hx = compare(row_action(chain, x, values, 1.0)[1], expected)
    e = d[:11]
    y = y[:13]
    grid = torch.cat([e.repeat_interleave(len(y), 0), y.repeat(len(e), 1)], 1)
    le = torch.randn(len(e), device=device, generator=gen, dtype=torch.float64)
    lv = torch.randn(len(y), device=device, generator=gen, dtype=torch.float64)
    sa, ka = pool_forms(chain, u, v, cores, (e, le), (y, lv), 0.413)
    sb, kb = joint_forms(chain, values, grid, (le[:, None] + lv).flatten(), 0.413, chunk=31)
    errors = [compare(sa, sb), compare(ka, kb)]
    for herm in [True, False]:
        direction = signed_step(sa, ka, hermitian=herm)
        target = forms.projected(sa.cpu().numpy(), ka.cpu().numpy(), hermitian=herm)
        errors.append(compare(direction.displacement, target["direction"]))
    print(
        json.dumps(
            dict(
                n=n,
                nmax=cap,
                rows=len(x),
                entries=len(moves.owner),
                amplitude=amp,
                hx=hx,
                errors=errors,
            )
        )
    )


def check_surface(n, levels, k, device):
    ref = importlib.import_module("pyra.pyra_response")
    h = pyrazine(n, levels, device=device)
    roots = low_products(torch.linalg.eigvalsh(h.local_matrices()), h.offset, h.parity, k + 2)
    m, q, f, labels, e, occ, _ = ref.build(n, levels, k, [0.0, 0.75, 2.5, 6.0])
    assert roots[k][1] == occ
    compare(roots[k][0], e)
    columns = torch.tensor(f, device=device)
    guide = ProductGuide(torch.ones(len(f), device=device), columns.square())
    x = guide.draw(512, torch.Generator(device=device).manual_seed(67))
    acts = ref.action(m, q, f, labels, 0.125)
    oracle = ref.sampled_action(x.cpu().numpy(), f, acts, 0.0)
    z, hz = row_action(h, x, lambda x: product_values(x, columns), 0.125)
    compare(guide.log_prob(x).exp(), z.square().mean(1))
    print(json.dumps(dict(n=n, levels=levels, k=k, anchor=occ, energy=e, hx=compare(hz, oracle))))


def small(device):
    src = Path(__file__).resolve().parents[3] / "plan/ipi-phase4"
    sys.path.insert(0, str(src))
    bed = importlib.import_module("bedt")
    y4 = importlib.import_module("pyra4")
    d, p, v = bed.basis("39", 24)
    cases = [(bedt(True, device), np.indices((24, 24)).reshape(2, -1).T, np.diag(d + 0.30 * p) + v)]
    occ, h, c = y4.operators(16)
    cases.append((pyrazine(4, 17, device=device, shifted=True), occ, h + c))
    for op, x, m in cases:
        states = torch.tensor(x, device=device)
        angle = torch.arange(op.modes, dtype=torch.float64, device=device) + 0.2

        def values(y):
            return torch.exp(1j * (y.double() @ angle))[:, None]

        exact = m @ values(states).cpu().numpy()
        print("surface", op.modes, compare(row_action(op, states, values, 1.0)[1], exact))


if __name__ == "__main__":
    dev = sys.argv[1]
    print(torch.__version__, dev, torch.cuda.get_device_name() if dev == "cuda" else "")
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "plan/ipi-phase6/probes"))
    for length, cut in [(30, 2), (30, 5), (18, 2), (10, 2), (6, 0), (6, 2)]:
        check_chain(length, cut, dev)
    for modes, lev, k in [(24, 16, 13), (24, 24, 61), (8, 16, 12)]:
        check_surface(modes, lev, k, dev)
    small(dev)
