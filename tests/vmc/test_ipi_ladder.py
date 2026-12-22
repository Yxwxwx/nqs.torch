"""Independent full-space check of conditional bath moments."""

import torch

from tools.validation.ipi_phase6.bath_ladder import Control, measures


def test_conditional_measurement_counts_ladders_once():
    gen = torch.Generator().manual_seed(77)
    rows = torch.cartesian_prod(*[torch.arange(4)] * 3)
    rot = torch.linalg.qr(torch.randn((3, 4, 4), generator=gen, dtype=torch.double)).Q
    q, ref, h = torch.randn((3, len(rows)), generator=gen, dtype=torch.double)
    q[::3] = 0
    ref[::4] = 0
    ref = ref / ref.norm()
    mask = ref != 0
    ci = Control(rows[mask], ref[mask], rot, 1)
    y = rows[rows[:, 1] == 0]
    vacuum = rot[:, 0].gather(1, rows.T).prod(0) * (rows[:, 1] % 2 == 0)

    def ladder(x):
        return x.reshape(4, 4, 4).transpose(1, 2).reshape(len(y), 4)

    v, c = ci(y)
    torch.testing.assert_close(v, ladder(ref))
    torch.testing.assert_close(c, ladder(vacuum))
    hits = 1 + torch.arange(len(y)) % 3
    idx = torch.repeat_interleave(torch.arange(len(y)), hits)
    w = (len(idx) / hits.double()).sqrt()[idx, None]
    x = (ladder(q)[idx] * w, ladder(h)[idx] * w)
    info = measures(x, x, (x[0], v[idx] * w, c[idx] * w), -1.3, ci.pop, ci.a)
    e = q @ h / (q @ q)
    residual = (h - e * q).square()
    mass = ladder(residual)[idx].sum(1) * w[:, 0].square()
    expected = dict(
        E=e,
        r2=1e6 * residual.sum() / (q @ q),
        F=(q @ ref).square() / (q @ q),
        condon=(q @ vacuum).square() / (q @ q),
        s2=q[rows[:, 1] % 2 == 0].square().sum() / (q @ q),
        ess=mass.sum().square() / mass.square().sum(),
        peak=mass.max() / mass.sum(),
    )
    for key, a in expected.items():
        torch.testing.assert_close(a, a.new_tensor(info[key]), atol=1e-12, rtol=1e-12)
