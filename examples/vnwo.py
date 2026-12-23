"""Standalone single-file Variational Neural Wave Operator (vNWO) example on H4.

Demonstrates the complete public-API vNWO workflow without any dependency on ``tools/``,
``plan/``, or PySCF:
  1. Synthetic 4-orbital H4-like electronic Hamiltonian in FP64 (36 determinants).
  2. Minimal core reference ``T``, analytic 1-hop anchor ``Z^0``, and 2-root neural heads.
  3. Full-expansion Ritz selection (``solve_full_vnwo_ritz_from_moments``) + fixed-coefficient
     physical-trace joint MinSR micro-steps (``vnwo_fixed_coeff_joint_step``).
"""

from __future__ import annotations

import numpy as np
import torch

from nqs_torch.estimator import (
    NWOAnalyticAnchor,
    NWOReference,
    QProjectedFamily,
    VNWODeployState,
    evaluate_vnwo_action,
    solve_full_vnwo_ritz_from_moments,
)
from nqs_torch.gradient import (
    RealParameterLayout,
    apply_vnwo_dual_cap,
    vnwo_fixed_coeff_joint_step,
)
from nqs_torch.gradient._amplitude import parameter_jacobian_rows
from nqs_torch.gradient._nwo import eval_scaled_amplitudes
from nqs_torch.hamiltonian import HamiltonianDriver
from nqs_torch.models import SpinAdaptedNNBF, StateCollection


def _make_h4_hamiltonian() -> object:
    rng = np.random.default_rng(7)
    n = 4
    h1 = np.diag([-1.8, -1.1, -0.3, 0.4]) + 0.12 * rng.standard_normal((n, n))
    h1 = 0.5 * (h1 + h1.T)
    g = rng.standard_normal((n, n, n, n)) * 0.04
    g = 0.5 * (g + g.transpose(1, 0, 2, 3))
    g = 0.5 * (g + g.transpose(0, 1, 3, 2))
    g = 0.5 * (g + g.transpose(2, 3, 0, 1))
    drv = HamiltonianDriver()
    drv.set_symmetry_groups("U1Fermi", "U1")
    drv.initialize_system(n, target=drv.Q(4, 0))
    return drv.get_qc_hamiltonian(h1e=h1, g2e=g, ecore=0.0)


def main() -> None:
    torch.set_default_dtype(torch.float64)
    H = _make_h4_hamiltonian()
    m = 2
    ref = NWOReference.from_patterns(
        H, [(2, 2, 0, 0), (2, 1, 1, 0)], two_s=0, tile_size=16, device="cpu"
    )
    blk0 = ref.initial(n_roots=m, downshift=0.2, version=0)
    anchor = NWOAnalyticAnchor.build(H, ref, blk0, min_denom_tol=1e-4)

    heads = [
        SpinAdaptedNNBF(
            H.space,
            two_s=0,
            two_sz=0,
            spin_tree=None,
            decomposition="fourier",
            hidden_sizes=(8,),
            n_orbital_sets=1,
        ).double()
        for _ in range(m)
    ]
    model = StateCollection(heads)
    log_scales = torch.zeros(m, dtype=torch.float64)
    rows = ref.space.index.unrank(torch.arange(ref.space.index.dimension))
    weights = torch.ones(len(rows), dtype=torch.float64)

    # Exact small-system reference blocks
    T_all = ref.lookup_T(rows).double()
    HT_all = ref.lookup_HT(rows).double()
    Z_all = anchor.lookup(ref.space, rows).double()
    # Exact HZ via AnchorActionCache
    from nqs_torch.local_energy import AnchorActionCache, apply_operator

    HZ_all, _ = AnchorActionCache.from_anchor(ref, anchor).evaluate(
        H, anchor.keys, anchor.values, rows
    )
    HZ_all = HZ_all.double()
    blocks = {
        "A": (T_all.T @ HT_all).numpy(),
        "S_ZZ": (Z_all.T @ Z_all).numpy(),
        "K_ZZ": (Z_all.T @ HZ_all).numpy(),
        "K_TZ": (T_all.T @ HZ_all).numpy(),
    }

    q_fam = QProjectedFamily(model, ref)
    layouts = [RealParameterLayout(h) for h in heads]

    def _select() -> dict:
        with torch.no_grad():
            f_c = q_fam.amplitude(rows, log_scale=log_scales[None, :]).real.double()
            hf_c = apply_operator(
                H, q_fam, rows, log_scale=log_scales[None, :], method="exact"
            ).real.double()
            s_zf = (Z_all.T @ f_c).numpy()
            k_tf = (HT_all.T @ f_c).numpy()
            L_z = np.linalg.solve(blocks["S_ZZ"], s_zf)
            r_c = f_c - Z_all @ torch.tensor(L_z, dtype=torch.float64)
            hr_c = hf_c - HZ_all @ torch.tensor(L_z, dtype=torch.float64)
            D = torch.cat((Z_all, r_c), dim=1)
            HD = torch.cat((HZ_all, hr_c), dim=1)
            return solve_full_vnwo_ritz_from_moments(
                blocks, s_zf, k_tf, L_z, (D.T @ D).numpy(), (D.T @ HD).numpy(), 0.0, n_roots=m
            )

    sol = _select()
    print(f"Initial vNWO Ritz energies (Eh): {sol['energies_Eh']}")

    for step in range(4):
        state = VNWODeployState(
            n_roots=m,
            D_T=torch.tensor(sol["D_T"], dtype=torch.float64),
            D_Z=torch.tensor(sol["D_Z"], dtype=torch.float64),
            W=torch.tensor(sol["W"], dtype=torch.float64),
            log_scales=log_scales,
            model=model,
            mask_core=True,
        )
        X, HX = evaluate_vnwo_action(state, H, ref, anchor, None, rows, method="exact")
        active = ~ref.is_core_mask(rows)
        jlist = []
        for ih, (head, lay) in enumerate(zip(heads, layouts, strict=True)):
            j_mat = torch.zeros((len(rows), lay.n_parameters), dtype=torch.float64)
            ls_i = log_scales[ih]
            jj = parameter_jacobian_rows(
                lambda a, h=head, ls_i=ls_i: eval_scaled_amplitudes(h, a, ls_i).real,
                rows[active],
                lay,
                chunk_size=64,
                functional_eval=lambda mod, a, ls_i=ls_i: eval_scaled_amplitudes(mod, a, ls_i).real,
            )
            j_mat[active] = jj.detach().reshape(int(active.sum()), -1).double()
            jlist.append(j_mat)
        res = vnwo_fixed_coeff_joint_step(X, HX, state.W, jlist, weights, damping=1e-3)
        eta, scaled, _, _ = apply_vnwo_dual_cap(res.steps, res.tangent_norm)
        with torch.no_grad():
            for lay, ds in zip(layouts, scaled, strict=True):
                th = lay.pack_parameters() + ds
                for p, v in zip(lay.parameters, lay.unflatten(th), strict=True):
                    p.copy_(v)
        sol = _select()
        print(
            f"Step {step + 1}: eta={eta:.4f} slope={res.predicted_slope:.4e} E={sol['energies_Eh']}"
        )


if __name__ == "__main__":
    main()
