# Axial angular momentum and Abelian double groups

[简体中文](zh/symmetry.md) · [Documentation](README.md)

Linear molecules and relativistic spinor calculations often conserve axial angular momentum ($L_z$ or $J_z$) or Abelian double-group irreps rather than standard real point-group labels. In `nqs.torch`, you can declare these groups explicitly and attach a complete charge tuple to every electronic mode, assuming the input orbitals already diagonalize the corresponding unitary symmetry operators. Both complete `target` specifications and partial `sector` filters preserve every declared symmetry axis in the compiled Hamiltonian.

```bash
python examples/scalar_lz_ed.py
python examples/spinor_jz_ed.py
```

## Mode and orbital charges

When supplying explicit mode charges with `integral_layout="general_s1"`:

- **`LZ`** stores the integer orbital projection $m_l$ (in units of $\hbar$). Both spin components of a spatial orbital can share the same $m_l$, so a doubly occupied spatial orbital carries charge $2m_l$.
- **`JZ`** stores `two_mj = 2 * m_j`. Every single-electron spinor therefore has an odd `two_mj`, and the total `two_MJ` automatically shares the parity of the electron count. Spin–orbit Hamiltonians can mix $m_l$ and $m_s$ while conserving `JZ`.
- **Particle number and ordering.** Molecular mode layouts require exactly one `U1Fermi` axis with charge `1` per electronic mode. For `orbital_layout="spatial"`, provide charges in interleaved order `0α, 0β, 1α, 1β, ...`; for `orbital_layout="spinor"`, provide one charge per site. Always specify active-space target charges (subtracting frozen-core charges from any full-system quantum numbers).
- **Spin projection.** When a spin-restricted calculation also declares a spin-projection axis (`U1`), the four spatial local states `[0, α, β, αβ]` must carry local charges `(0, +1, -1, 0)`. Only declare symmetry axes that your integrals actually conserve.

```python
driver.set_symmetry_groups("U1Fermi", "U1", "LZ")
Q = driver.Q
driver.initialize_system(len(m_l), target=Q(n_elec, ms2, 0))
H = driver.get_qc_hamiltonian(
    h1e=h1,
    g2e=g2,
    orbital_layout="spatial",
    orbital_charges=[Q(1, s, m) for m in m_l for s in (1, -1)],
    integral_layout="general_s1",
)
```

With these axes, passing `sector={0: n_elec, 1: ms2}` instead of `target` retains all accessible $L_z$ values at fixed electron number and spin projection.

## Abelian double groups

Because half-integer spinors pick up a sign of $-1$ under a $2\pi$ rotation, twofold rotations $C_2$ and reflections $\sigma_{xy}$ have order 4 on fermionic states (characters $i^k$ for $k \in \mathbb{Z}_4$). `AbelianDoubleGroup` in `nqs_torch.hilbert` encodes these representations cleanly onto the driver's Abelian axes.

Pass `*group.groups` to `driver.set_symmetry_groups`, append `*group.encode(raw, spinor=True)` to each single-mode `Q`, use `group.encode(raw)` for a total-state target irrep, and call `group.decode(charges)` to recover the external label.

| Group | Internal charge axes | Encoded charges in AutoQC raw irrep order |
| --- | --- | --- |
| `C1*` | $Z_2$ center | `0, 1` |
| `Ci*` | $Z_2$ center $\times Z_2$ inversion | `(0,0), (0,1), (1,0), (1,1)` |
| `C2*` | $Z_4$ ($C_2$ about $z$) | `0, 2, 3, 1` |
| `Cs*` | $Z_4$ ($\sigma_{xy}$ reflection) | `0, 2, 3, 1` |
| `C2h*` | $Z_4$ ($C_2$ about $z$) $\times Z_2$ inversion | `(0,0), (2,1), (0,1), (2,0), (3,0), (1,0), (3,1), (1,1)` |

The table follows the AutoQC convention used in [examples/spinor_jz_ed.py](../examples/spinor_jz_ed.py); convert labels from other packages to this convention before encoding. Specifically, a $Z_4$ charge $k$ has character $i^k$:
- For $C_2(z)$, $k \equiv -2m_j \pmod 4$.
- For $\sigma_{xy} = \hat{\imath} C_2(z)$, inversion adds a phase factor, giving $k \equiv -2m_j + 2p \pmod 4$ where $p \in \{0, 1\}$ is the inversion charge.

Note that the double-group center ($2\pi$ rotation) is already fixed by electron-number parity, so incompatible or contradictory target combinations will yield an empty sector.

## Directed integrals (`general_s1`) and row compilation

`integral_layout="general_s1"` accepts full `float64` or `complex128` chemist integrals and audits Hermiticity ($h = h^\dagger$), complex-conjugation symmetry ($g_{pqrs}^* = g_{qpsr}$), and electron-pair exchange (mapping the $\alpha\beta$ block to $\beta\alpha$ in UHF). Every nonzero one-body entry must conserve the mode charge, and every nonzero two-body entry must conserve the sum of the two mode charges. Deviations up to $10^{-12}\ E_\mathrm{h}$ are treated as floating-point roundoff; pass `iprint=1` to inspect the audit report.

Validation runs in blocks, and identical mode and mode-pair charges are mapped to compact integer IDs at construction time. Row generation then filters allowed excitations by integer ID rather than repeating group arithmetic on every sampled configuration. When archiving inputs or comparing restarted runs, record the orbital ordering, mode charges, group convention, and integral layout together.
