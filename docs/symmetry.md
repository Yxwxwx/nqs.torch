# Axial angular momentum and Abelian double groups

[简体中文](zh/symmetry.md) · [Documentation](README.md)

Linear molecules and relativistic spinor Hamiltonians conserve axial angular momentum ($L_z$ or $J_z$) or Abelian double-group irreps rather than real point-group XOR labels. When input orbitals diagonalize the corresponding unitary symmetry operators, `nqs.torch` lets you declare these axes explicitly and attach full charge tuples to every electronic mode; both full `target` sectors and partial `sector` filters enforce all declared symmetries during row compilation, ED, sampling, and VMC.

## Explicit mode charges (`LZ`, `JZ`)

With `integral_layout="general_s1"`, declare conserved axes and assign one `Q` tuple per electronic mode:

- **`LZ`** records integer orbital angular momentum $m_l$ (in units of $\hbar$); doubly occupied spatial orbitals carry $2m_l$.
- **`JZ`** records `two_mj = 2 * m_j` (odd integers on single-electron spinors, so total `two_MJ` shares electron-count parity). Spin–orbit coupling can mix $m_l$ and $m_s$ while conserving `JZ`.
- **Mode ordering and active charges.** Declare exactly one `U1Fermi` axis with charge `1` per mode. Pass `orbital_charges` in interleaved `0α, 0β, 1α, 1β, ...` order for `orbital_layout="spatial"`, or one entry per site for `orbital_layout="spinor"`. Target charges refer strictly to the active space (subtract frozen-core contributions first). When a spin-restricted spatial calculation includes a `U1` spin-projection axis, `[0, α, β, αβ]` carries local charges `(0, +1, -1, 0)`.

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

Passing `sector={0: n_elec, 1: ms2}` instead of `target` retains all reachable $L_z$ sectors at fixed $(N_e, 2S_z)$.

## Abelian double groups (`AbelianDoubleGroup`)

Because half-integer spinors acquire a factor of $-1$ under a $2\pi$ rotation, twofold rotations $C_2$ and reflections $\sigma_{xy}$ have order 4 on fermionic states (characters $i^k$, $k \in \mathbb{Z}_4$). `AbelianDoubleGroup` in `nqs_torch.hilbert` maps double-group irreps onto the driver's Abelian axes: pass `*group.groups` to `set_symmetry_groups`, append `*group.encode(raw, spinor=True)` to each single-mode `Q`, encode total target states via `group.encode(raw)`, and recover external labels via `group.decode(charges)`.

| Double group | Internal axes | Encoded charges (AutoQC raw irrep order) |
| --- | --- | --- |
| `C1*` | $Z_2$ center | `0, 1` |
| `Ci*` | $Z_2$ center $\times Z_2$ inversion | `(0,0), (0,1), (1,0), (1,1)` |
| `C2*` | $Z_4$ ($C_2$ about $z$) | `0, 2, 3, 1` |
| `Cs*` | $Z_4$ ($\sigma_{xy}$ reflection) | `0, 2, 3, 1` |
| `C2h*` | $Z_4$ ($C_2$ about $z$) $\times Z_2$ inversion | `(0,0), (2,1), (0,1), (2,0), (3,0), (1,0), (3,1), (1,1)` |

In this AutoQC convention (convert labels from other codes before encoding), a $Z_4$ charge $k$ has character $i^k$ with $k \equiv -2m_j \pmod 4$ for $C_2(z)$ and $k \equiv -2m_j + 2p \pmod 4$ for $\sigma_{xy} = \hat{\imath}C_2(z)$ ($p \in \{0, 1\}$ is inversion parity). Because the $2\pi$-rotation center is fixed by electron-number parity, inconsistent target combinations produce an empty sector.

## `general_s1` symmetry audit and integer-ID compilation

`integral_layout="general_s1"` accepts full `float64` or `complex128` chemist integrals and audits Hermiticity ($h = h^\dagger$), complex-conjugation symmetry ($g_{pqrs}^* = g_{qpsr}$), electron-pair exchange, and mode/pair charge conservation up to $10^{-12}\ E_\mathrm{h}$ roundoff (pass `iprint=1` to print the audit summary). Mode and mode-pair charges compile once into compact integer IDs so runtime row generation filters legal excitations by integer lookup without repeating group arithmetic per sample.
