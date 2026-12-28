# One-Step Lanczos Post-Processing (`OneStepLanczos`)

[简体中文](zh/one_step_lanczos.md) · [Documentation](README.md)

`OneStepLanczos` is an opt-in post-processing refinement for a frozen single ground-state wavefunction $f$. Native VMC training, samplers, and optimizers remain completely unchanged and off by default.

```bash
python examples/one_step_lanczos.py
```

## Method

Given a frozen single-state wavefunction $f$ and a Hermitian Hamiltonian $H$ with real shift $c$, `OneStepLanczos` builds the two-column Krylov basis $D = [f, r]$ with $r = (H - cI)f$ and solves the $2\times 2$ generalized eigenvalue problem

$$
S = \begin{pmatrix} m_0 & m_1 \\ m_1 & m_2 \end{pmatrix}, \qquad
K_c = \begin{pmatrix} m_1 & m_2 \\ m_2 & m_3 \end{pmatrix}, \qquad
m_j = \langle f | (H - cI)^j | f \rangle.
$$

- **Exact full-sector reference** (`FullSumState` or `exact=True` on small spaces): evaluates all four moments deterministically and verifies rank-1 fallback on exact eigenstates.
- **MC centers + exact row action** (`method="exact"`, `exact=False`): samples centers from a full-support defensive MH proposal (mean-calibrated scale $\tau = \mathbb{E}_\pi[|f|^2/\pi]$ + symmetric single/opposite-spin-double fermion hops) and computes exact $r_x$ and $((H - cI)r)_x$ by deduplicating one-hop neighbors per chunk without building $H^2$ or enumerating the Hilbert space.
- **MC centers + semistochastic four-moment estimator** (`method="semistochastic"`): uses conditionally independent replicas (`apply_operator_pair`) for $m_2$ and independent outer-edge / endpoint streams for $m_3$. Supports `deploy_mode="estimate_only"` when deterministic inference $Hf(x)$ is too expensive; noisy stochastic amplitudes are never deployed as a wavefunction.

Selection is strictly separated across **Panel A** (fit only), **Panel V** (one-sided 95% paired jackknife + Vehtari rank-normalized/folded split-$\hat{R}$ and bulk/tail ESS gates), and **Panel B** (independent final audit without re-selecting).

## Minimal Usage

```python
from nqs_torch.estimator import LanczosWavefunction, OneStepLanczos

# Given a compiled Hamiltonian H and trained VMC state (or single-state nn.Module):
solver = OneStepLanczos(H, method="exact", chunk_size=1024)
out = solver.solve(vmc.state, seed=1709)

print(out.status, out.selected, out.bare_energy_Eh, "->", out.candidate_energy_Eh)
psi = out.state  # Frozen deterministic LanczosWavefunction or frozen bare state
out.save("lanczos.pt")
reloaded = LanczosWavefunction.load("lanczos.pt", H=H, model=model_factory, verify=True)
```

`OneStepLanczosResult` exposes `state`, `selected` (`"lanczos"` or `"bare"`), `status`, `reason`, `bare_energy_Eh`, `candidate_energy_Eh`, `v_selection`, and `audit`.

## Scope and Guarantees

- Restricted to frozen **single ground states**; multi-state inputs (`MultiState`, `n_states`) and `method="direct"` are explicitly rejected.
- `solve(...)` never modifies the caller's parameters, buffers, training mode, optimizer, sampler chains, or CPU/CUDA RNG state.
- `LanczosWavefunction.load(path, H=H, model=template)` verifies SHA-256 parameter digests and Hamiltonian fingerprints, rejecting mismatched integrals, `ecore`, orbital ordering, or Hilbert spaces.

---

Related: [One-step Lanczos example](../examples/one_step_lanczos.py) · [Model-space refinement](model_space_refinement.md) · [Variational Monte Carlo](vmc.md)
