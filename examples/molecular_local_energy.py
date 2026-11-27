"""Evaluate a user-defined two-determinant neural backflow on a molecular Hamiltonian."""

import argparse
from importlib.util import find_spec

import numpy as np
import torch
from torch import nn

from nqs_torch import HamiltonianDriver, local_energy

if find_spec("triton") is not None:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    @triton.jit
    def _occupations(
        x,
        encoded,
        orbitals,
        batch,
        k: tl.constexpr,
        ne: tl.constexpr,
        spin: tl.constexpr,
        B: tl.constexpr,
        K: tl.constexpr,
        dense: tl.constexpr,
    ):
        r = tl.program_id(0) * B + tl.arange(0, B)
        i = tl.arange(0, K)
        active = (r[:, None] < batch) & (i[None, :] < k)
        if spin:
            occupied = tl.load(x + r[:, None] * k + i[None, :], active, 0).to(tl.int32)
        else:
            state = tl.load(x + r[:, None] * (k // 2) + (i[None, :] >> 1), active, 0)
            occupied = ((state >> (i[None, :] & 1)) & 1).to(tl.int32)
        rank = tl.cumsum(occupied, axis=1) - 1
        fixed = tl.sum(occupied, axis=1) == ne
        tl.store(
            orbitals + r[:, None] * ne + rank,
            i[None, :],
            active & fixed[:, None] & (occupied != 0) & (rank < ne),
        )
        tl.store(
            orbitals + r[:, None] * ne + i[None, :],
            k,
            (r[:, None] < batch) & ~fixed[:, None] & (i[None, :] < ne),
        )
        if dense:
            tl.store(encoded + r[:, None] * k + i[None, :], 2 * occupied - 1, active)

    @triton.jit
    def _select(
        projected,
        base,
        orbitals,
        out,
        batch,
        d: tl.constexpr,
        k: tl.constexpr,
        ne: tl.constexpr,
        B: tl.constexpr,
    ):
        i = tl.program_id(0) * B + tl.arange(0, B)
        # Write column-major matrices, the layout used by batched LU.
        row, col = i % ne, (i // ne) % ne
        det = (i // (ne * ne)) % d
        sample = i // (d * ne * ne)
        mask = sample < batch
        occupied = tl.load(orbitals + sample * ne + row, mask, 0).to(tl.int32)
        pos = (det * k + occupied) * ne + col
        valid = mask & (occupied < k)
        p = tl.load(projected + sample * (d * k * ne) + pos, valid, float("nan"))
        m = tl.load(base + pos, valid, 0)
        tl.store(out + i, p + m, mask)

    @triton.jit
    def _signed_lu_sum(
        lu,
        pivots,
        output,
        batch,
        d: tl.constexpr,
        ne: tl.constexpr,
        stride_batch: tl.constexpr,
        stride_det: tl.constexpr,
        stride_diag: tl.constexpr,
        B: tl.constexpr,
        D: tl.constexpr,
        N: tl.constexpr,
    ):
        # PyTorch's partial-pivot LU returns one-based row swaps for each diagonal.
        bra = tl.program_id(0) * B + tl.arange(0, B)
        det = tl.arange(0, D)
        i = tl.arange(0, N)
        valid = (bra[:, None, None] < batch) & (det[None, :, None] < d) & (i[None, None, :] < ne)
        diagonal = tl.load(
            lu
            + bra[:, None, None] * stride_batch
            + det[None, :, None] * stride_det
            + i[None, None, :] * stride_diag,
            valid,
            1.0,
        )
        pivot = tl.load(
            pivots + (bra[:, None, None] * d + det[None, :, None]) * ne + i[None, None, :],
            valid,
            0,
        )
        swaps = tl.sum(
            ((pivot != i[None, None, :] + 1) & valid).to(tl.int32) + (diagonal < 0).to(tl.int32),
            axis=2,
        )
        logabs = tl.sum(libdevice.log(tl.abs(diagonal)), axis=2)
        logabs = tl.where(det[None, :] < d, logabs, -float("inf"))
        scale = tl.max(logabs, axis=1)
        scale = tl.where(scale == -float("inf"), 0.0, scale)
        total = tl.sum(
            tl.where((swaps & 1) == 0, 1.0, -1.0) * libdevice.exp(logabs - scale[:, None]), axis=1
        )
        tl.store(output + 2 * bra, scale + libdevice.log(tl.abs(total)), bra < batch)
        pi = tl.full((), 3.141592653589793, tl.float64)
        tl.store(output + 2 * bra + 1, tl.where(total < 0, pi, 0.0), bra < batch)
else:
    triton = None


class NeuralBackflow(nn.Module):
    """User model compatible with the old native FP64 multi-determinant NNBF.

    M[D,K,N], W1[T,K], b1[T], W2[D*K*N,T]; normalization is one.
    K counts ordered spin orbitals (or ordered sites for a spin wavefunction).
    """

    def __init__(self, weights, *, spin=False):
        super().__init__()
        self.spin = spin
        for key in ("M", "W1", "b1", "W2"):
            self.register_buffer(key, torch.as_tensor(weights[key], dtype=torch.float64))
        self.components, self.modes, self.particles = self.M.shape
        self.register_buffer("modes_index", torch.arange(self.modes))
        self._cpu_slogdet = getattr(torch.ops.nqs_torch_simd, "slogdet", None)
        self._cpu_encode = getattr(torch.ops.nqs_torch_simd, "encode_occupations", None)
        self._cuda_fused = getattr(torch.ops.nqs_torch_simt, "fused_forward", None)
        limits = {(16, 8): 4096, (20, 10): 8192, (24, 12): 8192, (20, 14): 8192, (32, 16): 32768}
        self._cuda_fused_limit = limits.get((self.modes, self.particles), 0)
        projection = "projected_slogsum_wide" if self.particles == 18 else "projected_slogsum"
        if (self.modes, self.particles) in ((16, 8), (20, 10), (20, 14)):
            projection = "projected_slogsum_grouped"
        self._cuda_projection = getattr(torch.ops.nqs_torch_simt, projection, None)

    def _encode(self, x, fast, *, dense=True):
        if fast:
            occupied = torch.empty((len(x), self.particles), device=x.device, dtype=torch.int64)
            encoded = (
                torch.empty((len(x), self.modes), device=x.device, dtype=self.M.dtype)
                if dense
                else None
            )
            _occupations[(triton.cdiv(len(x), 32),)](
                x.contiguous(),
                encoded if dense else occupied,
                occupied,
                len(x),
                self.modes,
                self.particles,
                self.spin,
                32,
                triton.next_power_of_2(self.modes),
                dense,
            )
            return encoded, occupied
        if (
            self._cpu_encode is not None
            and x.device.type == "cpu"
            and x.dtype == torch.int64
            and self.M.dtype == torch.float64
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
        ):
            return self._cpu_encode(x, self.particles, self.spin)
        if self.spin:
            occupation = x
        else:
            occupation = torch.stack((x & 1, x >> 1), dim=-1).flatten(1)
        occupied = (
            torch.where(occupation != 0, self.modes_index, self.modes)
            .topk(self.particles, dim=1, largest=False)
            .values
        )
        return 2 * occupation.to(self.M.dtype) - 1, occupied

    def _selected(self, hidden, occupied, fast):
        if fast:
            # Keep the projection as one GEMM, then add the base on occupied rows.
            projected = hidden @ self.W2.T
            selected = hidden.new_empty(
                (len(hidden), self.components, self.particles, self.particles)
            )
            _select[(triton.cdiv(selected.numel(), 128),)](
                projected,
                self.M,
                occupied,
                selected,
                len(hidden),
                self.components,
                self.modes,
                self.particles,
                128,
            )
            return selected.transpose(-2, -1)
        matrices = nn.functional.linear(hidden, self.W2, self.M.flatten()).reshape(
            -1, self.components, self.modes, self.particles
        )
        return matrices.gather(
            2, occupied[:, None, :, None].expand(-1, self.components, -1, self.particles)
        )

    def forward(self, x):
        if not len(x):
            return x.new_empty(0, dtype=torch.complex128)
        fast = (
            x.is_cuda
            and torch.version.hip is None
            and triton is not None
            and not torch.is_grad_enabled()
        )
        if (
            fast
            and self._cuda_fused is not None
            and len(x) <= self._cuda_fused_limit
            and self.components == 2
            and x.dtype == torch.int64
            and self.W1.shape == (20, self.modes)
            and self.W1.dtype == self.b1.dtype == self.M.dtype == self.W2.dtype == torch.float64
            and not torch.compiler.is_compiling()
        ):
            return self._cuda_fused(x, self.W1, self.b1, self.M, self.W2, self.spin)
        use_occupied = (
            fast
            and len(x) >= 32768
            and (self.modes, self.particles) in ((24, 12), (36, 18))
            and self.W1.shape == (20, self.modes)
            and self.W1.dtype == torch.float64
            and not torch.compiler.is_compiling()
        )
        encoded, occupied = self._encode(x, fast, dense=not use_occupied)
        if use_occupied:
            # For ±1 input, the nqs.cpp occupied-index linear layer is 2*sum(occupied)-sum(all).
            selected = nn.functional.embedding_bag(
                occupied.clamp_max(self.modes - 1), self.W1.T, mode="sum"
            )
            if self.particles == 18:
                pre_hidden = torch.add(self.b1 - self.W1.sum(1), selected, alpha=2)
            else:
                pre_hidden = 2 * selected - self.W1.sum(1) + self.b1
        else:
            pre_hidden = nn.functional.linear(encoded, self.W1, self.b1)
        hidden = nn.functional.gelu(pre_hidden)
        if (
            fast
            and self._cuda_projection is not None
            and self.components == 2
            and (self.modes, self.particles)
            in ((16, 8), (20, 10), (24, 12), (20, 14), (32, 16), (36, 18))
            and hidden.shape[1] == 20
            and hidden.dtype == torch.float64
            and self.M.is_contiguous()
            and self.W2.is_contiguous()
            and not torch.compiler.is_compiling()
        ):
            return self._cuda_projection(hidden, self.M, self.W2, occupied)
        selected = self._selected(hidden, occupied, fast)
        if fast:
            lu, pivots, _ = torch.linalg.lu_factor_ex(selected, check_errors=False)
            output = selected.new_empty((len(x), 2))
            d, ne = self.components, self.particles
            block = 16 if len(x) >= 4096 else 1
            _signed_lu_sum[(triton.cdiv(len(x), block),)](
                lu,
                pivots.contiguous(),
                output,
                len(x),
                d,
                ne,
                lu.stride(0),
                lu.stride(1),
                lu.stride(2) + lu.stride(3),
                block,
                triton.next_power_of_2(d),
                triton.next_power_of_2(ne),
                num_warps=4 if block > 1 else 1,
            )
            return torch.view_as_complex(output)
        if (
            self._cpu_slogdet is not None
            and selected.device.type == "cpu"
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
        ):
            sign, magnitude = self._cpu_slogdet(selected)
        else:
            sign, magnitude = torch.linalg.slogdet(selected)
        scale = magnitude.amax(dim=1)
        scale = torch.where(scale == -torch.inf, 0, scale)
        total = (sign * (magnitude - scale[:, None]).exp()).sum(1)
        return torch.complex(scale + total.abs().log(), (total < 0).to(scale.dtype) * torch.pi)


def demo_data():
    """Three arbitrary spatial orbitals with a nontrivial XOR irrep, in Hartree."""
    rng = np.random.default_rng(144)
    return {
        "ncas": 3,
        "n_elec": 2,
        "spin": 0,
        "orb_sym": [0, 1, 1],
        "ecore": 0.25,
        "h1e": np.array([[-1.1, 0, 0], [0, -0.7, -0.2], [0, -0.2, -0.47]]),
        "g2e": np.zeros(21),
        "M": rng.normal(0, 0.5, (2, 6, 2)),
        "W1": rng.normal(0, 0.4, (5, 6)),
        "b1": rng.normal(0, 0.15, (5,)),
        "W2": rng.normal(0, 0.01, (24, 5)),
    }


def evaluate(data, device="cpu"):
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1", "AbelianPG")
    driver.initialize_system(
        int(data["ncas"]),
        target=driver.Q(int(data["n_elec"]), int(data["spin"]), 1),
        orb_sym=data["orb_sym"],
    )
    h = driver.get_qc_hamiltonian(h1e=data["h1e"], g2e=data["g2e"], ecore=data["ecore"])
    model = NeuralBackflow(data).to(device)
    x = h.index.unrank(torch.arange(h.index.dimension)).to(device)
    rows = h.connections(x)
    eigenvalues = h.diagonalize(k=2, representation="csr", device=device).eigenvalues
    energies = local_energy(h, model, x)
    with torch.no_grad():
        psi = model(x).exp().cpu().numpy()
    np.testing.assert_allclose(
        energies.cpu().numpy(), (h.to_scipy_csr() @ psi) / psi, atol=1e-10, rtol=1e-9
    )
    return x, rows, eigenvalues, energies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cpu-simd-library", help="optional built CPU SIMD operator")
    args = parser.parse_args()
    if args.cpu_simd_library:
        torch.ops.load_library(args.cpu_simd_library)
    x, rows, eigenvalues, energies = evaluate(demo_data(), args.device)
    print(f"Irrep 1, dimension {len(x)}, {len(rows.values)} off-diagonal entries")
    print(f"Lowest energies [Eh] {eigenvalues.tolist()}")
    for state, value in zip(x.tolist(), energies.tolist()):
        print(f"{state}  E_loc = {value:.12g} Eh")


if __name__ == "__main__":
    main()
