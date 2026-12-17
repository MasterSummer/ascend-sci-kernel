"""Golden reference for M1-L5-01: pme_full_bspline_fft_force.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Implements full Smooth Particle Mesh Ewald (SPME, Essmann et al. 1995 / torch-pme / MindSPONGE):
  3D cardinal B-spline charge spread -> 3D RFFT -> reciprocal influence kernel ->
  3D IRFFT -> exact reciprocal energy & analytical force gather.
"""

from __future__ import annotations

import math
from typing import Any

import torch


def _bspline_eval_and_deriv(f: torch.Tensor, order: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate cardinal B-spline M_p(f + s) and dM_p/du(f + s) for s=0..p-1, f in [0, 1).

    Args:
        f: [...,] fractional offsets in [0, 1)
        order: B-spline order p >= 2 (typically 4 or 6)
    Returns:
        M: [..., p], dM: [..., p]
    """
    assert order >= 2, f"B-spline order must be >= 2, got {order}"
    M = torch.stack((f, 1.0 - f), dim=-1)  # order 2: [..., 2]
    if order == 2:
        dM = torch.stack((torch.ones_like(f), -torch.ones_like(f)), dim=-1)
        return M, dM

    z = torch.zeros_like(f).unsqueeze(-1)
    prev = M
    for k in range(3, order + 1):
        prev = M
        s = torch.arange(k, device=f.device, dtype=f.dtype)
        u = f.unsqueeze(-1) + s  # [..., k]
        m_cur = torch.cat((prev, z), dim=-1)
        m_shift = torch.cat((z, prev), dim=-1)
        M = (u * m_cur + (float(k) - u) * m_shift) / float(k - 1)

    dM = torch.cat((prev, z), dim=-1) - torch.cat((z, prev), dim=-1)
    return M, dM


def _bspline_modulus_sq(K: int, order: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Compute |b(m)|^2 = |sum_{k=0}^{p-2} M_p(k+1) exp(2*pi*i*m*k/K)|^{-2} for m=0..K-1."""
    zero = torch.zeros((1,), device=device, dtype=dtype)
    M_int, _ = _bspline_eval_and_deriv(zero, order)  # [1, p]
    # M_p(1), ..., M_p(p-1)
    coeffs = M_int[0, 1:]  # [p - 1]
    k = torch.arange(order - 1, device=device, dtype=dtype)
    m = torch.arange(K, device=device, dtype=dtype)
    ang = (2.0 * math.pi / float(K)) * torch.outer(m, k)
    denom_r = torch.matmul(torch.cos(ang), coeffs)
    denom_i = torch.matmul(torch.sin(ang), coeffs)
    denom2 = denom_r * denom_r + denom_i * denom_i
    return torch.where(denom2 > 1e-30, 1.0 / denom2.clamp(min=1e-30), torch.zeros_like(denom2))


def _core(
    positions: torch.Tensor,
    charges: torch.Tensor,
    cell: torch.Tensor,
    nx: int,
    ny: int,
    nz: int,
    alpha: float,
    order: int,
    compute_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_dtype = positions.dtype
    if compute_dtype is not None:
        pos = positions.to(compute_dtype)
        q = charges.to(compute_dtype)
        h_cell = cell.to(compute_dtype)
    else:
        pos = positions
        q = charges.to(pos.dtype)
        h_cell = cell.to(pos.dtype)

    dt = pos.dtype
    dev = pos.device
    N = pos.shape[0]
    p = int(order)
    K_vec = torch.tensor([nx, ny, nz], device=dev, dtype=dt)

    # Cell inverse & volume (rows of cell are lattice vectors a1, a2, a3)
    cell_inv = torch.linalg.inv(h_cell)
    vol = torch.abs(torch.linalg.det(h_cell))

    # Scaled fractional coordinates u in [0, K)
    frac = torch.remainder(torch.matmul(pos, cell_inv), 1.0)
    u = frac * K_vec.unsqueeze(0)  # [N, 3]
    g_floor = torch.floor(u)
    g_idx = g_floor.to(torch.int64)  # [N, 3]
    f = u - g_floor  # [N, 3] in [0, 1)

    # Cardinal B-spline weights and derivatives: each [N, 3, p]
    M, dM = _bspline_eval_and_deriv(f, p)

    # 1. Chunked 3D B-spline charge spread onto Q [nx, ny, nz]
    offsets = torch.arange(p, device=dev, dtype=torch.int64)
    Q_flat = torch.zeros((nx * ny * nz,), device=dev, dtype=dt)

    # Chunk size keeps [chunk, p^3] memory small even for N=200k, order=6
    p3 = p * p * p
    chunk_sz = max(1, min(N, 2_000_000 // max(1, p3)))

    for s0 in range(0, N, chunk_sz):
        s1 = min(N, s0 + chunk_sz)
        ix = torch.remainder(g_idx[s0:s1, 0:1] - offsets.unsqueeze(0), nx)  # [C, p]
        iy = torch.remainder(g_idx[s0:s1, 1:2] - offsets.unsqueeze(0), ny)
        iz = torch.remainder(g_idx[s0:s1, 2:3] - offsets.unsqueeze(0), nz)

        flat_idx = (
            (ix[:, :, None, None] * (ny * nz))
            + (iy[:, None, :, None] * nz)
            + iz[:, None, None, :]
        ).reshape(-1)

        mx, my, mz = M[s0:s1, 0, :], M[s0:s1, 1, :], M[s0:s1, 2, :]
        w3d = (mx[:, :, None, None] * my[:, None, :, None] * mz[:, None, None, :]) * q[s0:s1].view(-1, 1, 1, 1)
        Q_flat.index_add_(0, flat_idx, w3d.reshape(-1))

    Q = Q_flat.view(nx, ny, nz)

    # 2. Reciprocal influence function G(m) on rfftn frequency grid [nx, ny, nz//2 + 1]
    mx_f = torch.fft.fftfreq(nx, d=1.0 / nx, device=dev, dtype=dt)
    my_f = torch.fft.fftfreq(ny, d=1.0 / ny, device=dev, dtype=dt)
    mz_f = torch.fft.rfftfreq(nz, d=1.0 / nz, device=dev, dtype=dt)
    gx, gy, gz = torch.meshgrid(mx_f, my_f, mz_f, indexing="ij")
    m_grid = torch.stack((gx, gy, gz), dim=-1)  # [nx, ny, nz_f, 3]
    # k = 2*pi * m @ cell_inv.T
    k_vec = (2.0 * math.pi) * torch.matmul(m_grid, cell_inv.transpose(0, 1))
    k2 = (k_vec * k_vec).sum(dim=-1)

    bx2 = _bspline_modulus_sq(nx, p, dev, dt)
    by2 = _bspline_modulus_sq(ny, p, dev, dt)
    bz2 = _bspline_modulus_sq(nz, p, dev, dt)[: nz // 2 + 1]
    b_mod2 = bx2[:, None, None] * by2[None, :, None] * bz2[None, None, :]

    inv_4a2 = 1.0 / (4.0 * float(alpha) * float(alpha))
    safe_k2 = torch.where(k2 > 0.0, k2, torch.ones_like(k2))
    G = (4.0 * math.pi / vol) * torch.exp(-k2 * inv_4a2) / safe_k2 * b_mod2
    G[0, 0, 0] = 0.0

    # 3. 3D RFFT -> multiply by real symmetric G -> 3D IRFFT (norm="forward" preserves Parseval factor)
    Q_hat = torch.fft.rfftn(Q, dim=(-3, -2, -1), norm="backward")
    Q_hat_real = torch.view_as_real(Q_hat)
    Phi_hat = torch.view_as_complex((Q_hat_real * G.unsqueeze(-1)).contiguous())
    Phi = torch.fft.irfftn(Phi_hat, s=(nx, ny, nz), dim=(-3, -2, -1), norm="forward")

    # Reciprocal electrostatic energy E_rec = 0.5 * sum(Q * Phi)
    energy = (0.5 * (Q * Phi).sum()).view(1)

    # 4. Chunked 3D B-spline analytical force gather
    Phi_flat = Phi.reshape(-1)
    f_frac_chunks: list[torch.Tensor] = []
    for s0 in range(0, N, chunk_sz):
        s1 = min(N, s0 + chunk_sz)
        ix = torch.remainder(g_idx[s0:s1, 0:1] - offsets.unsqueeze(0), nx)
        iy = torch.remainder(g_idx[s0:s1, 1:2] - offsets.unsqueeze(0), ny)
        iz = torch.remainder(g_idx[s0:s1, 2:3] - offsets.unsqueeze(0), nz)

        flat_idx = (
            (ix[:, :, None, None] * (ny * nz))
            + (iy[:, None, :, None] * nz)
            + iz[:, None, None, :]
        ).reshape(-1)
        phi_loc = Phi_flat.index_select(0, flat_idx).view(s1 - s0, p, p, p)

        mx, my, mz = M[s0:s1, 0, :], M[s0:s1, 1, :], M[s0:s1, 2, :]
        dmx, dmy, dmz = dM[s0:s1, 0, :], dM[s0:s1, 1, :], dM[s0:s1, 2, :]

        # Separable contractions over (p, p, p) avoid forming 3 full [C, p, p, p] tensors
        # Contract z first:
        phi_z = torch.einsum("cxyz,cz->cxy", phi_loc, mz)
        phi_dz = torch.einsum("cxyz,cz->cxy", phi_loc, dmz)

        df_x = torch.einsum("cxy,cx,cy->c", phi_z, dmx, my)
        df_y = torch.einsum("cxy,cx,cy->c", phi_z, mx, dmy)
        df_z = torch.einsum("cxy,cx,cy->c", phi_dz, mx, my)

        qc = -q[s0:s1]
        f_chunk = torch.stack((df_x * (qc * nx), df_y * (qc * ny), df_z * (qc * nz)), dim=-1)
        f_frac_chunks.append(f_chunk)

    f_frac = torch.cat(f_frac_chunks, dim=0)  # [N, 3]
    forces = torch.matmul(f_frac, cell_inv.transpose(0, 1))
    return energy.to(out_dtype).contiguous(), forces.to(out_dtype).contiguous()


def pme_full_bspline_fft_force(
    positions: torch.Tensor,
    charges: torch.Tensor,
    cell: torch.Tensor,
    nx: int = 32,
    ny: int = 32,
    nz: int = 32,
    alpha: float = 0.3,
    order: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Plain CANN-Bench golden."""
    return _core(positions, charges, cell, nx, ny, nz, alpha, order, None)


def pme_full_bspline_fft_force_oracle(
    positions: torch.Tensor,
    charges: torch.Tensor,
    cell: torch.Tensor,
    nx: int = 32,
    ny: int = 32,
    nz: int = 32,
    alpha: float = 0.3,
    order: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(positions, charges, cell, nx, ny, nz, alpha, order, None)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))
    N = int(case_cfg["N"])
    nx = int(case_cfg.get("nx", 32))
    ny = int(case_cfg.get("ny", 32))
    nz = int(case_cfg.get("nz", 32))
    alpha = float(case_cfg.get("alpha", 0.3))
    order = int(case_cfg.get("order", 4))
    box_len = float(case_cfg.get("box_len", 20.0))
    triclinic = bool(case_cfg.get("triclinic", False))
    vr = case_cfg.get("value_range")

    cell = torch.diag(torch.tensor([box_len, box_len * (ny / nx), box_len * (nz / nx)], dtype=torch.float64))
    if triclinic:
        cell[1, 0] = 0.15 * box_len
        cell[2, 0] = -0.1 * box_len
        cell[2, 1] = 0.12 * box_len

    # Sample fractional positions inside box and map to Cartesian
    frac_pos = torch.rand((N, 3), generator=g, dtype=torch.float64)
    positions = torch.matmul(frac_pos, cell)

    if vr is not None:
        lo, hi = float(vr[0]), float(vr[1])
        charges = torch.rand((N,), generator=g, dtype=torch.float64) * (hi - lo) + lo
        # Maintain charge neutrality when range spans negative and positive
        if lo < 0.0 < hi and N > 1:
            charges = charges - charges.mean()
    else:
        charges = torch.randn((N,), generator=g, dtype=torch.float64)
        if N > 1:
            charges = charges - charges.mean()

    return {
        "positions": positions.to(device=device, dtype=dtype).contiguous(),
        "charges": charges.to(device=device, dtype=dtype).contiguous(),
        "cell": cell.to(device=device, dtype=dtype).contiguous(),
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "alpha": alpha,
        "order": order,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    energy, forces = _core(
        inputs["positions"],
        inputs["charges"],
        inputs["cell"],
        int(inputs.get("nx", 32)),
        int(inputs.get("ny", 32)),
        int(inputs.get("nz", 32)),
        float(inputs.get("alpha", 0.3)),
        int(inputs.get("order", 4)),
        compute_dtype,
    )
    return {"energy": energy, "forces": forces}


def _direct_ewald_reciprocal_energy_fp64(
    pos: torch.Tensor,
    q: torch.Tensor,
    cell: torch.Tensor,
    alpha: float,
    k_max: int = 8,
) -> float:
    """Direct O(N * K^3) analytical Ewald reciprocal-space energy for physical validation."""
    cell_inv = torch.linalg.inv(cell)
    vol = float(torch.abs(torch.linalg.det(cell)).item())
    rng = torch.arange(-k_max, k_max + 1, dtype=torch.float64)
    gx, gy, gz = torch.meshgrid(rng, rng, rng, indexing="ij")
    m = torch.stack((gx, gy, gz), dim=-1).reshape(-1, 3)
    nonzero = (m.abs().sum(dim=-1) > 0)
    m = m[nonzero]
    k = (2.0 * math.pi) * torch.matmul(m, cell_inv.transpose(0, 1))
    k2 = (k * k).sum(dim=-1)
    # S(k) = sum_j q_j exp(i k.r_j)
    kr = torch.matmul(k, pos.transpose(0, 1))  # [M, N]
    sr = torch.matmul(torch.cos(kr), q)
    si = torch.matmul(torch.sin(kr), q)
    s2 = sr * sr + si * si
    pref = (4.0 * math.pi / vol) * torch.exp(-k2 / (4.0 * alpha * alpha)) / k2
    return float((0.5 * (pref * s2).sum()).item())


def self_test() -> None:
    # 1. Exact analytical force == -dE/dr via both central finite differences and autograd on triclinic box
    for order in (4, 6):
        inp = get_inputs(
            {"N": 12, "nx": 16, "ny": 18, "nz": 16, "alpha": 0.35, "order": order, "box_len": 10.0, "triclinic": True, "seed": 7 + order},
            dtype=torch.float64,
        )
        pos, q, cell = inp["positions"], inp["charges"], inp["cell"]
        energy, forces = pme_full_bspline_fft_force_oracle(pos, q, cell, nx=16, ny=18, nz=16, alpha=0.35, order=order)

        # Autograd check: -dE/dpos == forces
        pos_ag = pos.clone().requires_grad_(True)
        e_ag, _ = pme_full_bspline_fft_force_oracle(pos_ag, q, cell, nx=16, ny=18, nz=16, alpha=0.35, order=order)
        (grad_pos,) = torch.autograd.grad(e_ag, pos_ag)
        assert (forces + grad_pos).abs().max().item() < 1e-12, f"Autograd force mismatch order={order}"

        # Finite-difference check on first 4 atoms
        eps = 1e-6
        fd_forces = torch.zeros((4, 3), dtype=torch.float64)
        for i in range(4):
            for c in range(3):
                p_plus = pos.clone()
                p_minus = pos.clone()
                p_plus[i, c] += eps
                p_minus[i, c] -= eps
                e_p, _ = pme_full_bspline_fft_force_oracle(p_plus, q, cell, nx=16, ny=18, nz=16, alpha=0.35, order=order)
                e_m, _ = pme_full_bspline_fft_force_oracle(p_minus, q, cell, nx=16, ny=18, nz=16, alpha=0.35, order=order)
                fd_forces[i, c] = -(e_p.item() - e_m.item()) / (2.0 * eps)
        assert (forces[:4] - fd_forces).abs().max().item() < 1e-8, f"FD force mismatch order={order}"

    # 2. Physical comparison against direct O(N * K^3) analytical Ewald reciprocal energy
    inp_phys = get_inputs(
        {"N": 16, "nx": 32, "ny": 32, "nz": 32, "alpha": 0.28, "order": 6, "box_len": 12.0, "triclinic": False, "seed": 55},
        dtype=torch.float64,
    )
    e_pme, f_pme = pme_full_bspline_fft_force_oracle(
        inp_phys["positions"], inp_phys["charges"], inp_phys["cell"], nx=32, ny=32, nz=32, alpha=0.28, order=6
    )
    e_direct = _direct_ewald_reciprocal_energy_fp64(
        inp_phys["positions"], inp_phys["charges"], inp_phys["cell"], alpha=0.28, k_max=10
    )
    rel_err = abs(e_pme.item() - e_direct) / max(abs(e_direct), 1e-12)
    assert rel_err < 1e-5, f"Direct Ewald energy mismatch: pme={e_pme.item()}, direct={e_direct}, rel={rel_err}"
    # Newton's 3rd law (net reciprocal force ~ 0 on fine mesh)
    assert f_pme.sum(dim=0).abs().max().item() < 1e-5, f"Net force too large: {f_pme.sum(dim=0)}"

    # 3. Autograd gradcheck on (positions, charges)
    inp_gc = get_inputs(
        {"N": 4, "nx": 8, "ny": 8, "nz": 8, "alpha": 0.35, "order": 4, "box_len": 8.0, "seed": 19},
        dtype=torch.float64,
    )
    pg = inp_gc["positions"].clone().requires_grad_(True)
    qg = inp_gc["charges"].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda a, b: pme_full_bspline_fft_force_oracle(a, b, inp_gc["cell"], nx=8, ny=8, nz=8, alpha=0.35, order=4),
        (pg, qg),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M1-L5-01 pme_full_bspline_fft_force self_test")


if __name__ == "__main__":
    self_test()
