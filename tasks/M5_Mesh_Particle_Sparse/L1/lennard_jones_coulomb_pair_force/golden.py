"""Golden reference for M5-L1-01: lennard_jones_coulomb_pair_force.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`lennard_jones_coulomb_pair_force` / `lennard_jones_coulomb_pair_force_oracle`)
and ASK standalone runner (`get_inputs` / `golden_forward` / `self_test`).
"""

from __future__ import annotations

import math
from typing import Any

import torch


def _build_symmetric_offsets(max_m: int) -> list[tuple[int, int, int]]:
    """Return symmetric pairs (+d, -d) of non-zero 3D integer lattice offsets ordered by distance."""
    half_offsets: list[tuple[int, int, int, int]] = []
    # Radius 3 gives up to 342 offsets; keep lexicographically positive half-space
    for dx in range(-3, 4):
        for dy in range(-3, 4):
            for dz in range(-3, 4):
                if (dx, dy, dz) > (0, 0, 0):
                    d2 = dx * dx + dy * dy + dz * dz
                    half_offsets.append((d2, dx, dy, dz))
    half_offsets.sort()
    offsets: list[tuple[int, int, int]] = []
    pairs = max_m // 2
    for _, dx, dy, dz in half_offsets[:pairs]:
        offsets.append((dx, dy, dz))
        offsets.append((-dx, -dy, -dz))
    return offsets


def _core(
    pos: torch.Tensor,
    sigma: torch.Tensor,
    epsilon: torch.Tensor,
    charge: torch.Tensor,
    nbr_idx: torch.Tensor,
    r_cut: float,
    k_coulomb: float,
    box_len: float,
    compute_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_dtype = pos.dtype
    if compute_dtype is not None:
        pos = pos.to(compute_dtype)
        sigma = sigma.to(compute_dtype)
        epsilon = epsilon.to(compute_dtype)
        charge = charge.to(compute_dtype)

    N, M = nbr_idx.shape
    device = pos.device
    dt = pos.dtype
    rc = float(r_cut)
    inv_rc = 1.0 / rc
    inv_rc2 = inv_rc * inv_rc
    ke = float(k_coulomb)
    L = float(box_len)

    if N == 0 or M == 0:
        return (
            torch.zeros((N, 3), device=device, dtype=out_dtype).contiguous(),
            torch.zeros((N,), device=device, dtype=out_dtype).contiguous(),
        )

    # Chunk over atoms to keep peak memory small on large systems
    chunk_n = max(1, min(N, max(1, 262144 // max(M, 1))))
    forces_chunks: list[torch.Tensor] = []
    energy_chunks: list[torch.Tensor] = []

    for start in range(0, N, chunk_n):
        end = min(start + chunk_n, N)
        idx_chunk = nbr_idx[start:end].to(torch.long)  # [C, M]
        slot_valid = idx_chunk >= 0
        safe_idx = idx_chunk.clamp(min=0)

        pos_i = pos[start:end].unsqueeze(1)  # [C, 1, 3]
        pos_j = pos[safe_idx]  # [C, M, 3]
        dr = pos_i - pos_j
        if L > 0.0:
            dr = dr - L * torch.round(dr / L)

        r2 = (dr * dr).sum(dim=-1)  # [C, M]
        # Avoid zero distance in denominator before masking
        in_cut = slot_valid & (r2 > 0.0) & (r2 < rc * rc)
        safe_r2 = torch.where(in_cut, r2, torch.ones_like(r2))
        r = torch.sqrt(safe_r2)
        inv_r = 1.0 / r
        inv_r2 = inv_r * inv_r

        sig_i = sigma[start:end].unsqueeze(1)
        sig_j = sigma[safe_idx]
        sig_ij = 0.5 * (sig_i + sig_j)

        eps_i = epsilon[start:end].unsqueeze(1)
        eps_j = epsilon[safe_idx]
        eps_ij = torch.sqrt((eps_i * eps_j).clamp(min=0.0))

        # Shifted-force Lennard-Jones 12-6
        sr = sig_ij * inv_r
        sr2 = sr * sr
        sr6 = sr2 * sr2 * sr2
        sr12 = sr6 * sr6
        u_lj = 4.0 * eps_ij * (sr12 - sr6)
        du_lj = -24.0 * eps_ij * inv_r * (2.0 * sr12 - sr6)

        src = sig_ij * inv_rc
        src2 = src * src
        src6 = src2 * src2 * src2
        src12 = src6 * src6
        u_lj_rc = 4.0 * eps_ij * (src12 - src6)
        du_lj_rc = -24.0 * eps_ij * inv_rc * (2.0 * src12 - src6)

        u_lj_sf = u_lj - u_lj_rc - (r - rc) * du_lj_rc
        du_lj_sf = du_lj - du_lj_rc

        # Shifted-force Coulomb
        q_i = charge[start:end].unsqueeze(1)
        q_j = charge[safe_idx]
        qq = ke * q_i * q_j
        u_c_sf = qq * (inv_r - inv_rc + (r - rc) * inv_rc2)
        du_c_sf = qq * (-inv_r2 + inv_rc2)

        mask_f = in_cut.to(dt)
        pair_u = (u_lj_sf + u_c_sf) * mask_f
        # Force factor: -(du/dr) / r
        f_over_r = -(du_lj_sf + du_c_sf) * inv_r * mask_f

        e_chunk = 0.5 * pair_u.sum(dim=-1)
        f_chunk = (f_over_r.unsqueeze(-1) * dr).sum(dim=1)
        forces_chunks.append(f_chunk)
        energy_chunks.append(e_chunk)

    forces = torch.cat(forces_chunks, dim=0)
    energy = torch.cat(energy_chunks, dim=0)
    return forces.to(out_dtype).contiguous(), energy.to(out_dtype).contiguous()


def lennard_jones_coulomb_pair_force(
    pos: torch.Tensor,
    sigma: torch.Tensor,
    epsilon: torch.Tensor,
    charge: torch.Tensor,
    nbr_idx: torch.Tensor,
    r_cut: float = 2.5,
    k_coulomb: float = 1.0,
    box_len: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Plain CANN-Bench golden."""
    return _core(pos, sigma, epsilon, charge, nbr_idx, r_cut, k_coulomb, box_len, None)


def lennard_jones_coulomb_pair_force_oracle(
    pos: torch.Tensor,
    sigma: torch.Tensor,
    epsilon: torch.Tensor,
    charge: torch.Tensor,
    nbr_idx: torch.Tensor,
    r_cut: float = 2.5,
    k_coulomb: float = 1.0,
    box_len: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(pos, sigma, epsilon, charge, nbr_idx, r_cut, k_coulomb, box_len, None)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))

    N = int(case_cfg["N"])
    M = int(case_cfg["M"])
    r_cut = float(case_cfg.get("r_cut", 2.5))
    k_coulomb = float(case_cfg.get("k_coulomb", 1.0))
    periodic = bool(case_cfg.get("periodic", False))
    vr = case_cfg.get("value_range", [-1.0, 1.0])
    lo, hi = float(vr[0]), float(vr[1])

    # Place N atoms on a jittered 3D cubic lattice with spacing >= 1.25 so r_ij > 1.05 * sigma
    spacing = 1.28
    n_side = max(2, int(math.ceil(N ** (1.0 / 3.0))))
    if periodic:
        # Ensure box_len > 2 * r_cut for unambiguous minimum image convention
        min_side = int(math.ceil((2.1 * r_cut) / spacing))
        n_side = max(n_side, min_side)
        box_len = float(n_side * spacing)
    else:
        box_len = 0.0

    lin = torch.arange(N, dtype=torch.long)
    ix = lin // (n_side * n_side)
    iy = (lin // n_side) % n_side
    iz = lin % n_side
    coords = torch.stack((ix, iy, iz), dim=-1).to(torch.float64) * spacing
    jitter = (torch.rand((N, 3), generator=g, dtype=torch.float64) - 0.5) * 0.14
    pos = coords + jitter + 0.25 * spacing
    if box_len > 0.0:
        pos = pos - box_len * torch.floor(pos / box_len)

    # Build exact symmetric neighbor list of width M
    offsets = _build_symmetric_offsets(M)
    nbr_cols: list[torch.Tensor] = []
    for dx, dy, dz in offsets:
        if box_len > 0.0:
            jx = (ix + dx) % n_side
            jy = (iy + dy) % n_side
            jz = (iz + dz) % n_side
            j = (jx * n_side + jy) * n_side + jz
            valid = (j < N) & (j != lin)
        else:
            jx = ix + dx
            jy = iy + dy
            jz = iz + dz
            valid = (
                (jx >= 0)
                & (jx < n_side)
                & (jy >= 0)
                & (jy < n_side)
                & (jz >= 0)
                & (jz < n_side)
            )
            j = (jx * n_side + jy) * n_side + jz
            valid = valid & (j < N) & (j != lin)
        col = torch.where(valid, j, torch.full_like(j, -1))
        nbr_cols.append(col)
    while len(nbr_cols) < M:
        nbr_cols.append(torch.full((N,), -1, dtype=torch.long))
    nbr_idx = torch.stack(nbr_cols, dim=-1).to(device=device, dtype=torch.int32)

    sigma = 0.85 + 0.15 * torch.rand((N,), generator=g, dtype=torch.float64)
    if lo == 0.0 and hi == 0.0:
        epsilon = torch.zeros((N,), dtype=torch.float64)
        charge = torch.zeros((N,), dtype=torch.float64)
    else:
        epsilon = 0.2 + 0.8 * torch.rand((N,), generator=g, dtype=torch.float64)
        charge = torch.rand((N,), generator=g, dtype=torch.float64) * (hi - lo) + lo

    return {
        "pos": pos.to(device=device, dtype=dtype),
        "sigma": sigma.to(device=device, dtype=dtype),
        "epsilon": epsilon.to(device=device, dtype=dtype),
        "charge": charge.to(device=device, dtype=dtype),
        "nbr_idx": nbr_idx,
        "r_cut": r_cut,
        "k_coulomb": k_coulomb,
        "box_len": box_len,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    forces, energy = _core(
        inputs["pos"],
        inputs["sigma"],
        inputs["epsilon"],
        inputs["charge"],
        inputs["nbr_idx"],
        float(inputs.get("r_cut", 2.5)),
        float(inputs.get("k_coulomb", 1.0)),
        float(inputs.get("box_len", 0.0)),
        compute_dtype,
    )
    return {"forces": forces, "energy": energy}


def self_test() -> None:
    for periodic in (False, True):
        cfg = {
            "N": 27,
            "M": 26,
            "r_cut": 2.6,
            "k_coulomb": 1.35,
            "periodic": periodic,
            "value_range": [-1.2, 1.2],
            "seed": 42 if not periodic else 99,
        }
        inp = get_inputs(cfg, device="cpu", dtype=torch.float64)
        pos = inp["pos"].clone().requires_grad_(True)
        forces, energy = lennard_jones_coulomb_pair_force_oracle(
            pos,
            inp["sigma"],
            inp["epsilon"],
            inp["charge"],
            inp["nbr_idx"],
            r_cut=inp["r_cut"],
            k_coulomb=inp["k_coulomb"],
            box_len=inp["box_len"],
        )

        # 1. Newton's 3rd Law: total internal force must vanish identically
        net_force = forces.sum(dim=0).abs().max().item()
        assert net_force < 1e-12, f"Newton's 3rd law failed (periodic={periodic}): net_force={net_force}"

        # 2. Analytical forces match -grad(E_total) via autograd
        (grad_pos,) = torch.autograd.grad(energy.sum(), pos)
        ag_err = (forces + grad_pos).abs().max().item()
        assert ag_err < 1e-12, f"Autograd conservative force mismatch (periodic={periodic}): err={ag_err}"

        # 3. Analytical forces match central finite differences of total energy
        eps_fd = 1e-6
        pos_base = inp["pos"].detach().clone()
        fd_forces = torch.zeros_like(pos_base)
        for i in range(pos_base.shape[0]):
            for d in range(3):
                p_plus = pos_base.clone()
                p_minus = pos_base.clone()
                p_plus[i, d] += eps_fd
                p_minus[i, d] -= eps_fd
                _, e_plus = lennard_jones_coulomb_pair_force_oracle(
                    p_plus, inp["sigma"], inp["epsilon"], inp["charge"], inp["nbr_idx"],
                    r_cut=inp["r_cut"], k_coulomb=inp["k_coulomb"], box_len=inp["box_len"],
                )
                _, e_minus = lennard_jones_coulomb_pair_force_oracle(
                    p_minus, inp["sigma"], inp["epsilon"], inp["charge"], inp["nbr_idx"],
                    r_cut=inp["r_cut"], k_coulomb=inp["k_coulomb"], box_len=inp["box_len"],
                )
                fd_forces[i, d] = -(e_plus.sum() - e_minus.sum()) / (2.0 * eps_fd)
        fd_err = (forces.detach() - fd_forces).abs().max().item()
        assert fd_err < 1e-7, f"Finite-diff conservative force mismatch (periodic={periodic}): err={fd_err}"

        # 4. Translational invariance
        shift = torch.tensor([0.37, -0.51, 0.29], dtype=torch.float64)
        f_shift, e_shift = lennard_jones_coulomb_pair_force_oracle(
            pos_base + shift, inp["sigma"], inp["epsilon"], inp["charge"], inp["nbr_idx"],
            r_cut=inp["r_cut"], k_coulomb=inp["k_coulomb"], box_len=inp["box_len"],
        )
        assert (f_shift - forces.detach()).abs().max().item() < 1e-12
        assert (e_shift - energy.detach()).abs().max().item() < 1e-12

    # 5. Gradcheck on a compact system
    inp_gc = get_inputs({"N": 8, "M": 6, "r_cut": 2.4, "k_coulomb": 1.0, "seed": 7}, dtype=torch.float64)
    p_gc = inp_gc["pos"].clone().requires_grad_(True)
    q_gc = inp_gc["charge"].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda p, q: lennard_jones_coulomb_pair_force_oracle(
            p, inp_gc["sigma"], inp_gc["epsilon"], q, inp_gc["nbr_idx"], r_cut=2.4, k_coulomb=1.0, box_len=0.0
        ),
        (p_gc, q_gc),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M5-L1-01 lennard_jones_coulomb_pair_force self_test")


if __name__ == "__main__":
    self_test()
