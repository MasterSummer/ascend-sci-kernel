"""Golden reference for M5-L2-01: bonded_angle_dihedral_force.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`bonded_angle_dihedral_force` / `bonded_angle_dihedral_force_oracle`)
and ASK standalone runner (`get_inputs` / `golden_forward` / `self_test`).
"""

from __future__ import annotations

import math
from typing import Any

import torch


def _core(
    pos: torch.Tensor,
    bond_idx: torch.Tensor,
    bond_params: torch.Tensor,
    angle_idx: torch.Tensor,
    angle_params: torch.Tensor,
    dihedral_idx: torch.Tensor,
    dihedral_params: torch.Tensor,
    compute_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_dtype = pos.dtype
    if compute_dtype is not None:
        pos = pos.to(compute_dtype)
        bond_params = bond_params.to(compute_dtype)
        angle_params = angle_params.to(compute_dtype)
        dihedral_params = dihedral_params.to(compute_dtype)

    N = pos.shape[0]
    device = pos.device
    dt = pos.dtype
    forces = torch.zeros((N, 3), device=device, dtype=dt)
    eps_safe = 1e-12 if dt == torch.float64 else 1e-7

    # 1. 2-body harmonic bonds
    if bond_idx.shape[0] > 0:
        bi = bond_idx[:, 0].to(torch.long)
        bj = bond_idx[:, 1].to(torch.long)
        kb = bond_params[:, 0]
        r0 = bond_params[:, 1]
        rij = pos[bi] - pos[bj]
        r = torch.sqrt((rij * rij).sum(dim=-1).clamp(min=eps_safe * eps_safe))
        dr = r - r0
        e_bond = (0.5 * kb * dr * dr).sum()
        fi = -(kb * dr / r).unsqueeze(-1) * rij
        forces = forces.index_add(0, bi, fi)
        forces = forces.index_add(0, bj, -fi)
    else:
        e_bond = torch.zeros((), device=device, dtype=dt)

    # 2. 3-body harmonic valence angles (i - j - k)
    if angle_idx.shape[0] > 0:
        ai = angle_idx[:, 0].to(torch.long)
        aj = angle_idx[:, 1].to(torch.long)
        ak = angle_idx[:, 2].to(torch.long)
        kt = angle_params[:, 0]
        theta0 = angle_params[:, 1]

        u = pos[ai] - pos[aj]
        v = pos[ak] - pos[aj]
        u_len = torch.sqrt((u * u).sum(dim=-1).clamp(min=eps_safe * eps_safe))
        v_len = torch.sqrt((v * v).sum(dim=-1).clamp(min=eps_safe * eps_safe))
        u_hat = u / u_len.unsqueeze(-1)
        v_hat = v / v_len.unsqueeze(-1)

        cos_t = (u_hat * v_hat).sum(dim=-1).clamp(min=-1.0 + 1e-6, max=1.0 - 1e-6)
        sin_t = torch.sqrt((1.0 - cos_t * cos_t).clamp(min=eps_safe * eps_safe))
        theta = torch.acos(cos_t)
        dtheta = theta - theta0
        e_angle = (0.5 * kt * dtheta * dtheta).sum()

        pref = kt * dtheta / sin_t
        fi_a = (pref / u_len).unsqueeze(-1) * (v_hat - cos_t.unsqueeze(-1) * u_hat)
        fk_a = (pref / v_len).unsqueeze(-1) * (u_hat - cos_t.unsqueeze(-1) * v_hat)
        fj_a = -(fi_a + fk_a)

        forces = forces.index_add(0, ai, fi_a)
        forces = forces.index_add(0, aj, fj_a)
        forces = forces.index_add(0, ak, fk_a)
    else:
        e_angle = torch.zeros((), device=device, dtype=dt)

    # 3. 4-body periodic proper dihedrals (i - j - k - l), Blondel-Karplus formulation
    if dihedral_idx.shape[0] > 0:
        di = dihedral_idx[:, 0].to(torch.long)
        dj = dihedral_idx[:, 1].to(torch.long)
        dk = dihedral_idx[:, 2].to(torch.long)
        dl = dihedral_idx[:, 3].to(torch.long)
        kp = dihedral_params[:, 0]
        n_per = dihedral_params[:, 1]
        delta = dihedral_params[:, 2]

        b1 = pos[dj] - pos[di]
        b2 = pos[dk] - pos[dj]
        b3 = pos[dl] - pos[dk]

        m = torch.linalg.cross(b1, b2, dim=-1)
        n = torch.linalg.cross(b2, b3, dim=-1)
        b2_sq = (b2 * b2).sum(dim=-1).clamp(min=eps_safe * eps_safe)
        b2_len = torch.sqrt(b2_sq)
        m_sq = (m * m).sum(dim=-1).clamp(min=eps_safe * eps_safe)
        n_sq = (n * n).sum(dim=-1).clamp(min=eps_safe * eps_safe)

        y = b2_len * (b1 * n).sum(dim=-1)
        x = (m * n).sum(dim=-1)
        phi = torch.atan2(y, x)

        arg = n_per * phi - delta
        e_dih = (kp * (1.0 + torch.cos(arg))).sum()
        dE_dphi = -kp * n_per * torch.sin(arg)

        g_i = -(b2_len / m_sq).unsqueeze(-1) * m
        g_l = (b2_len / n_sq).unsqueeze(-1) * n
        b1_dot_b2 = (b1 * b2).sum(dim=-1) / b2_sq
        b3_dot_b2 = (b3 * b2).sum(dim=-1) / b2_sq
        g_k = b1_dot_b2.unsqueeze(-1) * g_i - (1.0 + b3_dot_b2).unsqueeze(-1) * g_l
        g_j = -(g_i + g_k + g_l)

        scale = (-dE_dphi).unsqueeze(-1)
        forces = forces.index_add(0, di, scale * g_i)
        forces = forces.index_add(0, dj, scale * g_j)
        forces = forces.index_add(0, dk, scale * g_k)
        forces = forces.index_add(0, dl, scale * g_l)
    else:
        e_dih = torch.zeros((), device=device, dtype=dt)

    energy = torch.stack((e_bond, e_angle, e_dih))
    return forces.to(out_dtype).contiguous(), energy.to(out_dtype).contiguous()


def bonded_angle_dihedral_force(
    pos: torch.Tensor,
    bond_idx: torch.Tensor,
    bond_params: torch.Tensor,
    angle_idx: torch.Tensor,
    angle_params: torch.Tensor,
    dihedral_idx: torch.Tensor,
    dihedral_params: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Plain CANN-Bench golden."""
    return _core(
        pos, bond_idx, bond_params, angle_idx, angle_params, dihedral_idx, dihedral_params, None
    )


def bonded_angle_dihedral_force_oracle(
    pos: torch.Tensor,
    bond_idx: torch.Tensor,
    bond_params: torch.Tensor,
    angle_idx: torch.Tensor,
    angle_params: torch.Tensor,
    dihedral_idx: torch.Tensor,
    dihedral_params: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(
        pos, bond_idx, bond_params, angle_idx, angle_params, dihedral_idx, dihedral_params, None
    )


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))

    N = int(case_cfg["N"])
    N_b = int(case_cfg["N_b"])
    N_a = int(case_cfg["N_a"])
    N_d = int(case_cfg["N_d"])
    vr = case_cfg.get("value_range", [0.5, 5.0])
    lo, hi = float(vr[0]), float(vr[1])

    # Generate realistic 3D helical polymer coordinates with well-defined bond lengths (~1.5),
    # valence angles (~110 deg, far from 0/180 singularity), and smooth dihedrals.
    idx_f = torch.arange(N, dtype=torch.float64)
    radius = 1.6
    omega = 1.15
    pitch = 0.95
    x = radius * torch.cos(omega * idx_f)
    y = radius * torch.sin(omega * idx_f)
    z = pitch * idx_f
    jitter = (torch.rand((N, 3), generator=g, dtype=torch.float64) - 0.5) * 0.16
    pos = torch.stack((x, y, z), dim=-1) + jitter

    def _sample_k(count: int) -> torch.Tensor:
        if lo == 0.0 and hi == 0.0:
            return torch.zeros((count,), dtype=torch.float64)
        k_lo = max(abs(lo), 0.05) if hi > 0 else 0.05
        k_hi = max(abs(hi), k_lo + 0.1)
        return torch.rand((count,), generator=g, dtype=torch.float64) * (k_hi - k_lo) + k_lo

    # Bond indices along polymer backbone (and wrap/stride if N_b > N-1)
    if N_b > 0:
        max_b = max(1, N - 1)
        b_start = torch.arange(N_b, dtype=torch.long) % max_b
        bond_idx = torch.stack((b_start, b_start + 1), dim=-1)
        kb = _sample_k(N_b)
        r0 = 1.45 + 0.35 * torch.rand((N_b,), generator=g, dtype=torch.float64)
        bond_params = torch.stack((kb, r0), dim=-1)
    else:
        bond_idx = torch.zeros((0, 2), dtype=torch.long)
        bond_params = torch.zeros((0, 2), dtype=torch.float64)

    # Angle indices along polymer backbone
    if N_a > 0:
        max_a = max(1, N - 2)
        a_start = torch.arange(N_a, dtype=torch.long) % max_a
        angle_idx = torch.stack((a_start, a_start + 1, a_start + 2), dim=-1)
        kt = _sample_k(N_a)
        theta0 = 1.65 + 0.55 * torch.rand((N_a,), generator=g, dtype=torch.float64)
        angle_params = torch.stack((kt, theta0), dim=-1)
    else:
        angle_idx = torch.zeros((0, 3), dtype=torch.long)
        angle_params = torch.zeros((0, 2), dtype=torch.float64)

    # Dihedral indices along polymer backbone
    if N_d > 0:
        max_d = max(1, N - 3)
        d_start = torch.arange(N_d, dtype=torch.long) % max_d
        dihedral_idx = torch.stack((d_start, d_start + 1, d_start + 2, d_start + 3), dim=-1)
        kp = _sample_k(N_d) * 0.4
        n_per = torch.randint(1, 5, (N_d,), generator=g, dtype=torch.int64).to(torch.float64)
        delta = torch.rand((N_d,), generator=g, dtype=torch.float64) * (2.0 * math.pi) - math.pi
        dihedral_params = torch.stack((kp, n_per, delta), dim=-1)
    else:
        dihedral_idx = torch.zeros((0, 4), dtype=torch.long)
        dihedral_params = torch.zeros((0, 3), dtype=torch.float64)

    return {
        "pos": pos.to(device=device, dtype=dtype),
        "bond_idx": bond_idx.to(device=device, dtype=torch.int32),
        "bond_params": bond_params.to(device=device, dtype=dtype),
        "angle_idx": angle_idx.to(device=device, dtype=torch.int32),
        "angle_params": angle_params.to(device=device, dtype=dtype),
        "dihedral_idx": dihedral_idx.to(device=device, dtype=torch.int32),
        "dihedral_params": dihedral_params.to(device=device, dtype=dtype),
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    forces, energy = _core(
        inputs["pos"],
        inputs["bond_idx"],
        inputs["bond_params"],
        inputs["angle_idx"],
        inputs["angle_params"],
        inputs["dihedral_idx"],
        inputs["dihedral_params"],
        compute_dtype,
    )
    return {"forces": forces, "energy": energy}


def self_test() -> None:
    # Test bond-only, angle-only, dihedral-only, and full combined systems
    configs = [
        {"N": 12, "N_b": 11, "N_a": 0, "N_d": 0, "seed": 11},
        {"N": 12, "N_b": 0, "N_a": 10, "N_d": 0, "seed": 12},
        {"N": 12, "N_b": 0, "N_a": 0, "N_d": 9, "seed": 13},
        {"N": 16, "N_b": 15, "N_a": 14, "N_d": 13, "seed": 14},
    ]
    for cfg in configs:
        inp = get_inputs(cfg, device="cpu", dtype=torch.float64)
        pos = inp["pos"].clone().requires_grad_(True)
        forces, energy = bonded_angle_dihedral_force_oracle(
            pos,
            inp["bond_idx"],
            inp["bond_params"],
            inp["angle_idx"],
            inp["angle_params"],
            inp["dihedral_idx"],
            inp["dihedral_params"],
        )

        # 1. Newton's 3rd Law (net force = 0) & rotational invariance (net torque = 0)
        net_f = forces.sum(dim=0).abs().max().item()
        net_tau = torch.linalg.cross(pos.detach(), forces.detach(), dim=-1).sum(dim=0).abs().max().item()
        assert net_f < 1e-12, f"Newton's 3rd law failed for {cfg}: net_f={net_f}"
        assert net_tau < 1e-11, f"Net torque non-zero for {cfg}: net_tau={net_tau}"

        # 2. Analytical force matches -grad_pos(E_total) via autograd
        (grad_pos,) = torch.autograd.grad(energy.sum(), pos)
        ag_err = (forces + grad_pos).abs().max().item()
        assert ag_err < 1e-12, f"Autograd conservative force mismatch for {cfg}: err={ag_err}"

        # 3. Analytical force matches central finite differences of total energy
        eps_fd = 1e-6
        pos_base = inp["pos"].detach().clone()
        fd_forces = torch.zeros_like(pos_base)
        for i in range(pos_base.shape[0]):
            for d in range(3):
                p_plus = pos_base.clone()
                p_minus = pos_base.clone()
                p_plus[i, d] += eps_fd
                p_minus[i, d] -= eps_fd
                _, e_p = bonded_angle_dihedral_force_oracle(
                    p_plus, inp["bond_idx"], inp["bond_params"],
                    inp["angle_idx"], inp["angle_params"],
                    inp["dihedral_idx"], inp["dihedral_params"],
                )
                _, e_m = bonded_angle_dihedral_force_oracle(
                    p_minus, inp["bond_idx"], inp["bond_params"],
                    inp["angle_idx"], inp["angle_params"],
                    inp["dihedral_idx"], inp["dihedral_params"],
                )
                fd_forces[i, d] = -(e_p.sum() - e_m.sum()) / (2.0 * eps_fd)
        fd_err = (forces.detach() - fd_forces).abs().max().item()
        assert fd_err < 1e-7, f"Finite-diff force mismatch for {cfg}: err={fd_err}"

    # 4. Gradcheck on compact 6-atom polymer
    inp_gc = get_inputs({"N": 6, "N_b": 5, "N_a": 4, "N_d": 3, "seed": 21}, dtype=torch.float64)
    p_gc = inp_gc["pos"].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda p: bonded_angle_dihedral_force_oracle(
            p, inp_gc["bond_idx"], inp_gc["bond_params"],
            inp_gc["angle_idx"], inp_gc["angle_params"],
            inp_gc["dihedral_idx"], inp_gc["dihedral_params"],
        ),
        (p_gc,),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M5-L2-01 bonded_angle_dihedral_force self_test")


if __name__ == "__main__":
    self_test()
