"""Golden reference for M5-L3-03: lbm_d3q19_collision_streaming.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`lbm_d3q19_collision_streaming` / `lbm_d3q19_collision_streaming_oracle`)
and ASK standalone runner (`get_inputs` / `golden_forward` / `self_test`).
"""

from __future__ import annotations

import math
from typing import Any

import torch

_D3Q19_C: tuple[tuple[int, int, int], ...] = (
    (0, 0, 0),
    (1, 0, 0), (-1, 0, 0),
    (0, 1, 0), (0, -1, 0),
    (0, 0, 1), (0, 0, -1),
    (1, 1, 0), (-1, -1, 0), (1, -1, 0), (-1, 1, 0),
    (1, 0, 1), (-1, 0, -1), (1, 0, -1), (-1, 0, 1),
    (0, 1, 1), (0, -1, -1), (0, 1, -1), (0, -1, 1),
)

_D3Q19_W: tuple[float, ...] = (
    1.0 / 3.0,
    1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0,
    1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
    1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
    1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
)


def _equilibrium(rho: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Compute D3Q19 equilibrium distribution from rho [B, Nx, Ny, Nz] and u [B, 3, Nx, Ny, Nz]."""
    ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]
    u2 = ux * ux + uy * uy + uz * uz
    base = 1.0 - 1.5 * u2
    feq_list: list[torch.Tensor] = []
    for (cx, cy, cz), wq in zip(_D3Q19_C, _D3Q19_W):
        cu = cx * ux + cy * uy + cz * uz
        feq_q = (wq * rho) * (base + 3.0 * cu + 4.5 * cu * cu)
        feq_list.append(feq_q)
    return torch.stack(feq_list, dim=1)


def _core(
    f: torch.Tensor,
    omega: float,
    compute_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out_dtype = f.dtype
    fc = f.to(compute_dtype) if compute_dtype is not None else f
    assert fc.ndim == 5 and fc.shape[1] == 19, f"Expected [B, 19, Nx, Ny, Nz], got {tuple(fc.shape)}"

    dt = fc.dtype
    device = fc.device
    w_om = float(omega)
    one_m_om = 1.0 - w_om

    # Macroscopic moments: density rho and velocity u
    rho = fc.sum(dim=1)  # [B, Nx, Ny, Nz]
    cx_t = torch.tensor([c[0] for c in _D3Q19_C], device=device, dtype=dt).view(1, 19, 1, 1, 1)
    cy_t = torch.tensor([c[1] for c in _D3Q19_C], device=device, dtype=dt).view(1, 19, 1, 1, 1)
    cz_t = torch.tensor([c[2] for c in _D3Q19_C], device=device, dtype=dt).view(1, 19, 1, 1, 1)

    inv_rho = 1.0 / rho
    ux = (fc * cx_t).sum(dim=1) * inv_rho
    uy = (fc * cy_t).sum(dim=1) * inv_rho
    uz = (fc * cz_t).sum(dim=1) * inv_rho
    u = torch.stack((ux, uy, uz), dim=1)

    u2 = ux * ux + uy * uy + uz * uz
    base = 1.0 - 1.5 * u2

    # Fused BGK collision + periodic pull streaming per velocity channel
    streamed: list[torch.Tensor] = []
    for q, ((cx, cy, cz), wq) in enumerate(zip(_D3Q19_C, _D3Q19_W)):
        cu = cx * ux + cy * uy + cz * uz
        feq_q = (wq * rho) * (base + 3.0 * cu + 4.5 * cu * cu)
        f_star_q = one_m_om * fc[:, q] + w_om * feq_q
        if cx == 0 and cy == 0 and cz == 0:
            streamed.append(f_star_q)
        else:
            streamed.append(torch.roll(f_star_q, shifts=(cx, cy, cz), dims=(1, 2, 3)))

    f_next = torch.stack(streamed, dim=1)
    return (
        f_next.to(out_dtype).contiguous(),
        rho.to(out_dtype).contiguous(),
        u.to(out_dtype).contiguous(),
    )


def lbm_d3q19_collision_streaming(
    f: torch.Tensor,
    omega: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Plain CANN-Bench golden."""
    return _core(f, omega, None)


def lbm_d3q19_collision_streaming_oracle(
    f: torch.Tensor,
    omega: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(f, omega, None)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))

    B = int(case_cfg["B"])
    Nx = int(case_cfg["Nx"])
    Ny = int(case_cfg["Ny"])
    Nz = int(case_cfg["Nz"])
    omega = float(case_cfg.get("omega", 1.0))
    vr = case_cfg.get("value_range", [-0.1, 0.1])
    lo, hi = float(vr[0]), float(vr[1])

    # Physically valid low-Mach near-equilibrium LBM distribution (rho > 0, |u| <= 0.15)
    rho = 0.85 + 0.30 * torch.rand((B, Nx, Ny, Nz), generator=g, dtype=torch.float64)
    u = (torch.rand((B, 3, Nx, Ny, Nz), generator=g, dtype=torch.float64) * (hi - lo) + lo).clamp(-0.15, 0.15)
    feq = _equilibrium(rho, u)
    # Add small non-equilibrium perturbation scaled by value_range span while keeping f > 0
    span = min(abs(hi - lo), 0.2)
    pert = (torch.rand((B, 19, Nx, Ny, Nz), generator=g, dtype=torch.float64) - 0.5) * (0.04 * span)
    f = (feq + pert).clamp(min=1e-4)

    return {
        "f": f.to(device=device, dtype=dtype),
        "omega": omega,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    f_next, rho, u = _core(
        inputs["f"],
        float(inputs.get("omega", 1.0)),
        compute_dtype,
    )
    return {"f_next": f_next, "rho": rho, "u": u}


def self_test() -> None:
    # 1. Verify exact D3Q19 lattice moment identities
    w = torch.tensor(_D3Q19_W, dtype=torch.float64)
    c = torch.tensor(_D3Q19_C, dtype=torch.float64)  # [19, 3]
    assert abs(w.sum().item() - 1.0) < 1e-15
    assert (w.unsqueeze(-1) * c).sum(dim=0).abs().max().item() < 1e-15
    m2 = torch.einsum("q,qa,qb->ab", w, c, c)
    assert (m2 - (1.0 / 3.0) * torch.eye(3, dtype=torch.float64)).abs().max().item() < 1e-15

    # 2. Exact global mass & 3D momentum conservation across 1 and 10 steps
    inp = get_inputs({"B": 2, "Nx": 8, "Ny": 7, "Nz": 6, "omega": 1.35, "seed": 31}, dtype=torch.float64)
    f = inp["f"]
    f_next, rho0, u0 = lbm_d3q19_collision_streaming_oracle(f, omega=1.35)
    mass0 = rho0.sum(dim=(1, 2, 3))
    mom0 = (rho0.unsqueeze(1) * u0).sum(dim=(2, 3, 4))

    f_curr = f_next
    for _ in range(10):
        f_curr, rho_k, u_k = lbm_d3q19_collision_streaming_oracle(f_curr, omega=1.35)
        mass_k = rho_k.sum(dim=(1, 2, 3))
        mom_k = (rho_k.unsqueeze(1) * u_k).sum(dim=(2, 3, 4))
        assert (mass_k - mass0).abs().max().item() < 1e-12, "Global mass conservation violated"
        assert (mom_k - mom0).abs().max().item() < 1e-12, "Global momentum conservation violated"

    # 3. Uniform equilibrium is an exact fixed point
    rho_u = torch.full((1, 5, 5, 5), 1.13, dtype=torch.float64)
    vel_u = torch.tensor([0.04, -0.03, 0.02], dtype=torch.float64).view(1, 3, 1, 1, 1).expand(1, 3, 5, 5, 5)
    f_eq = _equilibrium(rho_u, vel_u)
    f_eq_next, rho_out, u_out = lbm_d3q19_collision_streaming_oracle(f_eq, omega=1.6)
    assert (f_eq_next - f_eq).abs().max().item() < 1e-14
    assert (rho_out - rho_u).abs().max().item() < 1e-14
    assert (u_out - vel_u).abs().max().item() < 1e-14

    # 4. Shear wave viscous decay check: u_y(x, t) = u0 * sin(k*x) * exp(-nu * k^2 * t)
    Nx = 32
    omega_v = 1.2
    nu_theory = (1.0 / 3.0) * (1.0 / omega_v - 0.5)
    k_wave = 2.0 * math.pi / Nx
    x_grid = torch.arange(Nx, dtype=torch.float64).view(1, Nx, 1, 1)
    rho_s = torch.ones((1, Nx, 4, 4), dtype=torch.float64)
    u_s = torch.zeros((1, 3, Nx, 4, 4), dtype=torch.float64)
    u0_amp = 0.01
    u_s[:, 1] = u0_amp * torch.sin(k_wave * x_grid)
    f_s = _equilibrium(rho_s, u_s)
    T_steps = 25
    for _ in range(T_steps):
        f_s, _, _ = lbm_d3q19_collision_streaming_oracle(f_s, omega=omega_v)
    _, _, u_after = lbm_d3q19_collision_streaming_oracle(f_s, omega=omega_v)
    amp_measured = u_after[0, 1, :, 0, 0].abs().max().item()
    amp_theory = u0_amp * math.exp(-nu_theory * (k_wave**2) * T_steps)
    rel_visc_err = abs(amp_measured - amp_theory) / amp_theory
    assert rel_visc_err < 0.02, f"LBM shear-wave viscosity mismatch: rel_err={rel_visc_err}"

    # 5. Gradcheck
    f_gc = get_inputs({"B": 1, "Nx": 3, "Ny": 3, "Nz": 3, "omega": 1.1, "seed": 5}, dtype=torch.float64)["f"]
    f_gc = f_gc.requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda x: lbm_d3q19_collision_streaming_oracle(x, omega=1.1),
        (f_gc,),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M5-L3-03 lbm_d3q19_collision_streaming self_test")


if __name__ == "__main__":
    self_test()
