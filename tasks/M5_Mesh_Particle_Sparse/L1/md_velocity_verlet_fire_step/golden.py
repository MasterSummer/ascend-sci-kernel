"""Golden reference for M5-L1-02: md_velocity_verlet_fire_step.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`md_velocity_verlet_fire_step` / `md_velocity_verlet_fire_step_oracle`)
and ASK standalone runner (`get_inputs` / `golden_forward` / `self_test`).
"""

from __future__ import annotations

from typing import Any

import torch


def _wrap_periodic(pos: torch.Tensor, box_len: float) -> torch.Tensor:
    if box_len > 0.0:
        L = float(box_len)
        return pos - L * torch.floor(pos / L)
    return pos


def _core(
    pos: torch.Tensor,
    vel: torch.Tensor,
    forces: torch.Tensor,
    inv_mass: torch.Tensor,
    dt: float,
    alpha: float,
    mode: str,
    box_len: float,
    compute_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_dtype = pos.dtype
    if compute_dtype is not None:
        pos = pos.to(compute_dtype)
        vel = vel.to(compute_dtype)
        forces = forces.to(compute_dtype)
        inv_mass = inv_mass.to(compute_dtype)

    dt_f = float(dt)
    acc = forces * inv_mass.unsqueeze(-1)

    if mode == "verlet":
        vel_new = vel + (0.5 * dt_f) * acc
        pos_new = _wrap_periodic(pos + dt_f * vel_new, box_len)
    elif mode == "verlet_kick":
        vel_new = vel + (0.5 * dt_f) * acc
        pos_new = pos.clone()
    elif mode == "fire":
        a = float(alpha)
        power = (forces * vel).sum()
        if power.item() > 0.0:
            v_norm = torch.sqrt((vel * vel).sum())
            f_norm = torch.sqrt((forces * forces).sum())
            v_mix = (1.0 - a) * vel + (a * v_norm / (f_norm + 1e-12)) * forces
            vel_new = v_mix + dt_f * acc
            pos_new = _wrap_periodic(pos + dt_f * vel_new, box_len)
        else:
            dt_dec = 0.5 * dt_f
            vel_new = dt_dec * acc
            pos_new = _wrap_periodic(pos + dt_dec * vel_new, box_len)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    return pos_new.to(out_dtype).contiguous(), vel_new.to(out_dtype).contiguous()


def md_velocity_verlet_fire_step(
    pos: torch.Tensor,
    vel: torch.Tensor,
    forces: torch.Tensor,
    inv_mass: torch.Tensor,
    dt: float = 0.002,
    alpha: float = 0.1,
    mode: str = "verlet",
    box_len: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Plain CANN-Bench golden."""
    return _core(pos, vel, forces, inv_mass, dt, alpha, mode, box_len, None)


def md_velocity_verlet_fire_step_oracle(
    pos: torch.Tensor,
    vel: torch.Tensor,
    forces: torch.Tensor,
    inv_mass: torch.Tensor,
    dt: float = 0.002,
    alpha: float = 0.1,
    mode: str = "verlet",
    box_len: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(pos, vel, forces, inv_mass, dt, alpha, mode, box_len, None)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))

    N = int(case_cfg["N"])
    dt = float(case_cfg.get("dt", 0.002))
    alpha = float(case_cfg.get("alpha", 0.1))
    mode = str(case_cfg.get("mode", "verlet"))
    box_len = float(case_cfg.get("box_len", 0.0))
    fire_neg_power = bool(case_cfg.get("fire_neg_power", False))
    vr = case_cfg.get("value_range", [-1.0, 1.0])
    lo, hi = float(vr[0]), float(vr[1])

    if box_len > 0.0:
        # Keep interior positions cleanly inside [0.15*L, 0.85*L] so small steps don't straddle 0/L in FP32 vs FP64
        pos = (0.15 + 0.70 * torch.rand((N, 3), generator=g, dtype=torch.float64)) * box_len
    else:
        pos = torch.rand((N, 3), generator=g, dtype=torch.float64) * (hi - lo) + lo

    vel = torch.rand((N, 3), generator=g, dtype=torch.float64) * (hi - lo) + lo
    forces = torch.rand((N, 3), generator=g, dtype=torch.float64) * (hi - lo) + lo

    if mode == "fire" and not (lo == 0.0 and hi == 0.0):
        # Bias velocity along/against forces so power sign P = F.v is unambiguous in FP32 vs FP64
        sign = -1.0 if fire_neg_power else 1.0
        vel = 0.4 * vel + sign * 0.6 * forces

    inv_mass = 0.05 + 0.95 * torch.rand((N,), generator=g, dtype=torch.float64)

    return {
        "pos": pos.to(device=device, dtype=dtype),
        "vel": vel.to(device=device, dtype=dtype),
        "forces": forces.to(device=device, dtype=dtype),
        "inv_mass": inv_mass.to(device=device, dtype=dtype),
        "dt": dt,
        "alpha": alpha,
        "mode": mode,
        "box_len": box_len,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    pos_new, vel_new = _core(
        inputs["pos"],
        inputs["vel"],
        inputs["forces"],
        inputs["inv_mass"],
        float(inputs.get("dt", 0.002)),
        float(inputs.get("alpha", 0.1)),
        str(inputs.get("mode", "verlet")),
        float(inputs.get("box_len", 0.0)),
        compute_dtype,
    )
    return {"pos_new": pos_new, "vel_new": vel_new}


def self_test() -> None:
    # 1. Symplectic energy conservation & time reversibility for Velocity Verlet on 3D harmonic oscillator
    g = torch.Generator(device="cpu").manual_seed(17)
    N = 32
    pos0 = torch.randn((N, 3), generator=g, dtype=torch.float64)
    vel0 = torch.randn((N, 3), generator=g, dtype=torch.float64)
    mass = 0.5 + torch.rand((N,), generator=g, dtype=torch.float64) * 2.0
    inv_mass = 1.0 / mass
    k_spring = 2.0
    dt = 0.01

    def total_energy(r: torch.Tensor, v: torch.Tensor) -> float:
        ke = 0.5 * (mass.unsqueeze(-1) * v * v).sum().item()
        pe = 0.5 * k_spring * (r * r).sum().item()
        return ke + pe

    e0 = total_energy(pos0, vel0)
    r, v = pos0.clone(), vel0.clone()
    n_steps = 200
    max_rel_drift = 0.0
    for _ in range(n_steps):
        f = -k_spring * r
        r, v = md_velocity_verlet_fire_step_oracle(r, v, f, inv_mass, dt=dt, mode="verlet")
        f_next = -k_spring * r
        r, v = md_velocity_verlet_fire_step_oracle(r, v, f_next, inv_mass, dt=dt, mode="verlet_kick")
        rel_drift = abs(total_energy(r, v) - e0) / e0
        max_rel_drift = max(max_rel_drift, rel_drift)
    assert max_rel_drift < 5e-4, f"Symplectic energy drift too large: {max_rel_drift}"

    # Reverse velocities and integrate backwards: must recover (pos0, -vel0) to machine precision
    v = -v
    for _ in range(n_steps):
        f = -k_spring * r
        r, v = md_velocity_verlet_fire_step_oracle(r, v, f, inv_mass, dt=dt, mode="verlet")
        f_next = -k_spring * r
        r, v = md_velocity_verlet_fire_step_oracle(r, v, f_next, inv_mass, dt=dt, mode="verlet_kick")
    assert (r - pos0).abs().max().item() < 1e-11, "Velocity Verlet not time-reversible in position"
    assert (v + vel0).abs().max().item() < 1e-11, "Velocity Verlet not time-reversible in velocity"

    # 2. FIRE minimization converges to minimum of anisotropic quadratic potential
    k_vec = torch.tensor([1.0, 3.0, 7.0], dtype=torch.float64)
    r_f = pos0.clone()
    v_f = torch.zeros_like(vel0)
    e_init = 0.5 * (k_vec * r_f * r_f).sum().item()
    for _ in range(150):
        f_f = -k_vec * r_f
        r_f, v_f = md_velocity_verlet_fire_step_oracle(
            r_f, v_f, f_f, torch.ones_like(inv_mass), dt=0.15, alpha=0.15, mode="fire"
        )
    e_final = 0.5 * (k_vec * r_f * r_f).sum().item()
    assert e_final < 1e-8 * e_init, f"FIRE failed to converge: e_init={e_init}, e_final={e_final}"

    # 3. Verify FIRE P <= 0 reset branch directly
    f_test = torch.ones((4, 3), dtype=torch.float64)
    v_opp = -2.0 * f_test
    r_res, v_res = md_velocity_verlet_fire_step_oracle(
        torch.zeros((4, 3), dtype=torch.float64),
        v_opp,
        f_test,
        torch.ones((4,), dtype=torch.float64),
        dt=0.2,
        alpha=0.1,
        mode="fire",
    )
    assert (v_res - 0.1 * f_test).abs().max().item() < 1e-14
    assert (r_res - 0.01 * f_test).abs().max().item() < 1e-14

    # 4. Periodic wrapping test
    r_p, _ = md_velocity_verlet_fire_step_oracle(
        torch.tensor([[9.8, 0.1, 5.0]], dtype=torch.float64),
        torch.tensor([[5.0, -5.0, 0.0]], dtype=torch.float64),
        torch.zeros((1, 3), dtype=torch.float64),
        torch.ones((1,), dtype=torch.float64),
        dt=0.1,
        mode="verlet",
        box_len=10.0,
    )
    expected_p = torch.tensor([[0.3, 9.6, 5.0]], dtype=torch.float64)
    assert (r_p - expected_p).abs().max().item() < 1e-12
    print("[PASS] M5-L1-02 md_velocity_verlet_fire_step self_test")


if __name__ == "__main__":
    self_test()
