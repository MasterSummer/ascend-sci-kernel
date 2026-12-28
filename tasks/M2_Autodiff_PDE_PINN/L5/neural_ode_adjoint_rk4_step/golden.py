"""Golden reference for M2-L5-02: neural_ode_adjoint_rk4_step (v1.0 source-grounded).

Upstream provenance:
  - Repo:   rtqichen/torchdiffeq
  - Commit: 657943acefa826ef04c025ebeb1ff5e9d60dc268
  - Files:  torchdiffeq/_impl/adjoint.py, torchdiffeq/_impl/rk_common.py
  - Symbols: OdeintAdjointMethod.backward (augmented_dynamics), rk4_step_func
  - License: MIT

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Implements genuine torchdiffeq rk4_step_func forward integration + O(1)-memory
continuous adjoint sensitivity ODE backward integration (Chen et al., NeurIPS 2018),
aligned 1:1 with torchdiffeq/_impl/rk_common.py and torchdiffeq/_impl/adjoint.py.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


def _act_and_deriv(u: torch.Tensor, activation: str) -> tuple[torch.Tensor, torch.Tensor]:
    if activation == "tanh":
        y = torch.tanh(u)
        return y, 1.0 - y * y
    if activation == "sin":
        return torch.sin(u), torch.cos(u)
    if activation == "silu":
        s = torch.sigmoid(u)
        return u * s, s * (1.0 + u * (1.0 - s))
    raise ValueError(f"Unsupported activation: {activation!r}")


def _dynamics(
    z: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    activation: str,
) -> torch.Tensor:
    u = F.linear(z, w1, b1)
    y, _ = _act_and_deriv(u, activation)
    return F.linear(y, w2, b2)


# Precomputed RK4 weight matching rtqichen/torchdiffeq/_impl/rk_common.py
_ONE_SIXTH = 1.0 / 6.0


def _augmented_dynamics(
    z: torch.Tensor,
    adj_z: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    activation: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Augmented ODE dynamics matching rtqichen/torchdiffeq/_impl/adjoint.py.

    Returns (func_eval, vjp_y, vjp_w1, vjp_b1, vjp_w2, vjp_b2) where
    vjp_* = (-adj_z)^T (df / d*), integrated backwards in time with dt_rev = -dt.
    """
    u = F.linear(z, w1, b1)         # [B, H]
    y, dy = _act_and_deriv(u, activation)
    func_eval = F.linear(y, w2, b2) # [B, D]

    # Exact analytic VJPs of f_theta(z) = y @ w2^T + b2 with upstream cotangent (-adj_z)
    neg_adj = -adj_z
    delta_y = torch.matmul(neg_adj, w2)                  # [B, H]
    delta_u = delta_y * dy                               # [B, H]
    vjp_y = torch.matmul(delta_u, w1)                    # [B, D]
    vjp_w2 = torch.matmul(neg_adj.transpose(0, 1), y)    # [D, H]
    vjp_b2 = neg_adj.sum(dim=0)                          # [D]
    vjp_w1 = torch.matmul(delta_u.transpose(0, 1), z)    # [H, D]
    vjp_b1 = delta_u.sum(dim=0)                          # [H]
    return func_eval, vjp_y, vjp_w1, vjp_b1, vjp_w2, vjp_b2


def _core(
    z0_in: torch.Tensor,
    grad_z1_in: torch.Tensor,
    w1_in: torch.Tensor,
    b1_in: torch.Tensor,
    w2_in: torch.Tensor,
    b2_in: torch.Tensor,
    dt: float,
    steps: int,
    activation: str,
    compute_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out_dtype = z0_in.dtype
    if compute_dtype is not None:
        z = z0_in.to(compute_dtype)
        a = grad_z1_in.to(compute_dtype)
        w1, b1 = w1_in.to(compute_dtype), b1_in.to(compute_dtype)
        w2, b2 = w2_in.to(compute_dtype), b2_in.to(compute_dtype)
    else:
        z = z0_in
        a = grad_z1_in
        w1, b1, w2, b2 = w1_in, b1_in, w2_in, b2_in

    h = float(dt)
    half_h = h * 0.5
    n_steps = int(steps)

    # 1. Forward RK4 integration matching torchdiffeq/_impl/rk_common.py:rk4_step_func
    for _ in range(n_steps):
        k1 = _dynamics(z, w1, b1, w2, b2, activation)
        k2 = _dynamics(z + half_h * k1, w1, b1, w2, b2, activation)
        k3 = _dynamics(z + half_h * k2, w1, b1, w2, b2, activation)
        k4 = _dynamics(z + h * k3, w1, b1, w2, b2, activation)
        z = z + (k1 + 2.0 * (k2 + k3) + k4) * h * _ONE_SIXTH
    z1 = z

    # 2. Continuous adjoint backward RK4 integration matching torchdiffeq/_impl/adjoint.py
    #    Steps backwards in time with dt_rev = -h from (z1, grad_z1, 0, ...)
    neg_h = -h
    half_neg_h = neg_h * 0.5
    z_rev = z1
    a_rev = a
    g_w1 = torch.zeros_like(w1)
    g_b1 = torch.zeros_like(b1)
    g_w2 = torch.zeros_like(w2)
    g_b2 = torch.zeros_like(b2)

    for _ in range(n_steps):
        kz1, ka1, kw1_1, kb1_1, kw2_1, kb2_1 = _augmented_dynamics(z_rev, a_rev, w1, b1, w2, b2, activation)
        kz2, ka2, kw1_2, kb1_2, kw2_2, kb2_2 = _augmented_dynamics(
            z_rev + half_neg_h * kz1, a_rev + half_neg_h * ka1, w1, b1, w2, b2, activation
        )
        kz3, ka3, kw1_3, kb1_3, kw2_3, kb2_3 = _augmented_dynamics(
            z_rev + half_neg_h * kz2, a_rev + half_neg_h * ka2, w1, b1, w2, b2, activation
        )
        kz4, ka4, kw1_4, kb1_4, kw2_4, kb2_4 = _augmented_dynamics(
            z_rev + neg_h * kz3, a_rev + neg_h * ka3, w1, b1, w2, b2, activation
        )

        z_rev = z_rev + (kz1 + 2.0 * (kz2 + kz3) + kz4) * neg_h * _ONE_SIXTH
        a_rev = a_rev + (ka1 + 2.0 * (ka2 + ka3) + ka4) * neg_h * _ONE_SIXTH
        g_w1 = g_w1 + (kw1_1 + 2.0 * (kw1_2 + kw1_3) + kw1_4) * neg_h * _ONE_SIXTH
        g_b1 = g_b1 + (kb1_1 + 2.0 * (kb1_2 + kb1_3) + kb1_4) * neg_h * _ONE_SIXTH
        g_w2 = g_w2 + (kw2_1 + 2.0 * (kw2_2 + kw2_3) + kw2_4) * neg_h * _ONE_SIXTH
        g_b2 = g_b2 + (kb2_1 + 2.0 * (kb2_2 + kb2_3) + kb2_4) * neg_h * _ONE_SIXTH

    return (
        z1.to(out_dtype).contiguous(),
        a_rev.to(out_dtype).contiguous(),
        g_w1.to(out_dtype).contiguous(),
        g_b1.to(out_dtype).contiguous(),
        g_w2.to(out_dtype).contiguous(),
        g_b2.to(out_dtype).contiguous(),
    )


def neural_ode_adjoint_rk4_step(
    z0: torch.Tensor,
    grad_z1: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    dt: float = 0.05,
    steps: int = 10,
    activation: str = "tanh",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Plain CANN-Bench golden."""
    return _core(z0, grad_z1, w1, b1, w2, b2, dt, steps, activation, None)


def neural_ode_adjoint_rk4_step_oracle(
    z0: torch.Tensor,
    grad_z1: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    dt: float = 0.05,
    steps: int = 10,
    activation: str = "tanh",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(z0, grad_z1, w1, b1, w2, b2, dt, steps, activation, None)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))
    B = int(case_cfg["B"])
    D = int(case_cfg["D"])
    H = int(case_cfg["H"])
    dt = float(case_cfg.get("dt", 0.05))
    steps = int(case_cfg.get("steps", 10))
    activation = str(case_cfg.get("activation", "tanh"))
    vr = case_cfg.get("value_range", [-1.0, 1.0])
    lo, hi = float(vr[0]), float(vr[1])

    z0 = (torch.rand((B, D), generator=g, dtype=torch.float64) * (hi - lo) + lo).to(device=device, dtype=dtype)
    grad_z1 = (torch.randn((B, D), generator=g, dtype=torch.float64) / math.sqrt(B * D)).to(device=device, dtype=dtype)
    # Well-conditioned moderate-Lipschitz dynamics for stable continuous adjoint backward reconstruction
    w1 = (torch.randn((H, D), generator=g, dtype=torch.float64) * (0.6 / math.sqrt(D))).to(device=device, dtype=dtype)
    b1 = (torch.randn((H,), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)
    w2 = (torch.randn((D, H), generator=g, dtype=torch.float64) * (0.6 / math.sqrt(H))).to(device=device, dtype=dtype)
    b2 = (torch.randn((D,), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)
    return {
        "z0": z0,
        "grad_z1": grad_z1,
        "w1": w1,
        "b1": b1,
        "w2": w2,
        "b2": b2,
        "dt": dt,
        "steps": steps,
        "activation": activation,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    z1, gz0, gw1, gb1, gw2, gb2 = _core(
        inputs["z0"],
        inputs["grad_z1"],
        inputs["w1"],
        inputs["b1"],
        inputs["w2"],
        inputs["b2"],
        float(inputs.get("dt", 0.05)),
        int(inputs.get("steps", 10)),
        str(inputs.get("activation", "tanh")),
        compute_dtype,
    )
    return {
        "z1": z1,
        "grad_z0": gz0,
        "grad_w1": gw1,
        "grad_b1": gb1,
        "grad_w2": gw2,
        "grad_b2": gb2,
    }


def _autograd_rk4_reference(
    z0: torch.Tensor,
    grad_z1: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    dt: float,
    steps: int,
    activation: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    z0_r = z0.detach().clone().requires_grad_(True)
    w1_r = w1.detach().clone().requires_grad_(True)
    b1_r = b1.detach().clone().requires_grad_(True)
    w2_r = w2.detach().clone().requires_grad_(True)
    b2_r = b2.detach().clone().requires_grad_(True)

    z = z0_r
    h = float(dt)
    for _ in range(int(steps)):
        k1 = _dynamics(z, w1_r, b1_r, w2_r, b2_r, activation)
        k2 = _dynamics(z + 0.5 * h * k1, w1_r, b1_r, w2_r, b2_r, activation)
        k3 = _dynamics(z + 0.5 * h * k2, w1_r, b1_r, w2_r, b2_r, activation)
        k4 = _dynamics(z + h * k3, w1_r, b1_r, w2_r, b2_r, activation)
        z = z + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    loss = (z * grad_z1).sum()
    gz0, gw1, gb1, gw2, gb2 = torch.autograd.grad(loss, (z0_r, w1_r, b1_r, w2_r, b2_r))
    return z.detach(), gz0.detach(), gw1.detach(), gb1.detach(), gw2.detach(), gb2.detach()


def self_test() -> None:
    # 1. Verify continuous adjoint RK4 against PyTorch autograd through RK4 across all 3 activations
    #    With dt = 0.005, steps = 40 (T = 0.2), O(dt^4) discretization gap is < 1e-9!
    for act in ("tanh", "silu", "sin"):
        cfg = {"B": 8, "D": 6, "H": 10, "dt": 0.005, "steps": 40, "activation": act, "seed": 95}
        inp = get_inputs(cfg, dtype=torch.float64)
        adj_out = neural_ode_adjoint_rk4_step_oracle(
            inp["z0"], inp["grad_z1"], inp["w1"], inp["b1"], inp["w2"], inp["b2"],
            dt=inp["dt"], steps=inp["steps"], activation=act,
        )
        ag_out = _autograd_rk4_reference(
            inp["z0"], inp["grad_z1"], inp["w1"], inp["b1"], inp["w2"], inp["b2"],
            dt=inp["dt"], steps=inp["steps"], activation=act,
        )
        names = ("z1", "grad_z0", "grad_w1", "grad_b1", "grad_w2", "grad_b2")
        for name, a_t, r_t in zip(names, adj_out, ag_out):
            err = (a_t - r_t).abs().max().item()
            tol = 1e-13 if name == "z1" else 1e-7
            assert err < tol, f"Adjoint vs autograd mismatch on {act}/{name}: max_err={err}"

    # 2. Verify O(dt^4) convergence order of continuous adjoint vs autograd as dt halves (steps doubles)
    errs = []
    for n_steps in (5, 10, 20):
        dt_val = 0.4 / n_steps
        cfg_c = {"B": 4, "D": 4, "H": 6, "dt": dt_val, "steps": n_steps, "activation": "tanh", "seed": 96}
        inp_c = get_inputs(cfg_c, dtype=torch.float64)
        adj_o = neural_ode_adjoint_rk4_step_oracle(
            inp_c["z0"], inp_c["grad_z1"], inp_c["w1"], inp_c["b1"], inp_c["w2"], inp_c["b2"],
            dt=dt_val, steps=n_steps, activation="tanh",
        )
        ag_o = _autograd_rk4_reference(
            inp_c["z0"], inp_c["grad_z1"], inp_c["w1"], inp_c["b1"], inp_c["w2"], inp_c["b2"],
            dt=dt_val, steps=n_steps, activation="tanh",
        )
        errs.append((adj_o[2] - ag_o[2]).abs().max().item())
    # Halving dt should shrink RK4 discretization gap by ~16x (allow >= 8x margin)
    assert errs[1] < errs[0] / 8.0 and errs[2] < errs[1] / 8.0, f"Expected O(dt^4) convergence, got errs={errs}"

    print("[PASS] M2-L5-02 neural_ode_adjoint_rk4_step self_test")


if __name__ == "__main__":
    self_test()
