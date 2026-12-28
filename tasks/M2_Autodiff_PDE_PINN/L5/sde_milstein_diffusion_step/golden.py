"""Golden reference for M2-L5-03: sde_milstein_diffusion_step (v1.1 source-grounded).

Upstream provenance:
  - Repo:    google-research/torchsde
  - Commit:  eb3a00e31cbd56176270066ed2f62c394cf6acb7
  - File:    torchsde/_core/methods/milstein.py
  - Symbols: BaseMilstein.step, MilsteinIto, MilsteinStratonovich
  - License: Apache-2.0

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Implements multi-step diagonal-noise Ito / Stratonovich Milstein SDE integration
with coupled 2-layer MLP drift f(y) and per-coordinate 2-layer MLP diagonal diffusion
g(y) + exact Jacobian g'(y) matching torchsde BaseMilstein.step 1:1 in FP64.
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


def _drift_mlp(
    y: torch.Tensor,
    w_f1: torch.Tensor,
    b_f1: torch.Tensor,
    w_f2: torch.Tensor,
    b_f2: torch.Tensor,
    activation: str,
) -> torch.Tensor:
    u = F.linear(y, w_f1, b_f1)
    h, _ = _act_and_deriv(u, activation)
    return F.linear(h, w_f2, b_f2)


def _diffusion_and_deriv(
    y: torch.Tensor,
    w_g1: torch.Tensor,
    b_g1: torch.Tensor,
    w_g2: torch.Tensor,
    b_g2: torch.Tensor,
    activation: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-coordinate diagonal-noise 2-layer MLP g(y) and exact diagonal derivative g'(y).

    For each state coordinate i in [0, D):
      g_i(y_i)  = sum_r w_g2[i, r] * sigma(w_g1[i, r] * y_i + b_g1[i, r]) + b_g2[i]
      g'_i(y_i) = sum_r w_g2[i, r] * w_g1[i, r] * sigma'(w_g1[i, r] * y_i + b_g1[i, r])
    """
    u = y.unsqueeze(-1) * w_g1.unsqueeze(0) + b_g1.unsqueeze(0)  # [B, D, H_g]
    h, dh = _act_and_deriv(u, activation)
    g = (h * w_g2.unsqueeze(0)).sum(dim=-1) + b_g2.unsqueeze(0)  # [B, D]
    dg_dy = (dh * (w_g2 * w_g1).unsqueeze(0)).sum(dim=-1)        # [B, D]
    return g, dg_dy


def _milstein_v_term(i_k: torch.Tensor, dt: float, sde_type: str) -> torch.Tensor:
    """Faithful extraction of torchsde MilsteinIto.v_term / MilsteinStratonovich.v_term."""
    if sde_type == "ito":
        return i_k ** 2 - dt
    if sde_type == "stratonovich":
        return i_k ** 2
    raise ValueError(f"Unsupported sde_type: {sde_type!r}")


def _core(
    y0_in: torch.Tensor,
    dW_in: torch.Tensor,
    w_f1_in: torch.Tensor,
    b_f1_in: torch.Tensor,
    w_f2_in: torch.Tensor,
    b_f2_in: torch.Tensor,
    w_g1_in: torch.Tensor,
    b_g1_in: torch.Tensor,
    w_g2_in: torch.Tensor,
    b_g2_in: torch.Tensor,
    dt: float,
    sde_type: str,
    activation: str,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    out_dtype = y0_in.dtype
    if compute_dtype is not None:
        y = y0_in.to(compute_dtype)
        dW = dW_in.to(compute_dtype)
        w_f1, b_f1 = w_f1_in.to(compute_dtype), b_f1_in.to(compute_dtype)
        w_f2, b_f2 = w_f2_in.to(compute_dtype), b_f2_in.to(compute_dtype)
        w_g1, b_g1 = w_g1_in.to(compute_dtype), b_g1_in.to(compute_dtype)
        w_g2, b_g2 = w_g2_in.to(compute_dtype), b_g2_in.to(compute_dtype)
    else:
        y = y0_in
        dW = dW_in
        w_f1, b_f1, w_f2, b_f2 = w_f1_in, b_f1_in, w_f2_in, b_f2_in
        w_g1, b_g1, w_g2, b_g2 = w_g1_in, b_g1_in, w_g2_in, b_g2_in

    dt_f = float(dt)
    steps = dW.shape[0]

    # Faithful extraction of google-research/torchsde BaseMilstein.step
    for s in range(steps):
        i_k = dW[s]
        v = _milstein_v_term(i_k, dt_f, sde_type)
        f = _drift_mlp(y, w_f1, b_f1, w_f2, b_f2, activation)
        g, dg_dy = _diffusion_and_deriv(y, w_g1, b_g1, w_g2, b_g2, activation)
        g_prod_i_k = g * i_k
        gdg_prod = g * dg_dy * (0.5 * v)
        y = y + f * dt_f + g_prod_i_k + gdg_prod

    return y.to(out_dtype).contiguous()


def sde_milstein_diffusion_step(
    y0: torch.Tensor,
    dW: torch.Tensor,
    w_f1: torch.Tensor,
    b_f1: torch.Tensor,
    w_f2: torch.Tensor,
    b_f2: torch.Tensor,
    w_g1: torch.Tensor,
    b_g1: torch.Tensor,
    w_g2: torch.Tensor,
    b_g2: torch.Tensor,
    dt: float = 0.01,
    sde_type: str = "ito",
    activation: str = "tanh",
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(
        y0, dW, w_f1, b_f1, w_f2, b_f2, w_g1, b_g1, w_g2, b_g2, dt, sde_type, activation, None
    )


def sde_milstein_diffusion_step_oracle(
    y0: torch.Tensor,
    dW: torch.Tensor,
    w_f1: torch.Tensor,
    b_f1: torch.Tensor,
    w_f2: torch.Tensor,
    b_f2: torch.Tensor,
    w_g1: torch.Tensor,
    b_g1: torch.Tensor,
    w_g2: torch.Tensor,
    b_g2: torch.Tensor,
    dt: float = 0.01,
    sde_type: str = "ito",
    activation: str = "tanh",
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(
        y0, dW, w_f1, b_f1, w_f2, b_f2, w_g1, b_g1, w_g2, b_g2, dt, sde_type, activation, None
    )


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
    H_f = int(case_cfg["H_f"])
    H_g = int(case_cfg["H_g"])
    S = int(case_cfg["S"])
    dt = float(case_cfg.get("dt", 0.01))
    sde_type = str(case_cfg.get("sde_type", "ito"))
    activation = str(case_cfg.get("activation", "tanh"))
    vr = case_cfg.get("value_range", [-1.0, 1.0])
    lo, hi = float(vr[0]), float(vr[1])

    y0 = (torch.rand((B, D), generator=g, dtype=torch.float64) * (hi - lo) + lo).to(device=device, dtype=dtype)
    dW = (torch.randn((S, B, D), generator=g, dtype=torch.float64) * math.sqrt(max(dt, 1e-12))).to(
        device=device, dtype=dtype
    )

    # Moderate Lipschitz weights for well-conditioned multi-step SDE rollouts
    w_f1 = (torch.randn((H_f, D), generator=g, dtype=torch.float64) * (0.5 / math.sqrt(D))).to(
        device=device, dtype=dtype
    )
    b_f1 = (torch.randn((H_f,), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)
    w_f2 = (torch.randn((D, H_f), generator=g, dtype=torch.float64) * (0.5 / math.sqrt(H_f))).to(
        device=device, dtype=dtype
    )
    b_f2 = (torch.randn((D,), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)

    w_g1 = (torch.randn((D, H_g), generator=g, dtype=torch.float64) * (0.4 / math.sqrt(H_g))).to(
        device=device, dtype=dtype
    )
    b_g1 = (torch.randn((D, H_g), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)
    w_g2 = (torch.randn((D, H_g), generator=g, dtype=torch.float64) * (0.3 / math.sqrt(H_g))).to(
        device=device, dtype=dtype
    )
    b_g2 = (torch.randn((D,), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)

    return {
        "y0": y0,
        "dW": dW,
        "w_f1": w_f1,
        "b_f1": b_f1,
        "w_f2": w_f2,
        "b_f2": b_f2,
        "w_g1": w_g1,
        "b_g1": b_g1,
        "w_g2": w_g2,
        "b_g2": b_g2,
        "dt": dt,
        "sde_type": sde_type,
        "activation": activation,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    y_final = _core(
        inputs["y0"],
        inputs["dW"],
        inputs["w_f1"],
        inputs["b_f1"],
        inputs["w_f2"],
        inputs["b_f2"],
        inputs["w_g1"],
        inputs["b_g1"],
        inputs["w_g2"],
        inputs["b_g2"],
        float(inputs.get("dt", 0.01)),
        str(inputs.get("sde_type", "ito")),
        str(inputs.get("activation", "tanh")),
        compute_dtype,
    )
    return {"y_final": y_final}


def _autograd_milstein_reference(
    y0: torch.Tensor,
    dW: torch.Tensor,
    w_f1: torch.Tensor,
    b_f1: torch.Tensor,
    w_f2: torch.Tensor,
    b_f2: torch.Tensor,
    w_g1: torch.Tensor,
    b_g1: torch.Tensor,
    w_g2: torch.Tensor,
    b_g2: torch.Tensor,
    dt: float,
    sde_type: str,
    activation: str,
) -> torch.Tensor:
    """Reference matching torchsde BaseSDE.g_prod_and_gdg_prod via torch.autograd.grad VJP."""
    y = y0.detach().clone()
    for s in range(dW.shape[0]):
        i_k = dW[s]
        v = (i_k ** 2 - dt) if sde_type == "ito" else (i_k ** 2)
        f = _drift_mlp(y, w_f1, b_f1, w_f2, b_f2, activation)
        with torch.enable_grad():
            y_req = y.detach().requires_grad_(True)
            u = y_req.unsqueeze(-1) * w_g1.unsqueeze(0) + b_g1.unsqueeze(0)
            h, _ = _act_and_deriv(u, activation)
            g = (h * w_g2.unsqueeze(0)).sum(dim=-1) + b_g2.unsqueeze(0)
            gdg_prod = torch.autograd.grad(g, y_req, grad_outputs=(0.5 * v) * g)[0]
        y = y + f * dt + g.detach() * i_k + gdg_prod.detach()
    return y


def self_test() -> None:
    # 1. Exact match against autograd VJP Milstein across all activations & both Ito/Stratonovich
    for sde_type in ("ito", "stratonovich"):
        for act in ("tanh", "silu", "sin"):
            cfg = {
                "B": 8,
                "D": 6,
                "H_f": 10,
                "H_g": 6,
                "S": 12,
                "dt": 0.01,
                "sde_type": sde_type,
                "activation": act,
                "seed": 91,
            }
            inp = get_inputs(cfg, dtype=torch.float64)
            y_out = sde_milstein_diffusion_step_oracle(
                inp["y0"], inp["dW"],
                inp["w_f1"], inp["b_f1"], inp["w_f2"], inp["b_f2"],
                inp["w_g1"], inp["b_g1"], inp["w_g2"], inp["b_g2"],
                dt=inp["dt"], sde_type=sde_type, activation=act,
            )
            y_ref = _autograd_milstein_reference(
                inp["y0"], inp["dW"],
                inp["w_f1"], inp["b_f1"], inp["w_f2"], inp["b_f2"],
                inp["w_g1"], inp["b_g1"], inp["w_g2"], inp["b_g2"],
                dt=inp["dt"], sde_type=sde_type, activation=act,
            )
            err = (y_out - y_ref).abs().max().item()
            assert err < 1e-13, f"Milstein autograd mismatch ({sde_type}/{act}): max_err={err}"

    # 2. Exact single-step Ito <-> Stratonovich conversion identity:
    #    y_ito(f_strat + 0.5*g*g') == y_strat(f_strat) identically!
    cfg_eq = {"B": 6, "D": 4, "H_f": 6, "H_g": 4, "S": 1, "dt": 0.02, "sde_type": "stratonovich", "seed": 92}
    inp_eq = get_inputs(cfg_eq, dtype=torch.float64)
    y_strat = sde_milstein_diffusion_step_oracle(
        inp_eq["y0"], inp_eq["dW"],
        inp_eq["w_f1"], inp_eq["b_f1"], inp_eq["w_f2"], inp_eq["b_f2"],
        inp_eq["w_g1"], inp_eq["b_g1"], inp_eq["w_g2"], inp_eq["b_g2"],
        dt=inp_eq["dt"], sde_type="stratonovich", activation="tanh",
    )
    g0, dg0 = _diffusion_and_deriv(
        inp_eq["y0"], inp_eq["w_g1"], inp_eq["b_g1"], inp_eq["w_g2"], inp_eq["b_g2"], "tanh"
    )
    y_ito = sde_milstein_diffusion_step_oracle(
        inp_eq["y0"], inp_eq["dW"],
        inp_eq["w_f1"], inp_eq["b_f1"], inp_eq["w_f2"], inp_eq["b_f2"],
        inp_eq["w_g1"], inp_eq["b_g1"], inp_eq["w_g2"], inp_eq["b_g2"],
        dt=inp_eq["dt"], sde_type="ito", activation="tanh",
    )
    conv_err = ((y_ito + 0.5 * g0 * dg0 * inp_eq["dt"]) - y_strat).abs().max().item()
    assert conv_err < 1e-14, f"Ito-Stratonovich conversion identity failed: err={conv_err}"

    # 3. Strong convergence check on nested Brownian path (halving dt reduces strong error)
    cfg_fine = {"B": 32, "D": 4, "H_f": 8, "H_g": 4, "S": 64, "dt": 0.005, "sde_type": "ito", "seed": 93}
    inp_fine = get_inputs(cfg_fine, dtype=torch.float64)
    y_fine = sde_milstein_diffusion_step_oracle(
        inp_fine["y0"], inp_fine["dW"],
        inp_fine["w_f1"], inp_fine["b_f1"], inp_fine["w_f2"], inp_fine["b_f2"],
        inp_fine["w_g1"], inp_fine["b_g1"], inp_fine["w_g2"], inp_fine["b_g2"],
        dt=0.005, sde_type="ito", activation="tanh",
    )
    strong_errs = []
    for factor in (8, 4, 2):
        dW_c = inp_fine["dW"].view(64 // factor, factor, 32, 4).sum(dim=1)
        y_c = sde_milstein_diffusion_step_oracle(
            inp_fine["y0"], dW_c,
            inp_fine["w_f1"], inp_fine["b_f1"], inp_fine["w_f2"], inp_fine["b_f2"],
            inp_fine["w_g1"], inp_fine["b_g1"], inp_fine["w_g2"], inp_fine["b_g2"],
            dt=0.005 * factor, sde_type="ito", activation="tanh",
        )
        strong_errs.append((y_c - y_fine).abs().mean().item())
    assert strong_errs[2] < strong_errs[1] < strong_errs[0], f"Expected strong convergence, got {strong_errs}"

    # 4. Autograd gradcheck w.r.t. y0 and drift/diffusion weights
    cfg_gc = {"B": 2, "D": 2, "H_f": 3, "H_g": 2, "S": 3, "dt": 0.01, "sde_type": "ito", "seed": 94}
    inp_gc = get_inputs(cfg_gc, dtype=torch.float64)
    pkeys = ("y0", "w_f1", "b_f1", "w_f2", "b_f2", "w_g1", "b_g1", "w_g2", "b_g2")
    params = tuple(inp_gc[k].clone().requires_grad_(True) for k in pkeys)
    assert torch.autograd.gradcheck(
        lambda y0r, *ps: sde_milstein_diffusion_step_oracle(
            y0r, inp_gc["dW"], *ps, dt=0.01, sde_type="ito", activation="tanh"
        ),
        params,
        eps=1e-6,
        atol=1e-5,
    )
    print("[PASS] M2-L5-03 sde_milstein_diffusion_step self_test")


if __name__ == "__main__":
    self_test()
