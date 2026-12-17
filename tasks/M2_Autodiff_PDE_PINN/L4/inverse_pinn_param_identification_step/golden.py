"""Golden reference for M2-L4-03: inverse_pinn_param_identification_step.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


def _mlp_packed(
    xt: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    activation: str,
) -> torch.Tensor:
    act_fn = torch.tanh if activation == "tanh" else torch.sin
    h = act_fn(F.linear(xt, w_in, b_in))
    for idx in range(w_hid.shape[0]):
        h = act_fn(F.linear(h, w_hid[idx], b_hid[idx]))
    return F.linear(h, w_out, b_out)


def _core(
    xt_col_in: torch.Tensor,
    xt_obs_in: torch.Tensor,
    u_obs_in: torch.Tensor,
    phys_params_in: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    lambda_pde: float,
    lambda_obs: float,
    activation: str,
    compute_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out_dtype = xt_col_in.dtype
    if compute_dtype is not None:
        xt_col = xt_col_in.to(compute_dtype)
        xt_obs = xt_obs_in.to(compute_dtype)
        u_obs = u_obs_in.to(compute_dtype)
        phys = phys_params_in.to(compute_dtype)
        w_in, b_in = w_in.to(compute_dtype), b_in.to(compute_dtype)
        w_hid, b_hid = w_hid.to(compute_dtype), b_hid.to(compute_dtype)
        w_out_c, b_out = w_out.to(compute_dtype), b_out.to(compute_dtype)
    else:
        xt_col, xt_obs, u_obs, phys = xt_col_in, xt_obs_in, u_obs_in, phys_params_in
        w_out_c = w_out

    D = xt_col.shape[1] - 1
    need_higher = any(
        p.requires_grad for p in (w_in, b_in, w_hid, b_hid, w_out, b_out, phys_params_in)
    )
    with torch.enable_grad():
        xt_req = xt_col if xt_col.requires_grad else xt_col.detach().requires_grad_(True)
        phys_req = phys if phys.requires_grad else phys.detach().requires_grad_(True)
        w_out_req = w_out_c if w_out_c.requires_grad else w_out_c.detach().requires_grad_(True)

        u_col = _mlp_packed(xt_req, w_in, b_in, w_hid, b_hid, w_out_req, b_out, activation)
        (grads,) = torch.autograd.grad(u_col.sum(), xt_req, create_graph=True, retain_graph=True)
        u_t = grads[:, D : D + 1]
        sum_u_x = grads[:, :D].sum(dim=1, keepdim=True)

        lap_u = torch.zeros_like(u_col)
        for d in range(D):
            (grads2,) = torch.autograd.grad(
                grads[:, d].sum(), xt_req, create_graph=True, retain_graph=True
            )
            lap_u = lap_u + grads2[:, d : d + 1]

        alpha_p = phys_req[0]
        nu_p = phys_req[1]
        pde_residual = u_t + alpha_p * u_col * sum_u_x - nu_p * lap_u

        u_obs_pred = _mlp_packed(xt_obs, w_in, b_in, w_hid, b_hid, w_out_req, b_out, activation)
        obs_residual = u_obs_pred - u_obs

        loss_scalar = (
            float(lambda_pde) * (pde_residual * pde_residual).mean()
            + float(lambda_obs) * (obs_residual * obs_residual).mean()
        )
        grad_phys, grad_w_out = torch.autograd.grad(
            loss_scalar,
            (phys_req, w_out_req),
            create_graph=need_higher,
            retain_graph=need_higher,
        )
        total_loss = loss_scalar.reshape(1)

    return (
        pde_residual.to(out_dtype).contiguous(),
        obs_residual.to(out_dtype).contiguous(),
        total_loss.to(out_dtype).contiguous(),
        grad_phys.to(out_dtype).contiguous(),
        grad_w_out.to(out_dtype).contiguous(),
    )


def inverse_pinn_param_identification_step(
    xt_col: torch.Tensor,
    xt_obs: torch.Tensor,
    u_obs: torch.Tensor,
    phys_params: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    lambda_pde: float = 1.0,
    lambda_obs: float = 1.0,
    activation: str = "tanh",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Plain CANN-Bench golden."""
    return _core(
        xt_col, xt_obs, u_obs, phys_params, w_in, b_in, w_hid, b_hid, w_out, b_out,
        lambda_pde, lambda_obs, activation, None,
    )


def inverse_pinn_param_identification_step_oracle(
    xt_col: torch.Tensor,
    xt_obs: torch.Tensor,
    u_obs: torch.Tensor,
    phys_params: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    lambda_pde: float = 1.0,
    lambda_obs: float = 1.0,
    activation: str = "tanh",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(
        xt_col, xt_obs, u_obs, phys_params, w_in, b_in, w_hid, b_hid, w_out, b_out,
        lambda_pde, lambda_obs, activation, None,
    )


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))
    N_col = int(case_cfg["N_col"])
    N_obs = int(case_cfg["N_obs"])
    D = int(case_cfg["D"])
    H = int(case_cfg["H"])
    num_hidden = int(case_cfg.get("num_hidden", 2))
    lambda_pde = float(case_cfg.get("lambda_pde", 1.0))
    lambda_obs = float(case_cfg.get("lambda_obs", 1.0))
    activation = str(case_cfg.get("activation", "tanh"))
    vr = case_cfg.get("value_range", [-1.0, 1.0])
    lo, hi = float(vr[0]), float(vr[1])

    x_col = torch.rand((N_col, D), generator=g, dtype=torch.float64) * (hi - lo) + lo
    t_col = torch.rand((N_col, 1), generator=g, dtype=torch.float64)
    xt_col = torch.cat((x_col, t_col), dim=1).to(device=device, dtype=dtype)

    x_obs = torch.rand((N_obs, D), generator=g, dtype=torch.float64) * (hi - lo) + lo
    t_obs = torch.rand((N_obs, 1), generator=g, dtype=torch.float64)
    xt_obs = torch.cat((x_obs, t_obs), dim=1).to(device=device, dtype=dtype)
    u_obs = (torch.randn((N_obs, 1), generator=g, dtype=torch.float64) * 0.5).to(device=device, dtype=dtype)

    alpha_init = float(case_cfg.get("alpha_init", 0.8))
    nu_init = float(case_cfg.get("nu_init", 0.05))
    phys_params = torch.tensor([alpha_init, nu_init], device=device, dtype=dtype)

    D_in = D + 1
    w_in = (torch.randn((H, D_in), generator=g, dtype=torch.float64) / math.sqrt(D_in)).to(device=device, dtype=dtype)
    b_in = (torch.randn((H,), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)
    L_hid = max(0, num_hidden - 1)
    if L_hid > 0:
        w_hid = (torch.randn((L_hid, H, H), generator=g, dtype=torch.float64) / math.sqrt(H)).to(device=device, dtype=dtype)
        b_hid = (torch.randn((L_hid, H), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)
    else:
        w_hid = torch.empty((0, H, H), device=device, dtype=dtype)
        b_hid = torch.empty((0, H), device=device, dtype=dtype)
    w_out = (torch.randn((1, H), generator=g, dtype=torch.float64) / math.sqrt(H)).to(device=device, dtype=dtype)
    b_out = (torch.randn((1,), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)
    return {
        "xt_col": xt_col,
        "xt_obs": xt_obs,
        "u_obs": u_obs,
        "phys_params": phys_params,
        "w_in": w_in,
        "b_in": b_in,
        "w_hid": w_hid,
        "b_hid": b_hid,
        "w_out": w_out,
        "b_out": b_out,
        "lambda_pde": lambda_pde,
        "lambda_obs": lambda_obs,
        "activation": activation,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    r_pde, r_obs, loss, g_phys, g_wout = _core(
        inputs["xt_col"],
        inputs["xt_obs"],
        inputs["u_obs"],
        inputs["phys_params"],
        inputs["w_in"],
        inputs["b_in"],
        inputs["w_hid"],
        inputs["b_hid"],
        inputs["w_out"],
        inputs["b_out"],
        float(inputs.get("lambda_pde", 1.0)),
        float(inputs.get("lambda_obs", 1.0)),
        str(inputs.get("activation", "tanh")),
        compute_dtype,
    )
    return {
        "pde_residual": r_pde,
        "obs_residual": r_obs,
        "total_loss": loss,
        "grad_phys": g_phys,
        "grad_w_out": g_wout,
    }


def self_test() -> None:
    # Verify grad_phys and grad_w_out against central finite differences on total_loss
    for act in ("tanh", "sin"):
        cfg = {
            "N_col": 16, "N_obs": 8, "D": 2, "H": 6, "num_hidden": 2,
            "lambda_pde": 1.3, "lambda_obs": 0.7, "activation": act, "seed": 61,
        }
        inp = get_inputs(cfg, dtype=torch.float64)
        _, _, loss0, g_phys, g_wout = inverse_pinn_param_identification_step_oracle(
            inp["xt_col"], inp["xt_obs"], inp["u_obs"], inp["phys_params"],
            inp["w_in"], inp["b_in"], inp["w_hid"], inp["b_hid"], inp["w_out"], inp["b_out"],
            lambda_pde=inp["lambda_pde"], lambda_obs=inp["lambda_obs"], activation=act,
        )
        eps = 1e-6
        # Finite diff wrt phys_params
        fd_phys = torch.zeros_like(g_phys)
        for i in range(2):
            dp = torch.zeros_like(inp["phys_params"])
            dp[i] = eps
            lp = inverse_pinn_param_identification_step_oracle(
                inp["xt_col"], inp["xt_obs"], inp["u_obs"], inp["phys_params"] + dp,
                inp["w_in"], inp["b_in"], inp["w_hid"], inp["b_hid"], inp["w_out"], inp["b_out"],
                lambda_pde=inp["lambda_pde"], lambda_obs=inp["lambda_obs"], activation=act,
            )[2].item()
            lm = inverse_pinn_param_identification_step_oracle(
                inp["xt_col"], inp["xt_obs"], inp["u_obs"], inp["phys_params"] - dp,
                inp["w_in"], inp["b_in"], inp["w_hid"], inp["b_hid"], inp["w_out"], inp["b_out"],
                lambda_pde=inp["lambda_pde"], lambda_obs=inp["lambda_obs"], activation=act,
            )[2].item()
            fd_phys[i] = (lp - lm) / (2.0 * eps)
        assert (g_phys - fd_phys).abs().max().item() < 1e-8

        # Finite diff wrt w_out
        fd_wout = torch.zeros_like(g_wout)
        for h in range(g_wout.shape[1]):
            dw = torch.zeros_like(inp["w_out"])
            dw[0, h] = eps
            lp = inverse_pinn_param_identification_step_oracle(
                inp["xt_col"], inp["xt_obs"], inp["u_obs"], inp["phys_params"],
                inp["w_in"], inp["b_in"], inp["w_hid"], inp["b_hid"], inp["w_out"] + dw, inp["b_out"],
                lambda_pde=inp["lambda_pde"], lambda_obs=inp["lambda_obs"], activation=act,
            )[2].item()
            lm = inverse_pinn_param_identification_step_oracle(
                inp["xt_col"], inp["xt_obs"], inp["u_obs"], inp["phys_params"],
                inp["w_in"], inp["b_in"], inp["w_hid"], inp["b_hid"], inp["w_out"] - dw, inp["b_out"],
                lambda_pde=inp["lambda_pde"], lambda_obs=inp["lambda_obs"], activation=act,
            )[2].item()
            fd_wout[0, h] = (lp - lm) / (2.0 * eps)
        assert (g_wout - fd_wout).abs().max().item() < 1e-8

    print("[PASS] M2-L4-03 inverse_pinn_param_identification_step self_test")


if __name__ == "__main__":
    self_test()
