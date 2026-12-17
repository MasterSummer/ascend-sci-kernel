"""Golden reference for M2-L4-01: pinn_navier_stokes_residual.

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
    xt_in: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    nu: float,
    activation: str,
    compute_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out_dtype = xt_in.dtype
    if compute_dtype is not None:
        xt = xt_in.to(compute_dtype)
        w_in, b_in = w_in.to(compute_dtype), b_in.to(compute_dtype)
        w_hid, b_hid = w_hid.to(compute_dtype), b_hid.to(compute_dtype)
        w_out, b_out = w_out.to(compute_dtype), b_out.to(compute_dtype)
    else:
        xt = xt_in

    D = xt.shape[1] - 1
    need_graph = any(p.requires_grad for p in (w_in, b_in, w_hid, b_hid, w_out, b_out)) or xt_in.requires_grad
    with torch.enable_grad():
        xt_req = xt if xt.requires_grad else xt.detach().requires_grad_(True)
        up = _mlp_packed(xt_req, w_in, b_in, w_hid, b_hid, w_out, b_out, activation)
        u = up[:, :D]
        p = up[:, D]

        # Pressure gradient dp/dx_i
        (grad_p_all,) = torch.autograd.grad(p.sum(), xt_req, create_graph=need_graph, retain_graph=True)
        grad_p = grad_p_all[:, :D]  # [N, D]

        # Velocity first derivatives & spatial Laplacians
        r_cont = torch.zeros((xt.shape[0], 1), device=xt.device, dtype=xt.dtype)
        mom_cols = []
        for i in range(D):
            (grad_ui,) = torch.autograd.grad(u[:, i].sum(), xt_req, create_graph=True, retain_graph=True)
            du_i_dx = grad_ui[:, :D]  # [N, D]
            du_i_dt = grad_ui[:, D]   # [N]
            r_cont = r_cont + du_i_dx[:, i : i + 1]

            conv_i = (u * du_i_dx).sum(dim=1)  # [N]
            lap_i = torch.zeros_like(du_i_dt)
            for j in range(D):
                (grad2,) = torch.autograd.grad(
                    du_i_dx[:, j].sum(),
                    xt_req,
                    create_graph=need_graph,
                    retain_graph=True,
                )
                lap_i = lap_i + grad2[:, j]
            mom_cols.append(du_i_dt + conv_i + grad_p[:, i] - float(nu) * lap_i)

        r_momentum = torch.stack(mom_cols, dim=1)

    return (
        up.to(out_dtype).contiguous(),
        r_momentum.to(out_dtype).contiguous(),
        r_cont.to(out_dtype).contiguous(),
    )


def pinn_navier_stokes_residual(
    xt: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    nu: float = 0.01,
    activation: str = "tanh",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Plain CANN-Bench golden."""
    return _core(xt, w_in, b_in, w_hid, b_hid, w_out, b_out, nu, activation, None)


def pinn_navier_stokes_residual_oracle(
    xt: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    nu: float = 0.01,
    activation: str = "tanh",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(xt, w_in, b_in, w_hid, b_hid, w_out, b_out, nu, activation, None)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))
    N = int(case_cfg["N"])
    D = int(case_cfg["D"])
    H = int(case_cfg["H"])
    num_hidden = int(case_cfg.get("num_hidden", 3))
    nu = float(case_cfg.get("nu", 0.01))
    activation = str(case_cfg.get("activation", "tanh"))
    vr = case_cfg.get("value_range", [-1.0, 1.0])
    lo, hi = float(vr[0]), float(vr[1])

    x_sp = torch.rand((N, D), generator=g, dtype=torch.float64) * (hi - lo) + lo
    t_co = torch.rand((N, 1), generator=g, dtype=torch.float64)
    xt = torch.cat((x_sp, t_co), dim=1).to(device=device, dtype=dtype)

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
    w_out = (torch.randn((D_in, H), generator=g, dtype=torch.float64) / math.sqrt(H)).to(device=device, dtype=dtype)
    b_out = (torch.randn((D_in,), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)
    return {
        "xt": xt,
        "w_in": w_in,
        "b_in": b_in,
        "w_hid": w_hid,
        "b_hid": b_hid,
        "w_out": w_out,
        "b_out": b_out,
        "nu": nu,
        "activation": activation,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    up, r_mom, r_cont = _core(
        inputs["xt"],
        inputs["w_in"],
        inputs["b_in"],
        inputs["w_hid"],
        inputs["b_hid"],
        inputs["w_out"],
        inputs["b_out"],
        float(inputs.get("nu", 0.01)),
        str(inputs.get("activation", "tanh")),
        compute_dtype,
    )
    return {"up": up, "r_momentum": r_mom, "r_continuity": r_cont}


def self_test() -> None:
    # 1. Exact 2D transverse travelling wave: u(x,y,t) = a * sin(k.x - w*t) with a . k = 0, p = c * sin(k.x - w*t)
    k = torch.tensor([1.5, -2.0], dtype=torch.float64)
    a = torch.tensor([2.0, 1.5], dtype=torch.float64)  # a . k = 0 -> div u = 0, (u.grad)u = 0
    w_freq = 0.7
    c_p = 0.5
    nu = 0.05
    w_in = torch.tensor([[k[0], k[1], -w_freq]], dtype=torch.float64)
    b_in = torch.tensor([0.2], dtype=torch.float64)
    w_hid = torch.empty((0, 1, 1), dtype=torch.float64)
    b_hid = torch.empty((0, 1), dtype=torch.float64)
    w_out = torch.tensor([[a[0]], [a[1]], [c_p]], dtype=torch.float64)
    b_out = torch.zeros((3,), dtype=torch.float64)

    g = torch.Generator(device="cpu").manual_seed(41)
    xt = torch.rand((32, 3), generator=g, dtype=torch.float64) * 2.0 - 1.0
    _, r_mom, r_cont = pinn_navier_stokes_residual_oracle(
        xt, w_in, b_in, w_hid, b_hid, w_out, b_out, nu=nu, activation="sin"
    )
    phi = xt @ w_in[0] + b_in[0]
    k2 = float((k * k).sum().item())
    r_mom_ref = torch.cos(phi).unsqueeze(1) * (-w_freq * a + c_p * k).unsqueeze(0) + (nu * k2) * torch.sin(phi).unsqueeze(1) * a.unsqueeze(0)
    assert r_cont.abs().max().item() < 1e-13
    assert (r_mom - r_mom_ref).abs().max().item() < 1e-12

    # 2. General 1-hidden-layer 3D check with non-zero convection + pressure gradient
    cfg = {"N": 8, "D": 3, "H": 6, "num_hidden": 1, "nu": 0.1, "activation": "tanh", "seed": 42}
    inp = get_inputs(cfg, dtype=torch.float64)
    up, r_mom3, r_cont3 = pinn_navier_stokes_residual_oracle(
        inp["xt"], inp["w_in"], inp["b_in"], inp["w_hid"], inp["b_hid"], inp["w_out"], inp["b_out"], nu=0.1, activation="tanh"
    )
    z = F.linear(inp["xt"], inp["w_in"], inp["b_in"])
    y = torch.tanh(z)
    dy = 1.0 - y * y
    d2y = -2.0 * y * dy
    w_sp = inp["w_in"][:, :3]
    w_t = inp["w_in"][:, 3]
    w_u = inp["w_out"][:3, :]
    w_p = inp["w_out"][3, :]
    # du_i / dx_j = sum_h w_u[i, h] * dy[:, h] * w_sp[h, j]
    J_u = torch.einsum("ih,nh,hj->nij", w_u, dy, w_sp)
    du_dt = torch.einsum("ih,nh,h->ni", w_u, dy, w_t)
    grad_p = torch.einsum("h,nh,hj->nj", w_p, dy, w_sp)
    lap_u = torch.einsum("ih,nh,h->ni", w_u, d2y, (w_sp * w_sp).sum(dim=1))
    conv = torch.einsum("nij,nj->ni", J_u, up[:, :3])
    assert (r_cont3 - torch.diagonal(J_u, dim1=1, dim2=2).sum(dim=1, keepdim=True)).abs().max().item() < 1e-12
    assert (r_mom3 - (du_dt + conv + grad_p - 0.1 * lap_u)).abs().max().item() < 1e-12

    # 3. Gradcheck wrt weights
    cfg_gc = {"N": 4, "D": 2, "H": 4, "num_hidden": 2, "nu": 0.05, "activation": "tanh", "seed": 43}
    inp_gc = get_inputs(cfg_gc, dtype=torch.float64)
    params = tuple(inp_gc[k].clone().requires_grad_(True) for k in ("w_in", "b_in", "w_hid", "b_hid", "w_out", "b_out"))
    assert torch.autograd.gradcheck(
        lambda *ps: pinn_navier_stokes_residual_oracle(inp_gc["xt"], *ps, nu=0.05, activation="tanh")[1],
        params,
        eps=1e-6,
        atol=1e-5,
    )
    print("[PASS] M2-L4-01 pinn_navier_stokes_residual self_test")


if __name__ == "__main__":
    self_test()
