"""Golden reference for M2-L4-02: deep_ritz_contact_interface_residual.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


def _mlp_packed(
    x: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    activation: str,
) -> torch.Tensor:
    act_fn = torch.tanh if activation == "tanh" else torch.sin
    h = act_fn(F.linear(x, w_in, b_in))
    for idx in range(w_hid.shape[0]):
        h = act_fn(F.linear(h, w_hid[idx], b_hid[idx]))
    return F.linear(h, w_out, b_out)


def _core(
    x_dom_in: torch.Tensor,
    f_dom_in: torch.Tensor,
    kappa_dom_in: torch.Tensor,
    x_contact_in: torch.Tensor,
    g_obstacle_in: torch.Tensor,
    x_if_in: torch.Tensor,
    n_if_in: torch.Tensor,
    u_if_target_in: torch.Tensor,
    q_if_target_in: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    beta_contact: float,
    beta_if: float,
    activation: str,
    compute_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out_dtype = x_dom_in.dtype
    if compute_dtype is not None:
        x_dom = x_dom_in.to(compute_dtype)
        f_dom = f_dom_in.to(compute_dtype)
        kappa_dom = kappa_dom_in.to(compute_dtype)
        x_contact = x_contact_in.to(compute_dtype)
        g_obstacle = g_obstacle_in.to(compute_dtype)
        x_if = x_if_in.to(compute_dtype)
        n_if = n_if_in.to(compute_dtype)
        u_if_target = u_if_target_in.to(compute_dtype)
        q_if_target = q_if_target_in.to(compute_dtype)
        w_in, b_in = w_in.to(compute_dtype), b_in.to(compute_dtype)
        w_hid, b_hid = w_hid.to(compute_dtype), b_hid.to(compute_dtype)
        w_out, b_out = w_out.to(compute_dtype), b_out.to(compute_dtype)
    else:
        x_dom, f_dom, kappa_dom = x_dom_in, f_dom_in, kappa_dom_in
        x_contact, g_obstacle = x_contact_in, g_obstacle_in
        x_if, n_if, u_if_target, q_if_target = x_if_in, n_if_in, u_if_target_in, q_if_target_in

    need_graph = any(
        p.requires_grad for p in (w_in, b_in, w_hid, b_hid, w_out, b_out, x_dom_in, x_contact_in, x_if_in)
    )
    with torch.enable_grad():
        # 1. Domain Deep Ritz variational energy density
        x_dom_req = x_dom if x_dom.requires_grad else x_dom.detach().requires_grad_(True)
        u_dom = _mlp_packed(x_dom_req, w_in, b_in, w_hid, b_hid, w_out, b_out, activation)
        (grad_u_dom,) = torch.autograd.grad(
            u_dom.sum(), x_dom_req, create_graph=need_graph, retain_graph=need_graph
        )
        grad_norm2 = (grad_u_dom * grad_u_dom).sum(dim=1, keepdim=True)
        energy_density = 0.5 * kappa_dom * grad_norm2 - f_dom * u_dom

        # 2. Unilateral Signorini contact penalty residual
        u_con = _mlp_packed(x_contact, w_in, b_in, w_hid, b_hid, w_out, b_out, activation)
        contact_residual = F.relu(g_obstacle - u_con)

        # 3. Interface value & normal-flux jump residual
        x_if_req = x_if if x_if.requires_grad else x_if.detach().requires_grad_(True)
        u_if = _mlp_packed(x_if_req, w_in, b_in, w_hid, b_hid, w_out, b_out, activation)
        (grad_u_if,) = torch.autograd.grad(
            u_if.sum(), x_if_req, create_graph=need_graph, retain_graph=need_graph
        )
        du_if_dn = (grad_u_if * n_if).sum(dim=1, keepdim=True)
        val_jump = u_if - u_if_target
        flux_jump = du_if_dn - q_if_target
        interface_residual = torch.cat((val_jump, flux_jump), dim=1)

        # 4. Combined variational loss scalar [1]
        loss_ritz = energy_density.mean()
        loss_con = 0.5 * float(beta_contact) * (contact_residual * contact_residual).mean()
        loss_if = 0.5 * float(beta_if) * (val_jump * val_jump + flux_jump * flux_jump).mean()
        total_loss = (loss_ritz + loss_con + loss_if).reshape(1)

    return (
        energy_density.to(out_dtype).contiguous(),
        contact_residual.to(out_dtype).contiguous(),
        interface_residual.to(out_dtype).contiguous(),
        total_loss.to(out_dtype).contiguous(),
    )


def deep_ritz_contact_interface_residual(
    x_dom: torch.Tensor,
    f_dom: torch.Tensor,
    kappa_dom: torch.Tensor,
    x_contact: torch.Tensor,
    g_obstacle: torch.Tensor,
    x_if: torch.Tensor,
    n_if: torch.Tensor,
    u_if_target: torch.Tensor,
    q_if_target: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    beta_contact: float = 10.0,
    beta_if: float = 10.0,
    activation: str = "tanh",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Plain CANN-Bench golden."""
    return _core(
        x_dom, f_dom, kappa_dom, x_contact, g_obstacle, x_if, n_if, u_if_target, q_if_target,
        w_in, b_in, w_hid, b_hid, w_out, b_out, beta_contact, beta_if, activation, None,
    )


def deep_ritz_contact_interface_residual_oracle(
    x_dom: torch.Tensor,
    f_dom: torch.Tensor,
    kappa_dom: torch.Tensor,
    x_contact: torch.Tensor,
    g_obstacle: torch.Tensor,
    x_if: torch.Tensor,
    n_if: torch.Tensor,
    u_if_target: torch.Tensor,
    q_if_target: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    beta_contact: float = 10.0,
    beta_if: float = 10.0,
    activation: str = "tanh",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(
        x_dom, f_dom, kappa_dom, x_contact, g_obstacle, x_if, n_if, u_if_target, q_if_target,
        w_in, b_in, w_hid, b_hid, w_out, b_out, beta_contact, beta_if, activation, None,
    )


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))
    N_dom = int(case_cfg["N_dom"])
    N_con = int(case_cfg["N_con"])
    N_if = int(case_cfg["N_if"])
    D = int(case_cfg["D"])
    H = int(case_cfg["H"])
    num_hidden = int(case_cfg.get("num_hidden", 2))
    beta_contact = float(case_cfg.get("beta_contact", 10.0))
    beta_if = float(case_cfg.get("beta_if", 10.0))
    activation = str(case_cfg.get("activation", "tanh"))
    vr = case_cfg.get("value_range", [-1.0, 1.0])
    lo, hi = float(vr[0]), float(vr[1])

    x_dom = (torch.rand((N_dom, D), generator=g, dtype=torch.float64) * (hi - lo) + lo).to(device=device, dtype=dtype)
    f_dom = (torch.randn((N_dom, 1), generator=g, dtype=torch.float64) * 0.5).to(device=device, dtype=dtype)
    kappa_dom = (torch.rand((N_dom, 1), generator=g, dtype=torch.float64) * 1.5 + 0.5).to(device=device, dtype=dtype)

    x_contact = (torch.rand((N_con, D), generator=g, dtype=torch.float64) * (hi - lo) + lo).to(device=device, dtype=dtype)
    g_obstacle = (torch.randn((N_con, 1), generator=g, dtype=torch.float64) * 0.5 + 0.1).to(device=device, dtype=dtype)

    x_if = (torch.rand((N_if, D), generator=g, dtype=torch.float64) * (hi - lo) + lo).to(device=device, dtype=dtype)
    n_raw = torch.randn((N_if, D), generator=g, dtype=torch.float64)
    n_if = (n_raw / (torch.linalg.norm(n_raw, dim=1, keepdim=True) + 1e-12)).to(device=device, dtype=dtype)
    u_if_target = (torch.randn((N_if, 1), generator=g, dtype=torch.float64) * 0.5).to(device=device, dtype=dtype)
    q_if_target = (torch.randn((N_if, 1), generator=g, dtype=torch.float64) * 0.5).to(device=device, dtype=dtype)

    w_in = (torch.randn((H, D), generator=g, dtype=torch.float64) / math.sqrt(D)).to(device=device, dtype=dtype)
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
        "x_dom": x_dom,
        "f_dom": f_dom,
        "kappa_dom": kappa_dom,
        "x_contact": x_contact,
        "g_obstacle": g_obstacle,
        "x_if": x_if,
        "n_if": n_if,
        "u_if_target": u_if_target,
        "q_if_target": q_if_target,
        "w_in": w_in,
        "b_in": b_in,
        "w_hid": w_hid,
        "b_hid": b_hid,
        "w_out": w_out,
        "b_out": b_out,
        "beta_contact": beta_contact,
        "beta_if": beta_if,
        "activation": activation,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    e_dom, r_con, r_if, loss = _core(
        inputs["x_dom"],
        inputs["f_dom"],
        inputs["kappa_dom"],
        inputs["x_contact"],
        inputs["g_obstacle"],
        inputs["x_if"],
        inputs["n_if"],
        inputs["u_if_target"],
        inputs["q_if_target"],
        inputs["w_in"],
        inputs["b_in"],
        inputs["w_hid"],
        inputs["b_hid"],
        inputs["w_out"],
        inputs["b_out"],
        float(inputs.get("beta_contact", 10.0)),
        float(inputs.get("beta_if", 10.0)),
        str(inputs.get("activation", "tanh")),
        compute_dtype,
    )
    return {
        "energy_density": e_dom,
        "contact_residual": r_con,
        "interface_residual": r_if,
        "total_loss": loss,
    }


def self_test() -> None:
    # Analytical check on 1-hidden-layer sin MLP: u(x) = sin(k . x)
    k = torch.tensor([1.0, 2.0], dtype=torch.float64)
    w_in = k.unsqueeze(0)
    b_in = torch.tensor([0.0], dtype=torch.float64)
    w_hid = torch.empty((0, 1, 1), dtype=torch.float64)
    b_hid = torch.empty((0, 1), dtype=torch.float64)
    w_out = torch.tensor([[1.0]], dtype=torch.float64)
    b_out = torch.tensor([0.0], dtype=torch.float64)

    g = torch.Generator(device="cpu").manual_seed(51)
    x_dom = torch.rand((16, 2), generator=g, dtype=torch.float64) * 2.0 - 1.0
    f_dom = torch.rand((16, 1), generator=g, dtype=torch.float64)
    kappa_dom = torch.full((16, 1), 2.0, dtype=torch.float64)
    x_con = torch.rand((8, 2), generator=g, dtype=torch.float64) * 2.0 - 1.0
    g_obs = torch.full((8, 1), 0.5, dtype=torch.float64)
    x_if = torch.rand((8, 2), generator=g, dtype=torch.float64) * 2.0 - 1.0
    n_if = torch.tensor([[1.0, 0.0]], dtype=torch.float64).expand(8, 2).contiguous()
    u_tgt = torch.sin(x_if @ k).unsqueeze(1)
    q_tgt = (torch.cos(x_if @ k) * k[0]).unsqueeze(1)

    e_dom, r_con, r_if, loss = deep_ritz_contact_interface_residual_oracle(
        x_dom, f_dom, kappa_dom, x_con, g_obs, x_if, n_if, u_tgt, q_tgt,
        w_in, b_in, w_hid, b_hid, w_out, b_out, beta_contact=5.0, beta_if=8.0, activation="sin",
    )
    u_dom_ref = torch.sin(x_dom @ k).unsqueeze(1)
    grad_norm2_ref = (torch.cos(x_dom @ k) ** 2 * (k * k).sum()).unsqueeze(1)
    e_ref = 0.5 * kappa_dom * grad_norm2_ref - f_dom * u_dom_ref
    assert (e_dom - e_ref).abs().max().item() < 1e-13
    assert r_if.abs().max().item() < 1e-13  # exact match on interface
    r_con_ref = F.relu(g_obs - torch.sin(x_con @ k).unsqueeze(1))
    assert (r_con - r_con_ref).abs().max().item() < 1e-13
    loss_ref = e_ref.mean() + 0.5 * 5.0 * (r_con_ref ** 2).mean()
    assert (loss.item() - loss_ref.item()) < 1e-13

    # Gradcheck wrt weights (shift g_obstacle well above u so relu is strictly active and smooth)
    cfg_gc = {"N_dom": 4, "N_con": 3, "N_if": 3, "D": 2, "H": 4, "num_hidden": 2, "beta_contact": 2.0, "beta_if": 3.0, "activation": "tanh", "seed": 52}
    inp_gc = get_inputs(cfg_gc, dtype=torch.float64)
    inp_gc["g_obstacle"] = torch.full_like(inp_gc["g_obstacle"], 5.0)
    params = tuple(inp_gc[k].clone().requires_grad_(True) for k in ("w_in", "b_in", "w_hid", "b_hid", "w_out", "b_out"))
    assert torch.autograd.gradcheck(
        lambda *ps: deep_ritz_contact_interface_residual_oracle(
            inp_gc["x_dom"], inp_gc["f_dom"], inp_gc["kappa_dom"],
            inp_gc["x_contact"], inp_gc["g_obstacle"],
            inp_gc["x_if"], inp_gc["n_if"], inp_gc["u_if_target"], inp_gc["q_if_target"],
            *ps, beta_contact=2.0, beta_if=3.0, activation="tanh",
        )[3],
        params,
        eps=1e-6,
        atol=1e-5,
    )
    print("[PASS] M2-L4-02 deep_ritz_contact_interface_residual self_test")


if __name__ == "__main__":
    self_test()
