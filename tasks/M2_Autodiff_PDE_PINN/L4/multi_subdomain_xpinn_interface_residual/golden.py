"""Golden reference for M2-L4-05: multi_subdomain_xpinn_interface_residual.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


def _mlp_single(
    xp: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    activation: str,
) -> torch.Tensor:
    act_fn = torch.tanh if activation == "tanh" else torch.sin
    h = act_fn(F.linear(xp, w_in, b_in))
    for idx in range(w_hid.shape[0]):
        h = act_fn(F.linear(h, w_hid[idx], b_hid[idx]))
    return F.linear(h, w_out, b_out)


def _mlp_val_and_normal_jvp(
    x: torch.Tensor,
    p: torch.Tensor,
    n_vec: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    activation: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass forward JVP for u(x, p) and grad_x u(x, p) . n_vec."""
    xp = torch.cat((x, p), dim=1)
    d_space = x.shape[1]
    z = F.linear(xp, w_in, b_in)
    dz = F.linear(n_vec, w_in[:, :d_space])
    if activation == "tanh":
        h = torch.tanh(z)
        dh = (1.0 - h * h) * dz
    else:
        h = torch.sin(z)
        dh = torch.cos(z) * dz

    for idx in range(w_hid.shape[0]):
        z = F.linear(h, w_hid[idx], b_hid[idx])
        dz = F.linear(dh, w_hid[idx])
        if activation == "tanh":
            h = torch.tanh(z)
            dh = (1.0 - h * h) * dz
        else:
            h = torch.sin(z)
            dh = torch.cos(z) * dz

    u = F.linear(h, w_out, b_out)
    du_dn = F.linear(dh, w_out)
    return u, du_dn


def _core(
    x_int_in: torch.Tensor,
    p_int_in: torch.Tensor,
    f_int_in: torch.Tensor,
    x_if_in: torch.Tensor,
    p_if_in: torch.Tensor,
    n_if_in: torch.Tensor,
    pair_idx: torch.Tensor,
    kappa_in: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    activation: str,
    compute_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out_dtype = x_int_in.dtype
    if compute_dtype is not None:
        x_int = x_int_in.to(compute_dtype)
        p_int = p_int_in.to(compute_dtype)
        f_int = f_int_in.to(compute_dtype)
        x_if = x_if_in.to(compute_dtype)
        p_if = p_if_in.to(compute_dtype)
        n_if = n_if_in.to(compute_dtype)
        kappa = kappa_in.to(compute_dtype)
        w_in, b_in = w_in.to(compute_dtype), b_in.to(compute_dtype)
        w_hid, b_hid = w_hid.to(compute_dtype), b_hid.to(compute_dtype)
        w_out, b_out = w_out.to(compute_dtype), b_out.to(compute_dtype)
    else:
        x_int, p_int, f_int = x_int_in, p_int_in, f_int_in
        x_if, p_if, n_if, kappa = x_if_in, p_if_in, n_if_in, kappa_in

    S, _, d_space = x_int.shape
    N_if = x_if.shape[0]
    need_graph = any(
        t.requires_grad for t in (w_in, b_in, w_hid, b_hid, w_out, b_out, kappa_in, x_int_in, x_if_in)
    )

    pde_res_list = []
    val_jump = torch.zeros((N_if, 1), device=x_int.device, dtype=x_int.dtype)
    flux_jump = torch.zeros((N_if, 1), device=x_int.device, dtype=x_int.dtype)

    with torch.enable_grad():
        for s in range(S):
            xs = x_int[s]
            xs_req = xs if xs.requires_grad else xs.detach().requires_grad_(True)
            xp_s = torch.cat((xs_req, p_int[s]), dim=1)
            u_s = _mlp_single(xp_s, w_in[s], b_in[s], w_hid[s], b_hid[s], w_out[s], b_out[s], activation)
            (du_dx,) = torch.autograd.grad(u_s.sum(), xs_req, create_graph=True, retain_graph=True)
            lap_s = torch.zeros_like(u_s)
            for d in range(d_space):
                (d2u,) = torch.autograd.grad(
                    du_dx[:, d].sum(),
                    xs_req,
                    create_graph=need_graph,
                    retain_graph=True,
                )
                lap_s = lap_s + d2u[:, d : d + 1]
            pde_res_list.append(-kappa[s] * lap_s - f_int[s])

            # Interface points where subdomain s is side A (+1) or side B (-1)
            idx_a = torch.nonzero(pair_idx[:, 0] == s, as_tuple=False).squeeze(-1)
            if idx_a.numel() > 0:
                u_a, du_a_dn = _mlp_val_and_normal_jvp(
                    x_if[idx_a], p_if[idx_a], n_if[idx_a],
                    w_in[s], b_in[s], w_hid[s], b_hid[s], w_out[s], b_out[s], activation,
                )
                val_jump = val_jump.index_add(0, idx_a, u_a)
                flux_jump = flux_jump.index_add(0, idx_a, kappa[s] * du_a_dn)

            idx_b = torch.nonzero(pair_idx[:, 1] == s, as_tuple=False).squeeze(-1)
            if idx_b.numel() > 0:
                u_b, du_b_dn = _mlp_val_and_normal_jvp(
                    x_if[idx_b], p_if[idx_b], n_if[idx_b],
                    w_in[s], b_in[s], w_hid[s], b_hid[s], w_out[s], b_out[s], activation,
                )
                val_jump = val_jump.index_add(0, idx_b, -u_b)
                flux_jump = flux_jump.index_add(0, idx_b, -kappa[s] * du_b_dn)

    pde_residual = torch.stack(pde_res_list, dim=0)
    return (
        pde_residual.to(out_dtype).contiguous(),
        val_jump.to(out_dtype).contiguous(),
        flux_jump.to(out_dtype).contiguous(),
    )


def multi_subdomain_xpinn_interface_residual(
    x_int: torch.Tensor,
    p_int: torch.Tensor,
    f_int: torch.Tensor,
    x_if: torch.Tensor,
    p_if: torch.Tensor,
    n_if: torch.Tensor,
    pair_idx: torch.Tensor,
    kappa: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    activation: str = "tanh",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Plain CANN-Bench golden."""
    return _core(
        x_int, p_int, f_int, x_if, p_if, n_if, pair_idx, kappa,
        w_in, b_in, w_hid, b_hid, w_out, b_out, activation, None,
    )


def multi_subdomain_xpinn_interface_residual_oracle(
    x_int: torch.Tensor,
    p_int: torch.Tensor,
    f_int: torch.Tensor,
    x_if: torch.Tensor,
    p_if: torch.Tensor,
    n_if: torch.Tensor,
    pair_idx: torch.Tensor,
    kappa: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    activation: str = "tanh",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(
        x_int, p_int, f_int, x_if, p_if, n_if, pair_idx, kappa,
        w_in, b_in, w_hid, b_hid, w_out, b_out, activation, None,
    )


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))
    S = int(case_cfg["S"])
    N_int = int(case_cfg["N_int"])
    N_if = int(case_cfg["N_if"])
    D_space = int(case_cfg["D_space"])
    D_param = int(case_cfg["D_param"])
    H = int(case_cfg["H"])
    num_hidden = int(case_cfg.get("num_hidden", 2))
    activation = str(case_cfg.get("activation", "tanh"))
    vr = case_cfg.get("value_range", [-1.0, 1.0])
    lo, hi = float(vr[0]), float(vr[1])

    x_int = (torch.rand((S, N_int, D_space), generator=g, dtype=torch.float64) * (hi - lo) + lo).to(device=device, dtype=dtype)
    p_int = (torch.rand((S, N_int, D_param), generator=g, dtype=torch.float64) * 2.0 - 1.0).to(device=device, dtype=dtype)
    f_int = (torch.randn((S, N_int, 1), generator=g, dtype=torch.float64) * 0.5).to(device=device, dtype=dtype)

    x_if = (torch.rand((N_if, D_space), generator=g, dtype=torch.float64) * (hi - lo) + lo).to(device=device, dtype=dtype)
    p_if = (torch.rand((N_if, D_param), generator=g, dtype=torch.float64) * 2.0 - 1.0).to(device=device, dtype=dtype)
    n_raw = torch.randn((N_if, D_space), generator=g, dtype=torch.float64)
    n_if = (n_raw / (torch.linalg.norm(n_raw, dim=1, keepdim=True) + 1e-12)).to(device=device, dtype=dtype)

    # Distinct adjacent subdomain pairs (s_a, s_b) with s_a != s_b
    s_a = torch.randint(0, S, (N_if,), generator=g, dtype=torch.int64)
    s_off = torch.randint(1, S, (N_if,), generator=g, dtype=torch.int64)
    s_b = (s_a + s_off) % S
    pair_idx = torch.stack((s_a, s_b), dim=1).to(device=device, dtype=torch.int64)

    kappa = (torch.rand((S,), generator=g, dtype=torch.float64) * 1.5 + 0.5).to(device=device, dtype=dtype)

    D_in = D_space + D_param
    w_in = (torch.randn((S, H, D_in), generator=g, dtype=torch.float64) / math.sqrt(D_in)).to(device=device, dtype=dtype)
    b_in = (torch.randn((S, H), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)
    L_hid = max(0, num_hidden - 1)
    if L_hid > 0:
        w_hid = (torch.randn((S, L_hid, H, H), generator=g, dtype=torch.float64) / math.sqrt(H)).to(device=device, dtype=dtype)
        b_hid = (torch.randn((S, L_hid, H), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)
    else:
        w_hid = torch.empty((S, 0, H, H), device=device, dtype=dtype)
        b_hid = torch.empty((S, 0, H), device=device, dtype=dtype)
    w_out = (torch.randn((S, 1, H), generator=g, dtype=torch.float64) / math.sqrt(H)).to(device=device, dtype=dtype)
    b_out = (torch.randn((S, 1), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)

    return {
        "x_int": x_int,
        "p_int": p_int,
        "f_int": f_int,
        "x_if": x_if,
        "p_if": p_if,
        "n_if": n_if,
        "pair_idx": pair_idx,
        "kappa": kappa,
        "w_in": w_in,
        "b_in": b_in,
        "w_hid": w_hid,
        "b_hid": b_hid,
        "w_out": w_out,
        "b_out": b_out,
        "activation": activation,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    pde_res, v_jump, f_jump = _core(
        inputs["x_int"],
        inputs["p_int"],
        inputs["f_int"],
        inputs["x_if"],
        inputs["p_if"],
        inputs["n_if"],
        inputs["pair_idx"],
        inputs["kappa"],
        inputs["w_in"],
        inputs["b_in"],
        inputs["w_hid"],
        inputs["b_hid"],
        inputs["w_out"],
        inputs["b_out"],
        str(inputs.get("activation", "tanh")),
        compute_dtype,
    )
    return {"pde_residual": pde_res, "val_jump": v_jump, "flux_jump": f_jump}


def self_test() -> None:
    # Multi-material exact interface continuity test:
    # Subdomain 0: u_0(x, y, p) = (1/k0) * sin(x), Subdomain 1: u_1(x, y, p) = (1/k1) * sin(x)
    # At interface x = 0 with normal n = (1, 0): u_0(0)=u_1(0)=0 and k0*du_0/dx(0) = k1*du_1/dx(0) = 1
    k0, k1 = 1.5, 3.0
    kappa = torch.tensor([k0, k1], dtype=torch.float64)
    w_in = torch.tensor([[[1.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]]], dtype=torch.float64)  # [2, 1, 3]
    b_in = torch.zeros((2, 1), dtype=torch.float64)
    w_hid = torch.empty((2, 0, 1, 1), dtype=torch.float64)
    b_hid = torch.empty((2, 0, 1), dtype=torch.float64)
    w_out = torch.tensor([[[1.0 / k0]], [[1.0 / k1]]], dtype=torch.float64)
    b_out = torch.zeros((2, 1), dtype=torch.float64)

    g = torch.Generator(device="cpu").manual_seed(81)
    x_int = torch.rand((2, 16, 2), generator=g, dtype=torch.float64) * 2.0 - 1.0
    p_int = torch.rand((2, 16, 1), generator=g, dtype=torch.float64)
    # -k_s * d^2/dx^2 ((1/k_s) sin(x)) = +sin(x), so setting f_int = sin(x) yields pde_residual = 0!
    f_int = torch.sin(x_int[:, :, 0:1])

    x_if = torch.cat((torch.zeros((8, 1), dtype=torch.float64), torch.rand((8, 1), generator=g, dtype=torch.float64)), dim=1)
    p_if = torch.rand((8, 1), generator=g, dtype=torch.float64)
    n_if = torch.tensor([[1.0, 0.0]], dtype=torch.float64).expand(8, 2).contiguous()
    pair_idx = torch.tensor([[0, 1]], dtype=torch.int64).expand(8, 2).contiguous()

    pde_res, val_jump, flux_jump = multi_subdomain_xpinn_interface_residual_oracle(
        x_int, p_int, f_int, x_if, p_if, n_if, pair_idx, kappa,
        w_in, b_in, w_hid, b_hid, w_out, b_out, activation="sin",
    )
    assert pde_res.abs().max().item() < 1e-13
    assert val_jump.abs().max().item() < 1e-14
    assert flux_jump.abs().max().item() < 1e-14

    # Gradcheck wrt subdomain weights
    cfg_gc = {"S": 2, "N_int": 4, "N_if": 4, "D_space": 2, "D_param": 1, "H": 4, "num_hidden": 2, "activation": "tanh", "seed": 82}
    inp_gc = get_inputs(cfg_gc, dtype=torch.float64)
    params = tuple(inp_gc[k].clone().requires_grad_(True) for k in ("w_in", "b_in", "w_hid", "b_hid", "w_out", "b_out"))
    assert torch.autograd.gradcheck(
        lambda *ps: multi_subdomain_xpinn_interface_residual_oracle(
            inp_gc["x_int"], inp_gc["p_int"], inp_gc["f_int"],
            inp_gc["x_if"], inp_gc["p_if"], inp_gc["n_if"], inp_gc["pair_idx"], inp_gc["kappa"],
            *ps, activation="tanh",
        ),
        params,
        eps=1e-6,
        atol=1e-5,
    )
    print("[PASS] M2-L4-05 multi_subdomain_xpinn_interface_residual self_test")


if __name__ == "__main__":
    self_test()
