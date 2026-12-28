"""Golden reference for M2-L3-12: deeponet_branch_trunk_deriv (v1.1 source-grounded).

Upstream provenance:
  - Repo:    lululxvi/deepxde
  - Commit:  01a6e087953a2587313c42b4805a0ddcd42df1b5
  - File:    deepxde/nn/pytorch/deeponet.py
  - Symbol:  DeepONetCartesianProd (merge_branch_trunk, forward)
  - License: LGPL-2.1

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Implements DeepONetCartesianProd branch-trunk bilinear contraction + output bias +
spatial 1st derivative (du/dx) and 2nd derivative (Laplacian) w.r.t. trunk coordinates.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


def _act(x: torch.Tensor, activation: str) -> torch.Tensor:
    if activation == "tanh":
        return torch.tanh(x)
    if activation == "sin":
        return torch.sin(x)
    raise ValueError(f"Unsupported activation: {activation!r}")


def _branch_fnn(
    x_func: torch.Tensor,
    w_b1: torch.Tensor,
    b_b1: torch.Tensor,
    w_b2: torch.Tensor,
    b_b2: torch.Tensor,
    activation: str,
) -> torch.Tensor:
    """2-layer branch FNN matching DeepXDE FNN([M, H_b, P]) (linear output layer)."""
    h = _act(F.linear(x_func, w_b1, b_b1), activation)
    return F.linear(h, w_b2, b_b2)


def _trunk_fnn(
    x_loc: torch.Tensor,
    w_t1: torch.Tensor,
    b_t1: torch.Tensor,
    w_t2: torch.Tensor,
    b_t2: torch.Tensor,
    activation: str,
) -> torch.Tensor:
    """2-layer trunk FNN with final trunk activation matching DeepXDE DeepONetCartesianProd."""
    h = _act(F.linear(x_loc, w_t1, b_t1), activation)
    return _act(F.linear(h, w_t2, b_t2), activation)


def _deepxde_merge_branch_trunk(
    x_func: torch.Tensor,
    x_loc: torch.Tensor,
    out_bias: torch.Tensor,
) -> torch.Tensor:
    """Faithful extraction of lululxvi/deepxde DeepONetCartesianProd.merge_branch_trunk."""
    y = torch.einsum("bi,ni->bn", x_func, x_loc)
    y = y + out_bias
    return y


def _core(
    x_func_in: torch.Tensor,
    x_loc_in: torch.Tensor,
    w_b1_in: torch.Tensor,
    b_b1_in: torch.Tensor,
    w_b2_in: torch.Tensor,
    b_b2_in: torch.Tensor,
    w_t1_in: torch.Tensor,
    b_t1_in: torch.Tensor,
    w_t2_in: torch.Tensor,
    b_t2_in: torch.Tensor,
    out_bias_in: torch.Tensor,
    activation: str,
    compute_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out_dtype = x_loc_in.dtype
    if compute_dtype is not None:
        x_func = x_func_in.to(compute_dtype)
        x_loc = x_loc_in.to(compute_dtype)
        w_b1, b_b1 = w_b1_in.to(compute_dtype), b_b1_in.to(compute_dtype)
        w_b2, b_b2 = w_b2_in.to(compute_dtype), b_b2_in.to(compute_dtype)
        w_t1, b_t1 = w_t1_in.to(compute_dtype), b_t1_in.to(compute_dtype)
        w_t2, b_t2 = w_t2_in.to(compute_dtype), b_t2_in.to(compute_dtype)
        out_bias = out_bias_in.to(compute_dtype)
    else:
        x_func, x_loc = x_func_in, x_loc_in
        w_b1, b_b1, w_b2, b_b2 = w_b1_in, b_b1_in, w_b2_in, b_b2_in
        w_t1, b_t1, w_t2, b_t2 = w_t1_in, b_t1_in, w_t2_in, b_t2_in
        out_bias = out_bias_in

    need_graph = any(
        p.requires_grad
        for p in (x_func_in, x_loc_in, w_b1_in, b_b1_in, w_b2_in, b_b2_in, w_t1_in, b_t1_in, w_t2_in, b_t2_in, out_bias_in)
    )

    with torch.enable_grad():
        x_req = x_loc if x_loc.requires_grad else x_loc.detach().requires_grad_(True)
        b_feat = _branch_fnn(x_func, w_b1, b_b1, w_b2, b_b2, activation)
        t_feat = _trunk_fnn(x_req, w_t1, b_t1, w_t2, b_t2, activation)
        u = _deepxde_merge_branch_trunk(b_feat, t_feat, out_bias)

        # Exact factorized trunk differentiation via torch.autograd.grad:
        # Since b_feat is independent of x_loc,
        #   du/dx[b, n, d] = sum_p b_feat[b, p] * (d t_feat[n, p] / d x_loc[n, d])
        #   lap(u)[b, n]   = sum_p b_feat[b, p] * (lap_x t_feat[n, p])
        N, D = x_req.shape
        P = t_feat.shape[1]
        dt_dx_cols: list[torch.Tensor] = []
        lap_t_cols: list[torch.Tensor] = []
        for p in range(P):
            g_p = torch.autograd.grad(
                t_feat[:, p].sum(),
                x_req,
                create_graph=True,
                retain_graph=True,
            )[0]
            dt_dx_cols.append(g_p)
            lap_p = torch.zeros((N,), device=x_req.device, dtype=t_feat.dtype)
            for d in range(D):
                is_last = (p == P - 1) and (d == D - 1)
                d2_pd = torch.autograd.grad(
                    g_p[:, d].sum(),
                    x_req,
                    create_graph=need_graph,
                    retain_graph=(need_graph or not is_last),
                )[0][:, d]
                lap_p = lap_p + d2_pd
            lap_t_cols.append(lap_p)

        dt_dx = torch.stack(dt_dx_cols, dim=1)  # [N, P, D]
        lap_t = torch.stack(lap_t_cols, dim=1)  # [N, P]

        du_dx = torch.einsum("bi,nid->bnd", b_feat, dt_dx)
        laplacian_u = torch.einsum("bi,ni->bn", b_feat, lap_t)

    if not need_graph:
        u = u.detach()
        du_dx = du_dx.detach()
        laplacian_u = laplacian_u.detach()

    return (
        u.to(out_dtype).contiguous(),
        du_dx.to(out_dtype).contiguous(),
        laplacian_u.to(out_dtype).contiguous(),
    )


def deeponet_branch_trunk_deriv(
    x_func: torch.Tensor,
    x_loc: torch.Tensor,
    w_b1: torch.Tensor,
    b_b1: torch.Tensor,
    w_b2: torch.Tensor,
    b_b2: torch.Tensor,
    w_t1: torch.Tensor,
    b_t1: torch.Tensor,
    w_t2: torch.Tensor,
    b_t2: torch.Tensor,
    out_bias: torch.Tensor,
    activation: str = "tanh",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Plain CANN-Bench golden."""
    return _core(
        x_func, x_loc, w_b1, b_b1, w_b2, b_b2, w_t1, b_t1, w_t2, b_t2, out_bias, activation, None
    )


def deeponet_branch_trunk_deriv_oracle(
    x_func: torch.Tensor,
    x_loc: torch.Tensor,
    w_b1: torch.Tensor,
    b_b1: torch.Tensor,
    w_b2: torch.Tensor,
    b_b2: torch.Tensor,
    w_t1: torch.Tensor,
    b_t1: torch.Tensor,
    w_t2: torch.Tensor,
    b_t2: torch.Tensor,
    out_bias: torch.Tensor,
    activation: str = "tanh",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(
        x_func, x_loc, w_b1, b_b1, w_b2, b_b2, w_t1, b_t1, w_t2, b_t2, out_bias, activation, None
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
    M = int(case_cfg["M"])
    N = int(case_cfg["N"])
    D = int(case_cfg["D"])
    H_b = int(case_cfg["H_b"])
    H_t = int(case_cfg["H_t"])
    P = int(case_cfg["P"])
    activation = str(case_cfg.get("activation", "tanh"))
    vr = case_cfg.get("value_range", [-1.0, 1.0])
    lo, hi = float(vr[0]), float(vr[1])

    x_func = (torch.rand((B, M), generator=g, dtype=torch.float64) * (hi - lo) + lo).to(device=device, dtype=dtype)
    x_loc = (torch.rand((N, D), generator=g, dtype=torch.float64) * (hi - lo) + lo).to(device=device, dtype=dtype)
    w_b1 = (torch.randn((H_b, M), generator=g, dtype=torch.float64) / math.sqrt(M)).to(device=device, dtype=dtype)
    b_b1 = (torch.randn((H_b,), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)
    w_b2 = (torch.randn((P, H_b), generator=g, dtype=torch.float64) / math.sqrt(H_b)).to(device=device, dtype=dtype)
    b_b2 = (torch.randn((P,), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)
    w_t1 = (torch.randn((H_t, D), generator=g, dtype=torch.float64) / math.sqrt(D)).to(device=device, dtype=dtype)
    b_t1 = (torch.randn((H_t,), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)
    w_t2 = (torch.randn((P, H_t), generator=g, dtype=torch.float64) / math.sqrt(H_t)).to(device=device, dtype=dtype)
    b_t2 = (torch.randn((P,), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)
    out_bias = (torch.randn((1,), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)

    return {
        "x_func": x_func,
        "x_loc": x_loc,
        "w_b1": w_b1,
        "b_b1": b_b1,
        "w_b2": w_b2,
        "b_b2": b_b2,
        "w_t1": w_t1,
        "b_t1": b_t1,
        "w_t2": w_t2,
        "b_t2": b_t2,
        "out_bias": out_bias,
        "activation": activation,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    u, du_dx, lap = _core(
        inputs["x_func"],
        inputs["x_loc"],
        inputs["w_b1"],
        inputs["b_b1"],
        inputs["w_b2"],
        inputs["b_b2"],
        inputs["w_t1"],
        inputs["b_t1"],
        inputs["w_t2"],
        inputs["b_t2"],
        inputs["out_bias"],
        str(inputs.get("activation", "tanh")),
        compute_dtype,
    )
    return {"u": u, "du_dx": du_dx, "laplacian_u": lap}


def self_test() -> None:
    # 1. Verify against direct brute-force per-batch autograd on DeepONetCartesianProd forward
    for act in ("tanh", "sin"):
        cfg = {"B": 6, "M": 10, "N": 12, "D": 3, "H_b": 8, "H_t": 8, "P": 8, "activation": act, "seed": 41}
        inp = get_inputs(cfg, dtype=torch.float64)
        u, du_dx, lap = deeponet_branch_trunk_deriv_oracle(
            inp["x_func"], inp["x_loc"],
            inp["w_b1"], inp["b_b1"], inp["w_b2"], inp["b_b2"],
            inp["w_t1"], inp["b_t1"], inp["w_t2"], inp["b_t2"],
            inp["out_bias"], act,
        )

        x_req = inp["x_loc"].detach().clone().requires_grad_(True)
        b_feat = _branch_fnn(inp["x_func"], inp["w_b1"], inp["b_b1"], inp["w_b2"], inp["b_b2"], act)
        t_feat = _trunk_fnn(x_req, inp["w_t1"], inp["b_t1"], inp["w_t2"], inp["b_t2"], act)
        u_ref = torch.einsum("bi,ni->bn", b_feat, t_feat) + inp["out_bias"]

        du_ref_list = []
        lap_ref_list = []
        for b in range(cfg["B"]):
            gb = torch.autograd.grad(u_ref[b].sum(), x_req, create_graph=True, retain_graph=True)[0]
            du_ref_list.append(gb)
            lb = torch.zeros((cfg["N"],), dtype=torch.float64)
            for d in range(cfg["D"]):
                lb = lb + torch.autograd.grad(gb[:, d].sum(), x_req, create_graph=False, retain_graph=True)[0][:, d]
            lap_ref_list.append(lb)
        du_ref = torch.stack(du_ref_list, dim=0)
        lap_ref = torch.stack(lap_ref_list, dim=0)

        assert (u - u_ref).abs().max().item() < 1e-14, f"u mismatch for {act}"
        assert (du_dx - du_ref).abs().max().item() < 1e-12, f"du_dx mismatch for {act}"
        assert (lap - lap_ref).abs().max().item() < 1e-12, f"laplacian_u mismatch for {act}"

        # 2. Central finite difference check on du_dx and laplacian_u
        eps = 1e-4
        du_fd = torch.zeros_like(du_dx)
        lap_fd = torch.zeros_like(lap)
        for d in range(cfg["D"]):
            shift = torch.zeros_like(inp["x_loc"])
            shift[:, d] = eps
            u_plus = deeponet_branch_trunk_deriv_oracle(
                inp["x_func"], inp["x_loc"] + shift,
                inp["w_b1"], inp["b_b1"], inp["w_b2"], inp["b_b2"],
                inp["w_t1"], inp["b_t1"], inp["w_t2"], inp["b_t2"],
                inp["out_bias"], act,
            )[0]
            u_minus = deeponet_branch_trunk_deriv_oracle(
                inp["x_func"], inp["x_loc"] - shift,
                inp["w_b1"], inp["b_b1"], inp["w_b2"], inp["b_b2"],
                inp["w_t1"], inp["b_t1"], inp["w_t2"], inp["b_t2"],
                inp["out_bias"], act,
            )[0]
            du_fd[:, :, d] = (u_plus - u_minus) / (2.0 * eps)
            lap_fd = lap_fd + (u_plus - 2.0 * u + u_minus) / (eps * eps)
        assert (du_dx - du_fd).abs().max().item() < 1e-6, f"FD du_dx mismatch for {act}"
        assert (lap - lap_fd).abs().max().item() < 1e-5, f"FD laplacian_u mismatch for {act}"

    # 3. Higher-order gradcheck w.r.t. branch & trunk weights
    cfg_gc = {"B": 2, "M": 3, "N": 3, "D": 2, "H_b": 3, "H_t": 3, "P": 3, "activation": "tanh", "seed": 42}
    inp_gc = get_inputs(cfg_gc, dtype=torch.float64)
    pkeys = ("w_b1", "b_b1", "w_b2", "b_b2", "w_t1", "b_t1", "w_t2", "b_t2", "out_bias")
    params = tuple(inp_gc[k].clone().requires_grad_(True) for k in pkeys)
    assert torch.autograd.gradcheck(
        lambda *ps: deeponet_branch_trunk_deriv_oracle(inp_gc["x_func"], inp_gc["x_loc"], *ps, "tanh"),
        params,
        eps=1e-6,
        atol=1e-5,
    )
    print("[PASS] M2-L3-12 deeponet_branch_trunk_deriv self_test")


if __name__ == "__main__":
    self_test()
