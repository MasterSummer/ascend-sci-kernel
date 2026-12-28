"""Golden reference for M2-L3-10: normal_derivative_boundary (v1.0 source-grounded).

Upstream provenance:
  - Repo:   Qewton-Labs/torchphysics
  - Commit: fc2219419686ed717a3e2840c505012f65394ad6
  - File:   src/torchphysics/utils/differentialoperators/differentialoperators.py
  - Symbol: normal_derivative
  - License: Apache-2.0

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Computes Neumann/Robin boundary normal derivative (grad u . normals + robin_alpha * u)
via exact single-pass forward JVP, mathematically 1:1 equivalent to upstream
torchphysics.normal_derivative(u, normals, x_bc) + robin_alpha * u.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


def _act_and_deriv(z: torch.Tensor, activation: str) -> tuple[torch.Tensor, torch.Tensor]:
    if activation == "tanh":
        y = torch.tanh(z)
        return y, 1.0 - y * y
    return torch.sin(z), torch.cos(z)


def _core(
    x_bc_in: torch.Tensor,
    normals_in: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    robin_alpha: float,
    activation: str,
    compute_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_dtype = x_bc_in.dtype
    if compute_dtype is not None:
        x_bc = x_bc_in.to(compute_dtype)
        normals = normals_in.to(compute_dtype)
        w_in, b_in = w_in.to(compute_dtype), b_in.to(compute_dtype)
        w_hid, b_hid = w_hid.to(compute_dtype), b_hid.to(compute_dtype)
        w_out, b_out = w_out.to(compute_dtype), b_out.to(compute_dtype)
    else:
        x_bc = x_bc_in
        normals = normals_in

    # Single-pass exact forward-mode JVP propagation along boundary normals
    z = F.linear(x_bc, w_in, b_in)
    dz = F.linear(normals, w_in)
    h, dh_act = _act_and_deriv(z, activation)
    dh = dh_act * dz

    for idx in range(w_hid.shape[0]):
        z = F.linear(h, w_hid[idx], b_hid[idx])
        dz = F.linear(dh, w_hid[idx])
        h, dh_act = _act_and_deriv(z, activation)
        dh = dh_act * dz

    u = F.linear(h, w_out, b_out)
    du_dn = F.linear(dh, w_out)
    if robin_alpha != 0.0:
        du_dn = du_dn + float(robin_alpha) * u

    return u.to(out_dtype).contiguous(), du_dn.to(out_dtype).contiguous()


def normal_derivative_boundary(
    x_bc: torch.Tensor,
    normals: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    robin_alpha: float = 0.0,
    activation: str = "tanh",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Plain CANN-Bench golden."""
    return _core(x_bc, normals, w_in, b_in, w_hid, b_hid, w_out, b_out, robin_alpha, activation, None)


def normal_derivative_boundary_oracle(
    x_bc: torch.Tensor,
    normals: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    robin_alpha: float = 0.0,
    activation: str = "tanh",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(x_bc, normals, w_in, b_in, w_hid, b_hid, w_out, b_out, robin_alpha, activation, None)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))
    N = int(case_cfg["N"])
    D_in = int(case_cfg["D_in"])
    H = int(case_cfg["H"])
    num_hidden = int(case_cfg.get("num_hidden", 2))
    robin_alpha = float(case_cfg.get("robin_alpha", 0.0))
    activation = str(case_cfg.get("activation", "tanh"))
    vr = case_cfg.get("value_range", [-1.0, 1.0])
    lo, hi = float(vr[0]), float(vr[1])

    x_bc = (torch.rand((N, D_in), generator=g, dtype=torch.float64) * (hi - lo) + lo).to(device=device, dtype=dtype)
    n_raw = torch.randn((N, D_in), generator=g, dtype=torch.float64)
    normals = (n_raw / (torch.linalg.norm(n_raw, dim=1, keepdim=True) + 1e-12)).to(device=device, dtype=dtype)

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
        "x_bc": x_bc,
        "normals": normals,
        "w_in": w_in,
        "b_in": b_in,
        "w_hid": w_hid,
        "b_hid": b_hid,
        "w_out": w_out,
        "b_out": b_out,
        "robin_alpha": robin_alpha,
        "activation": activation,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    u, du_dn = _core(
        inputs["x_bc"],
        inputs["normals"],
        inputs["w_in"],
        inputs["b_in"],
        inputs["w_hid"],
        inputs["b_hid"],
        inputs["w_out"],
        inputs["b_out"],
        float(inputs.get("robin_alpha", 0.0)),
        str(inputs.get("activation", "tanh")),
        compute_dtype,
    )
    return {"u": u, "du_dn": du_dn}


def self_test() -> None:
    # Cross-check forward-mode JVP against reverse-mode autograd.grad on multi-layer MLP
    for act in ("tanh", "sin"):
        for robin in (0.0, 1.5):
            cfg = {"N": 16, "D_in": 3, "H": 12, "num_hidden": 3, "robin_alpha": robin, "activation": act, "seed": 30}
            inp = get_inputs(cfg, dtype=torch.float64)
            u_jvp, du_dn_jvp = normal_derivative_boundary_oracle(
                inp["x_bc"], inp["normals"],
                inp["w_in"], inp["b_in"], inp["w_hid"], inp["b_hid"], inp["w_out"], inp["b_out"],
                robin_alpha=robin, activation=act,
            )
            x_req = inp["x_bc"].clone().requires_grad_(True)
            act_fn = torch.tanh if act == "tanh" else torch.sin
            h = act_fn(F.linear(x_req, inp["w_in"], inp["b_in"]))
            for idx in range(inp["w_hid"].shape[0]):
                h = act_fn(F.linear(h, inp["w_hid"][idx], inp["b_hid"][idx]))
            u_ref = F.linear(h, inp["w_out"], inp["b_out"])
            (grad_x,) = torch.autograd.grad(u_ref.sum(), x_req)
            du_dn_ref = (grad_x * inp["normals"]).sum(dim=1, keepdim=True) + robin * u_ref
            assert (u_jvp - u_ref).abs().max().item() < 1e-13
            assert (du_dn_jvp - du_dn_ref).abs().max().item() < 1e-12

    # Gradcheck wrt all MLP weights
    cfg_gc = {"N": 4, "D_in": 2, "H": 4, "num_hidden": 2, "robin_alpha": 0.7, "activation": "tanh", "seed": 40}
    inp_gc = get_inputs(cfg_gc, dtype=torch.float64)
    params = tuple(inp_gc[k].clone().requires_grad_(True) for k in ("w_in", "b_in", "w_hid", "b_hid", "w_out", "b_out"))
    assert torch.autograd.gradcheck(
        lambda *ps: normal_derivative_boundary_oracle(
            inp_gc["x_bc"], inp_gc["normals"], *ps, robin_alpha=inp_gc["robin_alpha"], activation="tanh"
        )[1],
        params,
        eps=1e-6,
        atol=1e-5,
    )
    print("[PASS] M2-L3-10 normal_derivative_boundary self_test")


if __name__ == "__main__":
    self_test()
