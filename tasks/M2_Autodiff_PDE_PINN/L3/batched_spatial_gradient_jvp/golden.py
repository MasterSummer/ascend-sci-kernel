"""Golden reference for M2-L3-09: batched_spatial_gradient_jvp (v1.0 source-grounded).

Upstream provenance:
  - Repo:   Qewton-Labs/torchphysics
  - Commit: fc2219419686ed717a3e2840c505012f65394ad6
  - File:   src/torchphysics/utils/differentialoperators/differentialoperators.py
  - Symbol: grad (with directional projection v . grad matching normal_derivative)
  - License: Apache-2.0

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


def _tp_grad(
    model_out: torch.Tensor,
    vari: torch.Tensor,
    create_graph: bool,
) -> torch.Tensor:
    """Faithful extraction of Qewton-Labs/torchphysics differentialoperators.grad."""
    new_grad = torch.autograd.grad(
        model_out.sum(),
        vari,
        create_graph=create_graph,
        retain_graph=create_graph,
    )[0]
    return new_grad


def _core(
    x_in: torch.Tensor,
    v_in: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    activation: str,
    compute_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out_dtype = x_in.dtype
    if compute_dtype is not None:
        x = x_in.to(compute_dtype)
        v = v_in.to(compute_dtype)
        w_in, b_in = w_in.to(compute_dtype), b_in.to(compute_dtype)
        w_hid, b_hid = w_hid.to(compute_dtype), b_hid.to(compute_dtype)
        w_out, b_out = w_out.to(compute_dtype), b_out.to(compute_dtype)
    else:
        x = x_in
        v = v_in

    need_graph = any(p.requires_grad for p in (w_in, b_in, w_hid, b_hid, w_out, b_out)) or x_in.requires_grad
    with torch.enable_grad():
        x_req = x if x.requires_grad else x.detach().requires_grad_(True)
        u = _mlp_packed(x_req, w_in, b_in, w_hid, b_hid, w_out, b_out, activation)
        grad_u = _tp_grad(u, x_req, create_graph=need_graph)
        jvp = (grad_u * v).sum(dim=-1, keepdim=True)

    return (
        u.to(out_dtype).contiguous(),
        grad_u.to(out_dtype).contiguous(),
        jvp.to(out_dtype).contiguous(),
    )


def batched_spatial_gradient_jvp(
    x: torch.Tensor,
    v: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    activation: str = "tanh",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Plain CANN-Bench golden."""
    return _core(x, v, w_in, b_in, w_hid, b_hid, w_out, b_out, activation, None)


def batched_spatial_gradient_jvp_oracle(
    x: torch.Tensor,
    v: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    activation: str = "tanh",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(x, v, w_in, b_in, w_hid, b_hid, w_out, b_out, activation, None)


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
    activation = str(case_cfg.get("activation", "tanh"))
    vr = case_cfg.get("value_range", [-1.0, 1.0])
    lo, hi = float(vr[0]), float(vr[1])

    x = (torch.rand((N, D_in), generator=g, dtype=torch.float64) * (hi - lo) + lo).to(device=device, dtype=dtype)
    v = torch.randn((N, D_in), generator=g, dtype=torch.float64).to(device=device, dtype=dtype)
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
        "x": x,
        "v": v,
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
    u, grad_u, jvp = _core(
        inputs["x"],
        inputs["v"],
        inputs["w_in"],
        inputs["b_in"],
        inputs["w_hid"],
        inputs["b_hid"],
        inputs["w_out"],
        inputs["b_out"],
        str(inputs.get("activation", "tanh")),
        compute_dtype,
    )
    return {"u": u, "grad_u": grad_u, "jvp": jvp}


def self_test() -> None:
    for act in ("tanh", "sin"):
        cfg = {"N": 16, "D_in": 3, "H": 8, "num_hidden": 1, "activation": act, "seed": 29}
        inp = get_inputs(cfg, dtype=torch.float64)
        u, grad_u, jvp = batched_spatial_gradient_jvp_oracle(
            inp["x"], inp["v"], inp["w_in"], inp["b_in"], inp["w_hid"], inp["b_hid"], inp["w_out"], inp["b_out"], act
        )
        z = F.linear(inp["x"], inp["w_in"], inp["b_in"])
        dy = (1.0 - torch.tanh(z) ** 2) if act == "tanh" else torch.cos(z)
        grad_ref = (dy * inp["w_out"][0].unsqueeze(0)) @ inp["w_in"]
        jvp_ref = (grad_ref * inp["v"]).sum(dim=1, keepdim=True)
        assert (grad_u - grad_ref).abs().max().item() < 1e-12
        assert (jvp - jvp_ref).abs().max().item() < 1e-12

    # Cross-check JVP with central finite differences on multi-layer MLP
    cfg_fd = {"N": 8, "D_in": 4, "H": 12, "num_hidden": 3, "activation": "tanh", "seed": 31}
    inp_fd = get_inputs(cfg_fd, dtype=torch.float64)
    _, _, jvp_exact = batched_spatial_gradient_jvp_oracle(
        inp_fd["x"], inp_fd["v"], inp_fd["w_in"], inp_fd["b_in"], inp_fd["w_hid"], inp_fd["b_hid"], inp_fd["w_out"], inp_fd["b_out"], "tanh"
    )
    eps = 1e-6
    u_p = _mlp_packed(inp_fd["x"] + eps * inp_fd["v"], inp_fd["w_in"], inp_fd["b_in"], inp_fd["w_hid"], inp_fd["b_hid"], inp_fd["w_out"], inp_fd["b_out"], "tanh")
    u_m = _mlp_packed(inp_fd["x"] - eps * inp_fd["v"], inp_fd["w_in"], inp_fd["b_in"], inp_fd["w_hid"], inp_fd["b_hid"], inp_fd["w_out"], inp_fd["b_out"], "tanh")
    jvp_fd = (u_p - u_m) / (2.0 * eps)
    assert (jvp_exact - jvp_fd).abs().max().item() < 1e-9

    # Gradcheck wrt weights
    cfg_gc = {"N": 4, "D_in": 2, "H": 4, "num_hidden": 2, "activation": "tanh", "seed": 39}
    inp_gc = get_inputs(cfg_gc, dtype=torch.float64)
    params = tuple(inp_gc[k].clone().requires_grad_(True) for k in ("w_in", "b_in", "w_hid", "b_hid", "w_out", "b_out"))
    assert torch.autograd.gradcheck(
        lambda *ps: batched_spatial_gradient_jvp_oracle(inp_gc["x"], inp_gc["v"], *ps, "tanh")[2],
        params,
        eps=1e-6,
        atol=1e-5,
    )
    print("[PASS] M2-L3-09 batched_spatial_gradient_jvp self_test")


if __name__ == "__main__":
    self_test()
