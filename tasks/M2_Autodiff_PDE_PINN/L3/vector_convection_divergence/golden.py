"""Golden reference for M2-L3-03: vector_convection_divergence (v1.0 source-grounded).

Upstream provenance:
  - Repo:   Qewton-Labs/torchphysics
  - Commit: fc2219419686ed717a3e2840c505012f65394ad6
  - File:   src/torchphysics/utils/differentialoperators/differentialoperators.py
  - Symbol: div, convective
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


def _tp_jac(
    model_out: torch.Tensor,
    vari: torch.Tensor,
    create_graph: bool,
) -> torch.Tensor:
    """Faithful extraction of Qewton-Labs/torchphysics differentialoperators.jac."""
    du_rows = []
    for i in range(model_out.shape[-1]):
        du_i = torch.autograd.grad(
            model_out[..., i].sum(),
            vari,
            create_graph=create_graph,
            retain_graph=True,
        )[0]
        du_rows.append(du_i)
    return torch.stack(du_rows, dim=-2)


def _core(
    x_in: torch.Tensor,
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
        w_in, b_in = w_in.to(compute_dtype), b_in.to(compute_dtype)
        w_hid, b_hid = w_hid.to(compute_dtype), b_hid.to(compute_dtype)
        w_out, b_out = w_out.to(compute_dtype), b_out.to(compute_dtype)
    else:
        x = x_in

    need_graph = any(p.requires_grad for p in (w_in, b_in, w_hid, b_hid, w_out, b_out)) or x_in.requires_grad
    with torch.enable_grad():
        x_req = x if x.requires_grad else x.detach().requires_grad_(True)
        u = _mlp_packed(x_req, w_in, b_in, w_hid, b_hid, w_out, b_out, activation)
        # Single Jacobian pass yields both torchphysics.div(u, x) and torchphysics.convective(u, u, x)
        jac = _tp_jac(u, x_req, create_graph=need_graph)  # [N, D, D]
        div_u = torch.diagonal(jac, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True)
        convection = torch.bmm(jac, u.unsqueeze(dim=2)).squeeze(dim=2)

    return (
        u.to(out_dtype).contiguous(),
        div_u.to(out_dtype).contiguous(),
        convection.to(out_dtype).contiguous(),
    )


def vector_convection_divergence(
    x: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    activation: str = "tanh",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Plain CANN-Bench golden."""
    return _core(x, w_in, b_in, w_hid, b_hid, w_out, b_out, activation, None)


def vector_convection_divergence_oracle(
    x: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    activation: str = "tanh",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(x, w_in, b_in, w_hid, b_hid, w_out, b_out, activation, None)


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
    num_hidden = int(case_cfg.get("num_hidden", 2))
    activation = str(case_cfg.get("activation", "tanh"))
    vr = case_cfg.get("value_range", [-1.0, 1.0])
    lo, hi = float(vr[0]), float(vr[1])

    x = (torch.rand((N, D), generator=g, dtype=torch.float64) * (hi - lo) + lo).to(device=device, dtype=dtype)
    w_in = (torch.randn((H, D), generator=g, dtype=torch.float64) / math.sqrt(D)).to(device=device, dtype=dtype)
    b_in = (torch.randn((H,), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)
    L_hid = max(0, num_hidden - 1)
    if L_hid > 0:
        w_hid = (torch.randn((L_hid, H, H), generator=g, dtype=torch.float64) / math.sqrt(H)).to(device=device, dtype=dtype)
        b_hid = (torch.randn((L_hid, H), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)
    else:
        w_hid = torch.empty((0, H, H), device=device, dtype=dtype)
        b_hid = torch.empty((0, H), device=device, dtype=dtype)
    w_out = (torch.randn((D, H), generator=g, dtype=torch.float64) / math.sqrt(H)).to(device=device, dtype=dtype)
    b_out = (torch.randn((D,), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)
    return {
        "x": x,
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
    u, div_u, conv = _core(
        inputs["x"],
        inputs["w_in"],
        inputs["b_in"],
        inputs["w_hid"],
        inputs["b_hid"],
        inputs["w_out"],
        inputs["b_out"],
        str(inputs.get("activation", "tanh")),
        compute_dtype,
    )
    return {"u": u, "div_u": div_u, "convection": conv}


def self_test() -> None:
    # 1. Exact divergence-free 2D shear wave: u = (sin(y), 0) -> div_u = 0, (u.grad)u = 0
    w_in = torch.tensor([[0.0, 1.0]], dtype=torch.float64)
    b_in = torch.tensor([0.0], dtype=torch.float64)
    w_hid = torch.empty((0, 1, 1), dtype=torch.float64)
    b_hid = torch.empty((0, 1), dtype=torch.float64)
    w_out = torch.tensor([[1.0], [0.0]], dtype=torch.float64)
    b_out = torch.tensor([0.0, 0.0], dtype=torch.float64)
    g = torch.Generator(device="cpu").manual_seed(11)
    x_sw = torch.rand((32, 2), generator=g, dtype=torch.float64) * 2.0 - 1.0
    _, div_sw, conv_sw = vector_convection_divergence_oracle(x_sw, w_in, b_in, w_hid, b_hid, w_out, b_out, "sin")
    assert div_sw.abs().max().item() < 1e-14
    assert conv_sw.abs().max().item() < 1e-14

    # 2. General 1-hidden-layer analytical check for tanh and sin
    for act in ("tanh", "sin"):
        cfg = {"N": 16, "D": 3, "H": 8, "num_hidden": 1, "activation": act, "seed": 23}
        inp = get_inputs(cfg, dtype=torch.float64)
        u, div_u, conv = vector_convection_divergence_oracle(
            inp["x"], inp["w_in"], inp["b_in"], inp["w_hid"], inp["b_hid"], inp["w_out"], inp["b_out"], act
        )
        z = F.linear(inp["x"], inp["w_in"], inp["b_in"])
        dy = (1.0 - torch.tanh(z) ** 2) if act == "tanh" else torch.cos(z)
        jac = torch.einsum("oh,nh,hd->nod", inp["w_out"], dy, inp["w_in"])
        div_ref = torch.diagonal(jac, dim1=1, dim2=2).sum(dim=1, keepdim=True)
        conv_ref = torch.einsum("nij,nj->ni", jac, u)
        assert (div_u - div_ref).abs().max().item() < 1e-12
        assert (conv - conv_ref).abs().max().item() < 1e-12

    # 3. Gradcheck wrt weights
    cfg_gc = {"N": 4, "D": 2, "H": 4, "num_hidden": 2, "activation": "tanh", "seed": 35}
    inp_gc = get_inputs(cfg_gc, dtype=torch.float64)
    params = tuple(inp_gc[k].clone().requires_grad_(True) for k in ("w_in", "b_in", "w_hid", "b_hid", "w_out", "b_out"))
    assert torch.autograd.gradcheck(
        lambda *ps: vector_convection_divergence_oracle(inp_gc["x"], *ps, "tanh")[2],
        params,
        eps=1e-6,
        atol=1e-5,
    )
    print("[PASS] M2-L3-03 vector_convection_divergence self_test")


if __name__ == "__main__":
    self_test()
