"""Golden reference for M2-L3-02: batched_jacobian_autodiff (v1.0 source-grounded).

Upstream provenance:
  - Repo:   Qewton-Labs/torchphysics
  - Commit: fc2219419686ed717a3e2840c505012f65394ad6
  - File:   src/torchphysics/utils/differentialoperators/differentialoperators.py
  - Symbol: jac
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
) -> tuple[torch.Tensor, torch.Tensor]:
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
        jacobian = _tp_jac(u, x_req, create_graph=need_graph)

    return u.to(out_dtype).contiguous(), jacobian.to(out_dtype).contiguous()


def batched_jacobian_autodiff(
    x: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    activation: str = "tanh",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Plain CANN-Bench golden."""
    return _core(x, w_in, b_in, w_hid, b_hid, w_out, b_out, activation, None)


def batched_jacobian_autodiff_oracle(
    x: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    activation: str = "tanh",
) -> tuple[torch.Tensor, torch.Tensor]:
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
    D_in = int(case_cfg["D_in"])
    D_out = int(case_cfg["D_out"])
    H = int(case_cfg["H"])
    num_hidden = int(case_cfg.get("num_hidden", 2))
    activation = str(case_cfg.get("activation", "tanh"))
    vr = case_cfg.get("value_range", [-1.0, 1.0])
    lo, hi = float(vr[0]), float(vr[1])

    x = (torch.rand((N, D_in), generator=g, dtype=torch.float64) * (hi - lo) + lo).to(device=device, dtype=dtype)
    w_in = (torch.randn((H, D_in), generator=g, dtype=torch.float64) / math.sqrt(D_in)).to(device=device, dtype=dtype)
    b_in = (torch.randn((H,), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)
    L_hid = max(0, num_hidden - 1)
    if L_hid > 0:
        w_hid = (torch.randn((L_hid, H, H), generator=g, dtype=torch.float64) / math.sqrt(H)).to(device=device, dtype=dtype)
        b_hid = (torch.randn((L_hid, H), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)
    else:
        w_hid = torch.empty((0, H, H), device=device, dtype=dtype)
        b_hid = torch.empty((0, H), device=device, dtype=dtype)
    w_out = (torch.randn((D_out, H), generator=g, dtype=torch.float64) / math.sqrt(H)).to(device=device, dtype=dtype)
    b_out = (torch.randn((D_out,), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)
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
    u, jac = _core(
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
    return {"u": u, "jacobian": jac}


def self_test() -> None:
    for act in ("tanh", "sin"):
        cfg = {"N": 12, "D_in": 3, "D_out": 4, "H": 8, "num_hidden": 1, "activation": act, "seed": 22}
        inp = get_inputs(cfg, dtype=torch.float64)
        u, jac = batched_jacobian_autodiff_oracle(
            inp["x"], inp["w_in"], inp["b_in"], inp["w_hid"], inp["b_hid"], inp["w_out"], inp["b_out"], act
        )
        z = F.linear(inp["x"], inp["w_in"], inp["b_in"])
        if act == "tanh":
            y = torch.tanh(z)
            dy = 1.0 - y * y
        else:
            y = torch.sin(z)
            dy = torch.cos(z)
        u_analytic = F.linear(y, inp["w_out"], inp["b_out"])
        jac_analytic = torch.einsum("oh,nh,hd->nod", inp["w_out"], dy, inp["w_in"])
        assert (u - u_analytic).abs().max().item() < 1e-13
        err = (jac - jac_analytic).abs().max().item()
        assert err < 1e-12, f"Analytical Jacobian mismatch for {act}: max_err={err}"

    cfg_gc = {"N": 4, "D_in": 2, "D_out": 3, "H": 4, "num_hidden": 2, "activation": "tanh", "seed": 34}
    inp_gc = get_inputs(cfg_gc, dtype=torch.float64)
    params = tuple(inp_gc[k].clone().requires_grad_(True) for k in ("w_in", "b_in", "w_hid", "b_hid", "w_out", "b_out"))
    assert torch.autograd.gradcheck(
        lambda *ps: batched_jacobian_autodiff_oracle(inp_gc["x"], *ps, "tanh")[1],
        params,
        eps=1e-6,
        atol=1e-5,
    )
    print("[PASS] M2-L3-02 batched_jacobian_autodiff self_test")


if __name__ == "__main__":
    self_test()
