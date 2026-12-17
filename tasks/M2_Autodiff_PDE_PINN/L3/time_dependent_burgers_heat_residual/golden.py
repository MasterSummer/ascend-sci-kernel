"""Golden reference for M2-L3-07: time_dependent_burgers_heat_residual.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Supports packed tensor signature (xt, w_in, b_in, w_hid, b_hid, w_out, b_out)
for 100% CANN-Bench proto.yaml compatibility, plus legacy list inputs in golden_forward.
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
    alpha: float,
    activation: str,
    compute_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_dtype = xt_in.dtype
    if compute_dtype is not None:
        xt = xt_in.to(compute_dtype)
        w_in, b_in = w_in.to(compute_dtype), b_in.to(compute_dtype)
        w_hid, b_hid = w_hid.to(compute_dtype), b_hid.to(compute_dtype)
        w_out, b_out = w_out.to(compute_dtype), b_out.to(compute_dtype)
    else:
        xt = xt_in

    need_graph = any(p.requires_grad for p in (w_in, b_in, w_hid, b_hid, w_out, b_out)) or xt_in.requires_grad
    with torch.enable_grad():
        xt_req = xt if xt.requires_grad else xt.detach().requires_grad_(True)
        u = _mlp_packed(xt_req, w_in, b_in, w_hid, b_hid, w_out, b_out, activation)
        (grads,) = torch.autograd.grad(u.sum(), xt_req, create_graph=True, retain_graph=True)
        u_x = grads[:, 0:1]
        u_t = grads[:, 1:2]
        (grads2,) = torch.autograd.grad(u_x.sum(), xt_req, create_graph=need_graph, retain_graph=True)
        u_xx = grads2[:, 0:1]
        residual = u_t + float(alpha) * u * u_x - float(nu) * u_xx

    return u.to(out_dtype).contiguous(), residual.to(out_dtype).contiguous()


def time_dependent_burgers_heat_residual(
    xt: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    nu: float = 0.01 / math.pi,
    alpha: float = 1.0,
    activation: str = "tanh",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Plain CANN-Bench golden."""
    return _core(xt, w_in, b_in, w_hid, b_hid, w_out, b_out, nu, alpha, activation, None)


def time_dependent_burgers_heat_residual_oracle(
    xt: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    nu: float = 0.01 / math.pi,
    alpha: float = 1.0,
    activation: str = "tanh",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(xt, w_in, b_in, w_hid, b_hid, w_out, b_out, nu, alpha, activation, None)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))
    N = int(case_cfg["N"])
    H = int(case_cfg["H"])
    num_hidden = int(case_cfg.get("num_hidden", 3))
    nu = float(case_cfg.get("nu", 0.01 / math.pi))
    alpha = float(case_cfg.get("alpha", 1.0))
    activation = str(case_cfg.get("activation", "tanh"))
    vr = case_cfg.get("value_range", [-1.0, 1.0])
    lo, hi = float(vr[0]), float(vr[1])

    x_coord = torch.rand((N, 1), generator=g, dtype=torch.float64) * (hi - lo) + lo
    t_coord = torch.rand((N, 1), generator=g, dtype=torch.float64)
    xt = torch.cat((x_coord, t_coord), dim=1).to(device=device, dtype=dtype)

    w_in = (torch.randn((H, 2), generator=g, dtype=torch.float64) / math.sqrt(2)).to(device=device, dtype=dtype)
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
        "xt": xt,
        "w_in": w_in,
        "b_in": b_in,
        "w_hid": w_hid,
        "b_hid": b_hid,
        "w_out": w_out,
        "b_out": b_out,
        "nu": nu,
        "alpha": alpha,
        "activation": activation,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    if "weights" in inputs and "w_in" not in inputs:
        ws, bs = inputs["weights"], inputs["biases"]
        w_in, b_in = ws[0], bs[0]
        w_out, b_out = ws[-1], bs[-1]
        if len(ws) > 2:
            w_hid = torch.stack(ws[1:-1], dim=0)
            b_hid = torch.stack(bs[1:-1], dim=0)
        else:
            H = w_in.shape[0]
            w_hid = torch.empty((0, H, H), device=w_in.device, dtype=w_in.dtype)
            b_hid = torch.empty((0, H), device=w_in.device, dtype=w_in.dtype)
    else:
        w_in, b_in = inputs["w_in"], inputs["b_in"]
        w_hid, b_hid = inputs["w_hid"], inputs["b_hid"]
        w_out, b_out = inputs["w_out"], inputs["b_out"]

    u, residual = _core(
        inputs["xt"],
        w_in,
        b_in,
        w_hid,
        b_hid,
        w_out,
        b_out,
        float(inputs.get("nu", 0.01 / math.pi)),
        float(inputs.get("alpha", 1.0)),
        str(inputs.get("activation", "tanh")),
        compute_dtype,
    )
    return {"u": u, "residual": residual}


def self_test() -> None:
    nu, c, a = 0.25, 0.6, 0.8
    k = a / (2.0 * nu)
    w_in = torch.tensor([[k, -k * c]], dtype=torch.float64)
    b_in = torch.tensor([0.0], dtype=torch.float64)
    w_hid = torch.empty((0, 1, 1), dtype=torch.float64)
    b_hid = torch.empty((0, 1), dtype=torch.float64)
    w_out = torch.tensor([[-a]], dtype=torch.float64)
    b_out = torch.tensor([c], dtype=torch.float64)

    g = torch.Generator(device="cpu").manual_seed(77)
    xt = torch.rand((64, 2), generator=g, dtype=torch.float64) * 2.0 - 1.0
    _, res = time_dependent_burgers_heat_residual_oracle(
        xt, w_in, b_in, w_hid, b_hid, w_out, b_out, nu=nu, alpha=1.0, activation="tanh"
    )
    assert res.abs().max().item() < 1e-13, f"Exact Burgers traveling-wave residual non-zero: {res.abs().max().item()}"

    cfg_gc = {"N": 4, "H": 4, "num_hidden": 2, "nu": 0.1, "alpha": 1.0, "activation": "tanh", "seed": 55}
    inp_gc = get_inputs(cfg_gc, dtype=torch.float64)
    params = tuple(inp_gc[k].clone().requires_grad_(True) for k in ("w_in", "b_in", "w_hid", "b_hid", "w_out", "b_out"))
    assert torch.autograd.gradcheck(
        lambda *ps: time_dependent_burgers_heat_residual_oracle(
            inp_gc["xt"], *ps, nu=inp_gc["nu"], alpha=inp_gc["alpha"], activation="tanh"
        )[1],
        params,
        eps=1e-6,
        atol=1e-5,
    )
    print("[PASS] M2-L3-07 time_dependent_burgers_heat_residual self_test")


if __name__ == "__main__":
    self_test()
