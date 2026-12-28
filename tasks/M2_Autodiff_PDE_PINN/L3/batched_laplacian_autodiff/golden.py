"""Golden reference for M2-L3-01: batched_laplacian_autodiff (v1.0 source-grounded).

Upstream provenance:
  - Repo:   Qewton-Labs/torchphysics
  - Commit: fc2219419686ed717a3e2840c505012f65394ad6
  - File:   src/torchphysics/utils/differentialoperators/differentialoperators.py
  - Symbol: laplacian
  - License: Apache-2.0

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Supports packed tensor signature (x, w_in, b_in, w_hid, b_hid, w_out, b_out)
for 100% CANN-Bench proto.yaml compatibility, plus legacy list inputs in golden_forward.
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


def _tp_laplacian(
    model_out: torch.Tensor,
    vari: torch.Tensor,
    create_graph: bool,
) -> torch.Tensor:
    """Faithful extraction of Qewton-Labs/torchphysics differentialoperators.laplacian.

    Preserves model_out.dtype (fixing upstream torch.zeros default-dtype truncation in FP64)
    and uses out-of-place accumulation to keep the higher-order autograd graph intact.
    """
    laplacian = torch.zeros((*model_out.shape[:-1], 1), device=model_out.device, dtype=model_out.dtype)
    grad = torch.autograd.grad(model_out.sum(), vari, create_graph=True, retain_graph=True)[0]
    if grad.grad_fn is None:
        return laplacian
    for i in range(vari.shape[-1]):
        d2u = torch.autograd.grad(
            grad.narrow(-1, i, 1).sum(),
            vari,
            create_graph=create_graph,
            retain_graph=True,
        )[0]
        laplacian = laplacian + d2u.narrow(-1, i, 1)
    return laplacian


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
        lap = _tp_laplacian(u, x_req, create_graph=need_graph)

    return u.to(out_dtype).contiguous(), lap.to(out_dtype).contiguous()


def batched_laplacian_autodiff(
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


def batched_laplacian_autodiff_oracle(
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
    w_out = (torch.randn((1, H), generator=g, dtype=torch.float64) / math.sqrt(H)).to(device=device, dtype=dtype)
    b_out = (torch.randn((1,), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)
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
    if "weights" in inputs and "w_in" not in inputs:
        ws = inputs["weights"]
        bs = inputs["biases"]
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

    u, lap = _core(
        inputs["x"],
        w_in,
        b_in,
        w_hid,
        b_hid,
        w_out,
        b_out,
        str(inputs.get("activation", "tanh")),
        compute_dtype,
    )
    return {"u": u, "laplacian": lap}


def self_test() -> None:
    for act in ("tanh", "sin"):
        cfg = {"N": 16, "D_in": 3, "H": 8, "num_hidden": 1, "activation": act, "seed": 21}
        inp = get_inputs(cfg, dtype=torch.float64)
        u, lap = batched_laplacian_autodiff_oracle(
            inp["x"], inp["w_in"], inp["b_in"], inp["w_hid"], inp["b_hid"], inp["w_out"], inp["b_out"], act
        )
        z = F.linear(inp["x"], inp["w_in"], inp["b_in"])
        if act == "tanh":
            y = torch.tanh(z)
            d2y = -2.0 * y * (1.0 - y * y)
        else:
            d2y = -torch.sin(z)
        w0_norm2 = (inp["w_in"] * inp["w_in"]).sum(dim=1)
        lap_analytic = (d2y * (inp["w_out"][0] * w0_norm2)).sum(dim=1, keepdim=True)
        err = (lap - lap_analytic).abs().max().item()
        assert err < 1e-12, f"Analytical Laplacian mismatch for {act}: max_err={err}"

    cfg_gc = {"N": 4, "D_in": 2, "H": 4, "num_hidden": 2, "activation": "tanh", "seed": 33}
    inp_gc = get_inputs(cfg_gc, dtype=torch.float64)
    params = tuple(inp_gc[k].clone().requires_grad_(True) for k in ("w_in", "b_in", "w_hid", "b_hid", "w_out", "b_out"))
    assert torch.autograd.gradcheck(
        lambda *ps: batched_laplacian_autodiff_oracle(inp_gc["x"], *ps, "tanh")[1],
        params,
        eps=1e-6,
        atol=1e-5,
    )
    print("[PASS] M2-L3-01 batched_laplacian_autodiff self_test")


if __name__ == "__main__":
    self_test()
