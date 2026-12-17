"""Golden reference for M2-L3-01: batched_laplacian_autodiff.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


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
    dims = [D_in] + [H] * num_hidden + [1]
    weights: list[torch.Tensor] = []
    biases: list[torch.Tensor] = []
    for d_in, d_out in zip(dims[:-1], dims[1:]):
        scale = 1.0 / math.sqrt(d_in)
        w = (torch.randn((d_out, d_in), generator=g, dtype=torch.float64) * scale).to(device=device, dtype=dtype)
        b = (torch.randn((d_out,), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)
        weights.append(w)
        biases.append(b)
    return {"x": x, "weights": weights, "biases": biases, "activation": activation}


def _mlp_scalar(
    x: torch.Tensor,
    weights: list[torch.Tensor],
    biases: list[torch.Tensor],
    activation: str,
) -> torch.Tensor:
    h = x
    act_fn = torch.tanh if activation == "tanh" else torch.sin
    for w, b in zip(weights[:-1], biases[:-1]):
        h = act_fn(F.linear(h, w, b))
    return F.linear(h, weights[-1], biases[-1])


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    x_in: torch.Tensor = inputs["x"]
    weights_in: list[torch.Tensor] = inputs["weights"]
    biases_in: list[torch.Tensor] = inputs["biases"]
    activation: str = inputs.get("activation", "tanh")
    out_dtype = x_in.dtype

    if compute_dtype is not None:
        x = x_in.to(compute_dtype)
        weights = [w.to(compute_dtype) for w in weights_in]
        biases = [b.to(compute_dtype) for b in biases_in]
    else:
        x, weights, biases = x_in, weights_in, biases_in

    # Ensure x participates in autograd graph even during no-grad forward evaluation
    with torch.enable_grad():
        x_req = x if x.requires_grad else x.detach().requires_grad_(True)
        u = _mlp_scalar(x_req, weights, biases, activation)  # [N, 1]
        (du_dx,) = torch.autograd.grad(
            u.sum(), x_req, create_graph=True, retain_graph=True
        )  # [N, D]

        lap = torch.zeros_like(u)
        for d in range(x_req.shape[1]):
            (d2u_dxd,) = torch.autograd.grad(
                du_dx[:, d].sum(),
                x_req,
                create_graph=any(p.requires_grad for p in (*weights, *biases)) or x_in.requires_grad,
                retain_graph=True,
            )
            lap = lap + d2u_dxd[:, d : d + 1]

    return {"u": u.to(out_dtype), "laplacian": lap.to(out_dtype)}


def self_test() -> None:
    # 1. Analytical closed-form check for a 1-hidden-layer network:
    # u(x) = sum_k c_k * sigma(w_k . x + b_k) + b_out
    # Delta u(x) = sum_k c_k * sigma''(z_k) * ||w_k||^2
    for act in ("tanh", "sin"):
        cfg = {"N": 16, "D_in": 3, "H": 8, "num_hidden": 1, "activation": act, "seed": 21}
        inp = get_inputs(cfg, dtype=torch.float64)
        out = golden_forward(inp, compute_dtype=torch.float64)

        x = inp["x"]
        W0, W1 = inp["weights"]
        b0, b1 = inp["biases"]
        z = F.linear(x, W0, b0)  # [N, H]
        if act == "tanh":
            y = torch.tanh(z)
            d2y = -2.0 * y * (1.0 - y * y)
        else:
            d2y = -torch.sin(z)
        w0_norm2 = (W0 * W0).sum(dim=1)  # [H]
        lap_analytic = (d2y * (W1[0] * w0_norm2)).sum(dim=1, keepdim=True)
        err = (out["laplacian"] - lap_analytic).abs().max().item()
        assert err < 1e-12, f"Analytical Laplacian mismatch for {act}: max_err={err}"

    # 2. Parameter backward gradcheck (critical for real PINN training!)
    cfg_gc = {"N": 4, "D_in": 2, "H": 4, "num_hidden": 2, "activation": "tanh", "seed": 33}
    inp_gc = get_inputs(cfg_gc, dtype=torch.float64)
    ws = [w.clone().requires_grad_(True) for w in inp_gc["weights"]]
    bs = [b.clone().requires_grad_(True) for b in inp_gc["biases"]]
    n_w = len(ws)

    def fn(*params: torch.Tensor) -> torch.Tensor:
        w_list = list(params[:n_w])
        b_list = list(params[n_w:])
        res = golden_forward(
            {"x": inp_gc["x"], "weights": w_list, "biases": b_list, "activation": "tanh"},
            compute_dtype=torch.float64,
        )
        return res["laplacian"]

    assert torch.autograd.gradcheck(fn, tuple(ws + bs), eps=1e-6, atol=1e-5)
    print("[PASS] M2-L3-01 batched_laplacian_autodiff self_test")


if __name__ == "__main__":
    self_test()
