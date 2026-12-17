"""Golden reference for M2-L3-07: time_dependent_burgers_heat_residual.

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
    H = int(case_cfg["H"])
    num_hidden = int(case_cfg.get("num_hidden", 3))
    nu = float(case_cfg.get("nu", 0.01 / math.pi))
    alpha = float(case_cfg.get("alpha", 1.0))
    activation = str(case_cfg.get("activation", "tanh"))
    vr = case_cfg.get("value_range", [-1.0, 1.0])
    lo, hi = float(vr[0]), float(vr[1])

    # x in [lo, hi], t in [0, 1]
    x_coord = torch.rand((N, 1), generator=g, dtype=torch.float64) * (hi - lo) + lo
    t_coord = torch.rand((N, 1), generator=g, dtype=torch.float64)
    xt = torch.cat((x_coord, t_coord), dim=1).to(device=device, dtype=dtype)

    dims = [2] + [H] * num_hidden + [1]
    weights: list[torch.Tensor] = []
    biases: list[torch.Tensor] = []
    for d_in, d_out in zip(dims[:-1], dims[1:]):
        scale = 1.0 / math.sqrt(d_in)
        w = (torch.randn((d_out, d_in), generator=g, dtype=torch.float64) * scale).to(device=device, dtype=dtype)
        b = (torch.randn((d_out,), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)
        weights.append(w)
        biases.append(b)
    return {
        "xt": xt,
        "weights": weights,
        "biases": biases,
        "nu": nu,
        "alpha": alpha,
        "activation": activation,
    }


def _mlp_scalar(
    xt: torch.Tensor,
    weights: list[torch.Tensor],
    biases: list[torch.Tensor],
    activation: str,
) -> torch.Tensor:
    h = xt
    act_fn = torch.tanh if activation == "tanh" else torch.sin
    for w, b in zip(weights[:-1], biases[:-1]):
        h = act_fn(F.linear(h, w, b))
    return F.linear(h, weights[-1], biases[-1])


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    xt_in: torch.Tensor = inputs["xt"]
    weights_in: list[torch.Tensor] = inputs["weights"]
    biases_in: list[torch.Tensor] = inputs["biases"]
    nu = float(inputs.get("nu", 0.01 / math.pi))
    alpha = float(inputs.get("alpha", 1.0))
    activation: str = inputs.get("activation", "tanh")
    out_dtype = xt_in.dtype

    if compute_dtype is not None:
        xt = xt_in.to(compute_dtype)
        weights = [w.to(compute_dtype) for w in weights_in]
        biases = [b.to(compute_dtype) for b in biases_in]
    else:
        xt, weights, biases = xt_in, weights_in, biases_in

    need_graph = any(p.requires_grad for p in (*weights, *biases)) or xt_in.requires_grad
    with torch.enable_grad():
        xt_req = xt if xt.requires_grad else xt.detach().requires_grad_(True)
        u = _mlp_scalar(xt_req, weights, biases, activation)  # [N, 1]
        (grads,) = torch.autograd.grad(u.sum(), xt_req, create_graph=True, retain_graph=True)
        u_x = grads[:, 0:1]
        u_t = grads[:, 1:2]
        (grads2,) = torch.autograd.grad(
            u_x.sum(), xt_req, create_graph=need_graph, retain_graph=True
        )
        u_xx = grads2[:, 0:1]
        residual = u_t + alpha * u * u_x - nu * u_xx

    return {"u": u.to(out_dtype), "residual": residual.to(out_dtype)}


def self_test() -> None:
    # 1. Exact analytical traveling-wave solution of 1D viscous Burgers equation!
    # u(x, t) = c - a * tanh( (a / (2*nu)) * (x - c*t) ) satisfies:
    # u_t + u * u_x - nu * u_xx == 0 identically!
    # This is represented EXACTLY by a 1-hidden-layer tanh MLP with H=1!
    nu = 0.25
    c = 0.6
    a = 0.8
    k = a / (2.0 * nu)
    W0 = torch.tensor([[k, -k * c]], dtype=torch.float64)   # [1, 2]
    b0 = torch.tensor([0.0], dtype=torch.float64)           # [1]
    W1 = torch.tensor([[-a]], dtype=torch.float64)          # [1, 1]
    b1 = torch.tensor([c], dtype=torch.float64)             # [1]

    g = torch.Generator(device="cpu").manual_seed(77)
    xt = torch.rand((64, 2), generator=g, dtype=torch.float64) * 2.0 - 1.0
    out = golden_forward(
        {"xt": xt, "weights": [W0, W1], "biases": [b0, b1], "nu": nu, "alpha": 1.0, "activation": "tanh"},
        compute_dtype=torch.float64,
    )
    max_res = out["residual"].abs().max().item()
    assert max_res < 1e-13, f"Exact Burgers traveling-wave residual non-zero: {max_res}"

    # 2. Parameter backward gradcheck (end-to-end training gradient correctness)
    cfg_gc = {"N": 4, "H": 4, "num_hidden": 2, "nu": 0.1, "alpha": 1.0, "activation": "tanh", "seed": 55}
    inp_gc = get_inputs(cfg_gc, dtype=torch.float64)
    ws = [w.clone().requires_grad_(True) for w in inp_gc["weights"]]
    bs = [b.clone().requires_grad_(True) for b in inp_gc["biases"]]
    n_w = len(ws)

    def fn(*params: torch.Tensor) -> torch.Tensor:
        return golden_forward(
            {
                "xt": inp_gc["xt"],
                "weights": list(params[:n_w]),
                "biases": list(params[n_w:]),
                "nu": inp_gc["nu"],
                "alpha": inp_gc["alpha"],
                "activation": "tanh",
            },
            compute_dtype=torch.float64,
        )["residual"]

    assert torch.autograd.gradcheck(fn, tuple(ws + bs), eps=1e-6, atol=1e-5)
    print("[PASS] M2-L3-07 time_dependent_burgers_heat_residual self_test")


if __name__ == "__main__":
    self_test()
