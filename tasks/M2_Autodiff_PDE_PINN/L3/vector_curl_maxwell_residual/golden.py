"""Golden reference for M2-L3-05: vector_curl_maxwell_residual (v1.0 source-grounded).

Upstream provenance:
  - Repo:   Qewton-Labs/torchphysics
  - Commit: fc2219419686ed717a3e2840c505012f65394ad6
  - File:   src/torchphysics/utils/differentialoperators/differentialoperators.py
  - Symbol: rot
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


def _tp_rot(
    model_out: torch.Tensor,
    vari: torch.Tensor,
    create_graph: bool,
) -> torch.Tensor:
    """Faithful extraction of Qewton-Labs/torchphysics differentialoperators.rot.

    Uses torch.stack instead of un-typed CPU torch.zeros to preserve device, dtype,
    and higher-order autograd graph.
    """
    jacobian = _tp_jac(model_out, vari, create_graph=create_graph)
    c0 = jacobian[..., 2, 1] - jacobian[..., 1, 2]
    c1 = jacobian[..., 0, 2] - jacobian[..., 2, 0]
    c2 = jacobian[..., 1, 0] - jacobian[..., 0, 1]
    return torch.stack((c0, c1, c2), dim=-1)


def _core(
    x_in: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    omega: float,
    mu: float,
    eps: float,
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
    k2 = float(omega) * float(omega) * float(mu) * float(eps)
    with torch.enable_grad():
        x_req = x if x.requires_grad else x.detach().requires_grad_(True)
        E = _mlp_packed(x_req, w_in, b_in, w_hid, b_hid, w_out, b_out, activation)
        curl_E = _tp_rot(E, x_req, create_graph=True)
        curl_curl_E = _tp_rot(curl_E, x_req, create_graph=need_graph)
        maxwell_res = curl_curl_E - k2 * E

    return (
        E.to(out_dtype).contiguous(),
        curl_E.to(out_dtype).contiguous(),
        maxwell_res.to(out_dtype).contiguous(),
    )


def vector_curl_maxwell_residual(
    x: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    omega: float = 1.0,
    mu: float = 1.0,
    eps: float = 1.0,
    activation: str = "sin",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Plain CANN-Bench golden."""
    return _core(x, w_in, b_in, w_hid, b_hid, w_out, b_out, omega, mu, eps, activation, None)


def vector_curl_maxwell_residual_oracle(
    x: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    omega: float = 1.0,
    mu: float = 1.0,
    eps: float = 1.0,
    activation: str = "sin",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(x, w_in, b_in, w_hid, b_hid, w_out, b_out, omega, mu, eps, activation, None)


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
    num_hidden = int(case_cfg.get("num_hidden", 2))
    omega = float(case_cfg.get("omega", 1.0))
    mu = float(case_cfg.get("mu", 1.0))
    eps = float(case_cfg.get("eps", 1.0))
    activation = str(case_cfg.get("activation", "sin"))
    vr = case_cfg.get("value_range", [-1.0, 1.0])
    lo, hi = float(vr[0]), float(vr[1])

    x = (torch.rand((N, 3), generator=g, dtype=torch.float64) * (hi - lo) + lo).to(device=device, dtype=dtype)
    w_in = (torch.randn((H, 3), generator=g, dtype=torch.float64) / math.sqrt(3)).to(device=device, dtype=dtype)
    b_in = (torch.randn((H,), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)
    L_hid = max(0, num_hidden - 1)
    if L_hid > 0:
        w_hid = (torch.randn((L_hid, H, H), generator=g, dtype=torch.float64) / math.sqrt(H)).to(device=device, dtype=dtype)
        b_hid = (torch.randn((L_hid, H), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)
    else:
        w_hid = torch.empty((0, H, H), device=device, dtype=dtype)
        b_hid = torch.empty((0, H), device=device, dtype=dtype)
    w_out = (torch.randn((3, H), generator=g, dtype=torch.float64) / math.sqrt(H)).to(device=device, dtype=dtype)
    b_out = (torch.randn((3,), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)
    return {
        "x": x,
        "w_in": w_in,
        "b_in": b_in,
        "w_hid": w_hid,
        "b_hid": b_hid,
        "w_out": w_out,
        "b_out": b_out,
        "omega": omega,
        "mu": mu,
        "eps": eps,
        "activation": activation,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    E, curl_E, maxwell_res = _core(
        inputs["x"],
        inputs["w_in"],
        inputs["b_in"],
        inputs["w_hid"],
        inputs["b_hid"],
        inputs["w_out"],
        inputs["b_out"],
        float(inputs.get("omega", 1.0)),
        float(inputs.get("mu", 1.0)),
        float(inputs.get("eps", 1.0)),
        str(inputs.get("activation", "sin")),
        compute_dtype,
    )
    return {"E": E, "curl_E": curl_E, "maxwell_res": maxwell_res}


def self_test() -> None:
    # Exact transverse electromagnetic plane wave: E(x) = p * sin(k . x), k . p = 0, |k|^2 = omega^2 * mu * eps
    k_vec = torch.tensor([1.0, 2.0, -2.0], dtype=torch.float64)  # |k|^2 = 9
    p_vec = torch.tensor([2.0, -1.0, 0.0], dtype=torch.float64)  # k . p = 0
    omega, mu, eps = 3.0, 1.0, 1.0
    w_in = k_vec.unsqueeze(0)  # [1, 3]
    b_in = torch.tensor([0.3], dtype=torch.float64)
    w_hid = torch.empty((0, 1, 1), dtype=torch.float64)
    b_hid = torch.empty((0, 1), dtype=torch.float64)
    w_out = p_vec.unsqueeze(1)  # [3, 1]
    b_out = torch.zeros((3,), dtype=torch.float64)

    g = torch.Generator(device="cpu").manual_seed(25)
    x = torch.rand((32, 3), generator=g, dtype=torch.float64) * 2.0 - 1.0
    E, curl_E, res = vector_curl_maxwell_residual_oracle(
        x, w_in, b_in, w_hid, b_hid, w_out, b_out, omega=omega, mu=mu, eps=eps, activation="sin"
    )
    phase = x @ k_vec + 0.3
    k_cross_p = torch.linalg.cross(k_vec, p_vec)
    curl_ref = torch.cos(phase).unsqueeze(1) * k_cross_p.unsqueeze(0)
    assert (curl_E - curl_ref).abs().max().item() < 1e-13
    assert res.abs().max().item() < 1e-12, f"Exact plane wave Maxwell residual non-zero: {res.abs().max().item()}"

    # Gradcheck wrt weights
    cfg_gc = {"N": 4, "H": 4, "num_hidden": 2, "omega": 1.5, "mu": 1.1, "eps": 0.9, "activation": "tanh", "seed": 37}
    inp_gc = get_inputs(cfg_gc, dtype=torch.float64)
    params = tuple(inp_gc[k].clone().requires_grad_(True) for k in ("w_in", "b_in", "w_hid", "b_hid", "w_out", "b_out"))
    assert torch.autograd.gradcheck(
        lambda *ps: vector_curl_maxwell_residual_oracle(
            inp_gc["x"], *ps, omega=inp_gc["omega"], mu=inp_gc["mu"], eps=inp_gc["eps"], activation="tanh"
        )[2],
        params,
        eps=1e-6,
        atol=1e-5,
    )
    print("[PASS] M2-L3-05 vector_curl_maxwell_residual self_test")


if __name__ == "__main__":
    self_test()
