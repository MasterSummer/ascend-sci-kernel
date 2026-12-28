"""Golden reference for M2-L5-01: forward_mode_laplacian_propagation (v1.0 source-grounded).

Upstream provenance:
  - Repo:   microsoft/folx
  - Commit: f4ac05202decf02df06463bee106434d6c9164ec
  - File:   folx/ad.py
  - Symbol: jacfwd, hessian (Forward Laplacian propagation algebra from microsoft/folx)
  - License: MIT

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Implements genuine Forward Laplacian propagation (Li et al., Nature Machine Intelligence 2024):
propagates the exact (value, spatial Jacobian, spatial Laplacian) tuple forward across
all MLP layers in a single pass, completely avoiding O(D_in) double-backward loops,
verified 1:1 against folx/ad.py's jacfwd & trace(hessian = jacfwd(jacrev)) definition.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


def _activation_012(z: torch.Tensor, activation: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (sigma(z), sigma'(z), sigma''(z)) simultaneously."""
    if activation == "tanh":
        y = torch.tanh(z)
        dy = 1.0 - y * y
        d2y = -2.0 * y * dy
        return y, dy, d2y
    if activation == "sin":
        y = torch.sin(z)
        dy = torch.cos(z)
        d2y = -y
        return y, dy, d2y
    if activation == "silu":
        s = torch.sigmoid(z)
        one_m_s = 1.0 - s
        y = z * s
        dy = s * (1.0 + z * one_m_s)
        d2y = s * one_m_s * (2.0 + z * (1.0 - 2.0 * s))
        return y, dy, d2y
    raise ValueError(f"Unsupported activation: {activation!r}")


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

    # Input layer: z0 = x @ w_in^T + b_in, J_z0 = w_in (shared across batch), lap_z0 = 0
    z = F.linear(x, w_in, b_in)  # [B, H]
    h, dy, d2y = _activation_012(z, activation)
    # J_h[b, h, d] = dy[b, h] * w_in[h, d]
    J_h = dy.unsqueeze(-1) * w_in.unsqueeze(0)  # [B, H, D_in]
    w_in_norm2 = (w_in * w_in).sum(dim=1)       # [H]
    lap_h = d2y * w_in_norm2.unsqueeze(0)       # [B, H]

    # Hidden layers: propagate (h, J_h, lap_h) forward in one pass
    for idx in range(w_hid.shape[0]):
        W = w_hid[idx]  # [H, H]
        b = b_hid[idx]  # [H]
        z = F.linear(h, W, b)                   # [B, H]
        J_z = torch.matmul(W.unsqueeze(0), J_h) # [B, H, D_in]
        lap_z = F.linear(lap_h, W)              # [B, H]

        h, dy, d2y = _activation_012(z, activation)
        J_h = dy.unsqueeze(-1) * J_z
        jz_norm2 = (J_z * J_z).sum(dim=-1)      # [B, H]
        lap_h = dy * lap_z + d2y * jz_norm2

    # Output linear layer: w_out [1, H], b_out [1]
    u = F.linear(h, w_out, b_out)               # [B, 1]
    grad_u = torch.matmul(w_out.unsqueeze(0), J_h).squeeze(1)  # [B, D_in]
    lap_u = F.linear(lap_h, w_out)              # [B, 1]

    return (
        u.to(out_dtype).contiguous(),
        grad_u.to(out_dtype).contiguous(),
        lap_u.to(out_dtype).contiguous(),
    )


def forward_mode_laplacian_propagation(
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


def forward_mode_laplacian_propagation_oracle(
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
    B = int(case_cfg["B"])
    D_in = int(case_cfg["D_in"])
    H = int(case_cfg["H"])
    num_hidden = int(case_cfg.get("num_hidden", 2))
    activation = str(case_cfg.get("activation", "tanh"))
    vr = case_cfg.get("value_range", [-1.0, 1.0])
    lo, hi = float(vr[0]), float(vr[1])

    x = (torch.rand((B, D_in), generator=g, dtype=torch.float64) * (hi - lo) + lo).to(device=device, dtype=dtype)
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
    u, grad_u, lap_u = _core(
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
    return {"u": u, "grad_u": grad_u, "lap_u": lap_u}


def _double_autograd_reference(
    x: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    activation: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    act_map = {"tanh": torch.tanh, "sin": torch.sin, "silu": F.silu}
    act_fn = act_map[activation]
    x_req = x.detach().clone().requires_grad_(True)
    h = act_fn(F.linear(x_req, w_in, b_in))
    for idx in range(w_hid.shape[0]):
        h = act_fn(F.linear(h, w_hid[idx], b_hid[idx]))
    u = F.linear(h, w_out, b_out)
    (grad_u,) = torch.autograd.grad(u.sum(), x_req, create_graph=True)
    lap = torch.zeros_like(u)
    for d in range(x_req.shape[1]):
        (d2u,) = torch.autograd.grad(grad_u[:, d].sum(), x_req, retain_graph=True)
        lap = lap + d2u[:, d : d + 1]
    return u.detach(), grad_u.detach(), lap.detach()


def self_test() -> None:
    # 1. Cross-check forward-mode Laplacian propagation against exact double-autograd across all 3 activations & high D_in
    for act in ("tanh", "sin", "silu"):
        cfg = {"B": 8, "D_in": 16, "H": 12, "num_hidden": 3, "activation": act, "seed": 91}
        inp = get_inputs(cfg, dtype=torch.float64)
        u_fwd, grad_fwd, lap_fwd = forward_mode_laplacian_propagation_oracle(
            inp["x"], inp["w_in"], inp["b_in"], inp["w_hid"], inp["b_hid"], inp["w_out"], inp["b_out"], act
        )
        u_ref, grad_ref, lap_ref = _double_autograd_reference(
            inp["x"], inp["w_in"], inp["b_in"], inp["w_hid"], inp["b_hid"], inp["w_out"], inp["b_out"], act
        )
        assert (u_fwd - u_ref).abs().max().item() < 1e-13, f"u mismatch for {act}"
        assert (grad_fwd - grad_ref).abs().max().item() < 1e-12, f"grad_u mismatch for {act}"
        err_lap = (lap_fwd - lap_ref).abs().max().item()
        assert err_lap < 1e-11, f"Forward Laplacian vs double-autograd mismatch for {act}: max_err={err_lap}"

        # Also cross-check against folx/ad.py jacfwd & hessian = jacfwd(jacrev) semantics
        act_map = {"tanh": torch.tanh, "sin": torch.sin, "silu": F.silu}
        act_fn = act_map[act]

        def _f_single(xi: torch.Tensor) -> torch.Tensor:
            h = act_fn(F.linear(xi.unsqueeze(0), inp["w_in"], inp["b_in"]))
            for idx in range(inp["w_hid"].shape[0]):
                h = act_fn(F.linear(h, inp["w_hid"][idx], inp["b_hid"][idx]))
            return F.linear(h, inp["w_out"], inp["b_out"]).squeeze(0).squeeze(0)

        grad_folx = torch.func.vmap(torch.func.jacfwd(_f_single))(inp["x"])
        hess_folx = torch.func.vmap(torch.func.jacfwd(torch.func.jacrev(_f_single)))(inp["x"])
        lap_folx = torch.diagonal(hess_folx, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True)
        assert (grad_fwd - grad_folx).abs().max().item() < 1e-12, f"folx jacfwd mismatch for {act}"
        assert (lap_fwd - lap_folx).abs().max().item() < 1e-11, f"folx hessian trace mismatch for {act}"

    # 2. Gradcheck wrt MLP weights (verifies training differentiability through forward-mode Laplacian)
    cfg_gc = {"B": 4, "D_in": 4, "H": 4, "num_hidden": 2, "activation": "silu", "seed": 92}
    inp_gc = get_inputs(cfg_gc, dtype=torch.float64)
    params = tuple(inp_gc[k].clone().requires_grad_(True) for k in ("w_in", "b_in", "w_hid", "b_hid", "w_out", "b_out"))
    assert torch.autograd.gradcheck(
        lambda *ps: forward_mode_laplacian_propagation_oracle(inp_gc["x"], *ps, "silu")[2],
        params,
        eps=1e-6,
        atol=1e-5,
    )
    print("[PASS] M2-L5-01 forward_mode_laplacian_propagation self_test")


if __name__ == "__main__":
    self_test()
