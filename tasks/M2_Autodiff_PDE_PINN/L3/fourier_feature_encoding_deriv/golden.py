"""Golden reference for M2-L3-08: fourier_feature_encoding_deriv.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
"""

from __future__ import annotations

import math
from typing import Any

import torch


def _core(
    x_in: torch.Tensor,
    B_in: torch.Tensor,
    scale: float,
    compute_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out_dtype = x_in.dtype
    if compute_dtype is not None:
        x = x_in.to(compute_dtype)
        B = B_in.to(compute_dtype)
    else:
        x = x_in
        B = B_in

    W = float(scale) * B  # [M, D]
    theta = torch.matmul(x, W.transpose(0, 1))  # [N, M]
    c = torch.cos(theta)
    s = torch.sin(theta)

    gamma = torch.cat((c, s), dim=1)  # [N, 2M]
    d_cos = -s.unsqueeze(-1) * W.unsqueeze(0)  # [N, M, D]
    d_sin = c.unsqueeze(-1) * W.unsqueeze(0)   # [N, M, D]
    d_gamma = torch.cat((d_cos, d_sin), dim=1)  # [N, 2M, D]

    w_norm2 = (W * W).sum(dim=1)  # [M]
    neg_w2 = torch.cat((-w_norm2, -w_norm2), dim=0)  # [2M]
    lap_gamma = gamma * neg_w2.unsqueeze(0)  # [N, 2M]

    return (
        gamma.to(out_dtype).contiguous(),
        d_gamma.to(out_dtype).contiguous(),
        lap_gamma.to(out_dtype).contiguous(),
    )


def fourier_feature_encoding_deriv(
    x: torch.Tensor,
    B: torch.Tensor,
    scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Plain CANN-Bench golden."""
    return _core(x, B, scale, None)


def fourier_feature_encoding_deriv_oracle(
    x: torch.Tensor,
    B: torch.Tensor,
    scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(x, B, scale, None)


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
    M = int(case_cfg["M"])
    scale = float(case_cfg.get("scale", 1.0))
    freq_std = float(case_cfg.get("freq_std", 1.0))
    vr = case_cfg.get("value_range", [-1.0, 1.0])
    lo, hi = float(vr[0]), float(vr[1])

    x = (torch.rand((N, D), generator=g, dtype=torch.float64) * (hi - lo) + lo).to(device=device, dtype=dtype)
    B = (torch.randn((M, D), generator=g, dtype=torch.float64) * (freq_std / math.sqrt(D))).to(device=device, dtype=dtype)
    return {"x": x, "B": B, "scale": scale}


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    gamma, d_gamma, lap_gamma = _core(
        inputs["x"],
        inputs["B"],
        float(inputs.get("scale", 1.0)),
        compute_dtype,
    )
    return {"gamma": gamma, "d_gamma": d_gamma, "lap_gamma": lap_gamma}


def self_test() -> None:
    cfg = {"N": 8, "D": 3, "M": 6, "scale": 2.0 * math.pi, "freq_std": 1.5, "seed": 28}
    inp = get_inputs(cfg, dtype=torch.float64)
    x = inp["x"].clone().requires_grad_(True)
    B = inp["B"].clone()
    gamma, d_gamma, lap_gamma = fourier_feature_encoding_deriv_oracle(x, B, scale=inp["scale"])

    # Cross-check 1st and 2nd derivatives against exact PyTorch autograd
    for f in range(gamma.shape[1]):
        (g1,) = torch.autograd.grad(gamma[:, f].sum(), x, create_graph=True)
        assert (g1 - d_gamma[:, f, :]).abs().max().item() < 1e-12
        lap_f = torch.zeros_like(gamma[:, f])
        for d in range(x.shape[1]):
            (g2,) = torch.autograd.grad(g1[:, d].sum(), x, retain_graph=True)
            lap_f = lap_f + g2[:, d]
        assert (lap_f - lap_gamma[:, f]).abs().max().item() < 1e-11

    # Gradcheck wrt x and B
    cfg_gc = {"N": 4, "D": 2, "M": 3, "scale": 1.5, "freq_std": 1.0, "seed": 38}
    inp_gc = get_inputs(cfg_gc, dtype=torch.float64)
    x_req = inp_gc["x"].clone().requires_grad_(True)
    B_req = inp_gc["B"].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda x_, B_: fourier_feature_encoding_deriv_oracle(x_, B_, scale=inp_gc["scale"]),
        (x_req, B_req),
        eps=1e-6,
        atol=1e-5,
    )
    print("[PASS] M2-L3-08 fourier_feature_encoding_deriv self_test")


if __name__ == "__main__":
    self_test()
