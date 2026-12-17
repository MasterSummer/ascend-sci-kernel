"""Golden reference for M1-L3-06: afno_block_diag_spectral_mlp.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Implements FourCastNet AFNO-2D (2D RFFT + block-diagonal complex MLP with CReLU
+ soft-thresholding shrinkage + 2D IRFFT + optional residual) using 4 real GEMMs
per complex linear layer (Ascend CANN 8.3 safe).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


def _sample_tensor(
    shape: tuple[int, ...],
    g: torch.Generator,
    value_range: list[float] | None,
    device: str | torch.device,
    dtype: torch.dtype,
    scale: float = 1.0,
) -> torch.Tensor:
    if value_range is not None:
        lo, hi = float(value_range[0]), float(value_range[1])
        t = torch.rand(shape, generator=g, dtype=torch.float64) * (hi - lo) + lo
    else:
        t = torch.randn(shape, generator=g, dtype=torch.float64) * scale
    return t.to(device=device, dtype=dtype)


def _block_complex_linear(
    xr: torch.Tensor,
    xi: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Block-diagonal complex linear layer via 4 real einsums (Ascend CANN 8.3 safe)."""
    wr, wi = w[..., 0], w[..., 1]
    br, bi = b[..., 0], b[..., 1]
    # xr, xi: [B, H, M_w, K, D_in], wr, wi: [K, D_in, D_out]
    yr = torch.einsum("bhwkd,kdo->bhwko", xr, wr) - torch.einsum("bhwkd,kdo->bhwko", xi, wi) + br
    yi = torch.einsum("bhwkd,kdo->bhwko", xr, wi) + torch.einsum("bhwkd,kdo->bhwko", xi, wr) + bi
    return yr, yi


def _core(
    x: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    sparsity_threshold: float,
    hard_thresholding_fraction: float,
    residual: bool,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    out_dtype = x.dtype
    if compute_dtype is not None:
        work_dt = compute_dtype
    elif x.dtype in (torch.float16, torch.bfloat16):
        work_dt = torch.float32
    else:
        work_dt = x.dtype

    xc = x.to(work_dt)
    w1c, b1c = w1.to(work_dt), b1.to(work_dt)
    w2c, b2c = w2.to(work_dt), b2.to(work_dt)

    B, H, W, C = xc.shape
    K, D_b, _D_h, _ = w1c.shape
    assert K * D_b == C, f"C={C} must equal K*D_b={K}*{D_b}"

    x_ft = torch.fft.rfft2(xc, dim=(1, 2), norm="ortho")
    W_f = x_ft.shape[2]
    kept = max(1, min(W_f, int(round(W_f * float(hard_thresholding_fraction)))))

    x_ft_real = torch.view_as_real(x_ft[:, :, :kept, :]).reshape(B, H, kept, K, D_b, 2)
    xr, xi = x_ft_real[..., 0], x_ft_real[..., 1]

    # Layer 1 + CReLU
    h1r, h1i = _block_complex_linear(xr, xi, w1c, b1c)
    h1r = F.relu(h1r)
    h1i = F.relu(h1i)

    # Layer 2 + Soft-thresholding shrinkage
    o2r, o2i = _block_complex_linear(h1r, h1i, w2c, b2c)
    lambd = float(sparsity_threshold)
    if lambd > 0.0:
        o2r = F.softshrink(o2r, lambd=lambd)
        o2i = F.softshrink(o2i, lambd=lambd)

    y_kept = torch.stack((o2r, o2i), dim=-1).reshape(B, H, kept, C, 2)
    if kept < W_f:
        y_ft_real = torch.zeros((B, H, W_f, C, 2), device=xc.device, dtype=work_dt)
        y_ft_real[:, :, :kept, :, :] = y_kept
    else:
        y_ft_real = y_kept

    y = torch.fft.irfft2(
        torch.view_as_complex(y_ft_real.contiguous()),
        s=(H, W),
        dim=(1, 2),
        norm="ortho",
    )
    if residual:
        y = y + xc
    return y.to(out_dtype).contiguous()


def afno_block_diag_spectral_mlp(
    x: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    sparsity_threshold: float = 0.01,
    hard_thresholding_fraction: float = 1.0,
    residual: bool = True,
) -> torch.Tensor:
    """Plain CANN-Bench golden (4 real GEMMs per complex layer, Ascend CANN 8.3 safe)."""
    return _core(x, w1, b1, w2, b2, sparsity_threshold, hard_thresholding_fraction, residual, None)


def afno_block_diag_spectral_mlp_oracle(
    x: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    sparsity_threshold: float = 0.01,
    hard_thresholding_fraction: float = 1.0,
    residual: bool = True,
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(x, w1, b1, w2, b2, sparsity_threshold, hard_thresholding_fraction, residual, None)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))
    B = int(case_cfg["B"])
    H = int(case_cfg["H"])
    W = int(case_cfg["W"])
    K = int(case_cfg["K"])
    D_b = int(case_cfg["D_b"])
    D_h = int(case_cfg.get("D_h", D_b))
    C = K * D_b
    sparsity_threshold = float(case_cfg.get("sparsity_threshold", 0.01))
    hard_thresholding_fraction = float(case_cfg.get("hard_thresholding_fraction", 1.0))
    residual = bool(case_cfg.get("residual", True))

    vr = case_cfg.get("value_range")
    s1 = 1.0 / math.sqrt(D_b)
    s2 = 1.0 / math.sqrt(D_h)
    x = _sample_tensor((B, H, W, C), g, vr, device, dtype, scale=1.0)
    w1_vr = [vr[0] * s1, vr[1] * s1] if vr is not None else None
    w2_vr = [vr[0] * s2, vr[1] * s2] if vr is not None else None
    w1 = _sample_tensor((K, D_b, D_h, 2), g, w1_vr, device, dtype, scale=s1)
    b1 = _sample_tensor((K, D_h, 2), g, w1_vr, device, dtype, scale=s1 * 0.2)
    w2 = _sample_tensor((K, D_h, D_b, 2), g, w2_vr, device, dtype, scale=s2)
    b2 = _sample_tensor((K, D_b, 2), g, w2_vr, device, dtype, scale=s2 * 0.2)
    return {
        "x": x,
        "w1": w1,
        "b1": b1,
        "w2": w2,
        "b2": b2,
        "sparsity_threshold": sparsity_threshold,
        "hard_thresholding_fraction": hard_thresholding_fraction,
        "residual": residual,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(
        inputs["x"],
        inputs["w1"],
        inputs["b1"],
        inputs["w2"],
        inputs["b2"],
        float(inputs.get("sparsity_threshold", 0.01)),
        float(inputs.get("hard_thresholding_fraction", 1.0)),
        bool(inputs.get("residual", True)),
        compute_dtype,
    )
    return {"out": out}


def self_test() -> None:
    cfg = {"B": 2, "H": 8, "W": 10, "K": 2, "D_b": 3, "D_h": 4, "seed": 11}
    inp = get_inputs(cfg, dtype=torch.float64)

    # 1. Zero weights + residual=True -> exact identity
    z_out = afno_block_diag_spectral_mlp_oracle(
        inp["x"],
        torch.zeros_like(inp["w1"]),
        torch.zeros_like(inp["b1"]),
        torch.zeros_like(inp["w2"]),
        torch.zeros_like(inp["b2"]),
        sparsity_threshold=0.01,
        hard_thresholding_fraction=1.0,
        residual=True,
    )
    assert (z_out - inp["x"]).abs().max().item() < 1e-14

    # 2. Large soft-thresholding shrinkage annihilates MLP branch completely
    s_out = afno_block_diag_spectral_mlp_oracle(
        inp["x"], inp["w1"], inp["b1"], inp["w2"], inp["b2"],
        sparsity_threshold=1e6,
        hard_thresholding_fraction=1.0,
        residual=False,
    )
    assert s_out.abs().max().item() == 0.0

    # 3. Cross-check 4-real-GEMM path against explicit complex128 einsum reference
    out_real = afno_block_diag_spectral_mlp_oracle(
        inp["x"], inp["w1"], inp["b1"], inp["w2"], inp["b2"],
        sparsity_threshold=0.05,
        hard_thresholding_fraction=0.75,
        residual=True,
    )
    B, H, W, C = inp["x"].shape
    K, D_b, D_h, _ = inp["w1"].shape
    x_ft = torch.fft.rfft2(inp["x"], dim=(1, 2), norm="ortho")
    W_f = x_ft.shape[2]
    kept = max(1, min(W_f, int(round(W_f * 0.75))))
    xc = x_ft[:, :, :kept, :].reshape(B, H, kept, K, D_b)
    w1c = torch.view_as_complex(inp["w1"].contiguous())
    b1c = torch.view_as_complex(inp["b1"].contiguous())
    w2c = torch.view_as_complex(inp["w2"].contiguous())
    b2c = torch.view_as_complex(inp["b2"].contiguous())
    h1c = torch.einsum("bhwkd,kdo->bhwko", xc, w1c) + b1c
    h1c = torch.complex(F.relu(h1c.real), F.relu(h1c.imag))
    o2c = torch.einsum("bhwkd,kdo->bhwko", h1c, w2c) + b2c
    o2c = torch.complex(F.softshrink(o2c.real, 0.05), F.softshrink(o2c.imag, 0.05))
    y_ft = torch.zeros((B, H, W_f, C), dtype=torch.complex128)
    y_ft[:, :, :kept, :] = o2c.reshape(B, H, kept, C)
    ref = torch.fft.irfft2(y_ft, s=(H, W), dim=(1, 2), norm="ortho") + inp["x"]
    assert (out_real - ref).abs().max().item() < 1e-13

    # 4. Autograd gradcheck (sparsity=0.0 and large positive bias to stay smooth away from ReLU kink)
    inp_g = get_inputs({"B": 1, "H": 4, "W": 4, "K": 2, "D_b": 2, "D_h": 2, "seed": 23}, dtype=torch.float64)
    xg = inp_g["x"].clone().requires_grad_(True)
    w1g = (inp_g["w1"] * 0.1).clone().requires_grad_(True)
    b1g = (inp_g["b1"] * 0.1 + 2.0).clone().requires_grad_(True)
    w2g = (inp_g["w2"] * 0.1).clone().requires_grad_(True)
    b2g = inp_g["b2"].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda a, b, c, d, e: afno_block_diag_spectral_mlp_oracle(
            a, b, c, d, e, sparsity_threshold=0.0, hard_thresholding_fraction=1.0, residual=True
        ),
        (xg, w1g, b1g, w2g, b2g),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M1-L3-06 afno_block_diag_spectral_mlp self_test")


if __name__ == "__main__":
    self_test()
