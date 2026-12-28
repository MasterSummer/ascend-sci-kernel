"""Golden reference for M1-L3-06: afno_block_diag_spectral_mlp.

Source-grounded v1.0 extraction from NVlabs/FourCastNet
(`networks/afnonet.py`, class `AFNO2D`).
Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Matches upstream `AFNO2D.forward` line-by-line: `rfft2(..., norm="ortho")`,
`total_modes = H // 2 + 1`, `kept_modes = int(total_modes * hard_thresholding_fraction)`,
slice `[:, total_modes-kept_modes:total_modes+kept_modes, :kept_modes]`,
4 real einsums per complex layer (`o1_real/o1_imag` + `F.relu`, `o2_real/o2_imag`),
`F.softshrink(..., lambd=sparsity_threshold)`, `irfft2(..., norm="ortho")`, and residual.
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
    bias = x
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
    _, K, D_b, D_h = w1c.shape
    assert K * D_b == C, f"C={C} must equal K*D_b={K}*{D_b}"

    # 1. Exact AFNO2D rfft2 & block reshape
    x_ft = torch.fft.rfft2(xc, dim=(1, 2), norm="ortho")
    W_f = W // 2 + 1
    x_ft = x_ft.reshape(B, H, W_f, K, D_b)

    o1_real = torch.zeros((B, H, W_f, K, D_h), device=xc.device, dtype=work_dt)
    o1_imag = torch.zeros((B, H, W_f, K, D_h), device=xc.device, dtype=work_dt)
    o2_real = torch.zeros((B, H, W_f, K, D_b), device=xc.device, dtype=work_dt)
    o2_imag = torch.zeros((B, H, W_f, K, D_b), device=xc.device, dtype=work_dt)

    # 2. Exact FourCastNet AFNO2D mode bounds along H and W
    total_modes = H // 2 + 1
    kept_modes = int(total_modes * float(hard_thresholding_fraction))
    h_lo = total_modes - kept_modes
    h_hi = total_modes + kept_modes

    if kept_modes > 0:
        x_sub = torch.view_as_real(x_ft[:, h_lo:h_hi, :kept_modes])
        xr, xi = x_sub[..., 0], x_sub[..., 1]

        # Layer 1: 4 real einsums + CReLU (exact AFNO2D lines 79-91)
        o1_r_sub = F.relu(
            torch.einsum("...bi,bio->...bo", xr, w1c[0])
            - torch.einsum("...bi,bio->...bo", xi, w1c[1])
            + b1c[0]
        )
        o1_i_sub = F.relu(
            torch.einsum("...bi,bio->...bo", xi, w1c[0])
            + torch.einsum("...bi,bio->...bo", xr, w1c[1])
            + b1c[1]
        )
        o1_real[:, h_lo:h_hi, :kept_modes] = o1_r_sub
        o1_imag[:, h_lo:h_hi, :kept_modes] = o1_i_sub

        # Layer 2: 4 real einsums (exact AFNO2D lines 93-103)
        o2_r_sub = (
            torch.einsum("...bi,bio->...bo", o1_r_sub, w2c[0])
            - torch.einsum("...bi,bio->...bo", o1_i_sub, w2c[1])
            + b2c[0]
        )
        o2_i_sub = (
            torch.einsum("...bi,bio->...bo", o1_i_sub, w2c[0])
            + torch.einsum("...bi,bio->...bo", o1_r_sub, w2c[1])
            + b2c[1]
        )
        o2_real[:, h_lo:h_hi, :kept_modes] = o2_r_sub
        o2_imag[:, h_lo:h_hi, :kept_modes] = o2_i_sub

    # 3. Soft-thresholding shrinkage + irfft2 + residual (exact AFNO2D lines 105-113)
    y = torch.stack((o2_real, o2_imag), dim=-1)
    y = F.softshrink(y, lambd=float(sparsity_threshold))
    y = torch.view_as_complex(y.contiguous())
    y = y.reshape(B, H, W_f, C)
    y = torch.fft.irfft2(y, s=(H, W), dim=(1, 2), norm="ortho")

    if compute_dtype is not None:
        if residual:
            y = y + xc
        return y.to(out_dtype).contiguous()

    y = y.to(out_dtype)
    if residual:
        y = y + bias
    return y.contiguous()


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
    w1 = _sample_tensor((2, K, D_b, D_h), g, w1_vr, device, dtype, scale=s1)
    b1 = _sample_tensor((2, K, D_h), g, w1_vr, device, dtype, scale=s1 * 0.2)
    w2 = _sample_tensor((2, K, D_h, D_b), g, w2_vr, device, dtype, scale=s2)
    b2 = _sample_tensor((2, K, D_b), g, w2_vr, device, dtype, scale=s2 * 0.2)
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
    cfg = {"B": 2, "H": 8, "W": 16, "K": 2, "D_b": 3, "D_h": 4, "seed": 11}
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

    # 3. Cross-check against exact FourCastNet AFNO2D slicing on both H and W
    out_real = afno_block_diag_spectral_mlp_oracle(
        inp["x"], inp["w1"], inp["b1"], inp["w2"], inp["b2"],
        sparsity_threshold=0.05,
        hard_thresholding_fraction=0.6,
        residual=True,
    )
    B, H, W, C = inp["x"].shape
    _, K, D_b, D_h = inp["w1"].shape
    x_ft = torch.fft.rfft2(inp["x"], dim=(1, 2), norm="ortho").reshape(B, H, W // 2 + 1, K, D_b)
    total_modes = H // 2 + 1
    kept_modes = int(total_modes * 0.6)
    sl = (slice(None), slice(total_modes - kept_modes, total_modes + kept_modes), slice(None, kept_modes))
    w1c = torch.complex(inp["w1"][0], inp["w1"][1])
    b1c = torch.complex(inp["b1"][0], inp["b1"][1])
    w2c = torch.complex(inp["w2"][0], inp["w2"][1])
    b2c = torch.complex(inp["b2"][0], inp["b2"][1])
    h1c = torch.einsum("...bi,bio->...bo", x_ft[sl], w1c) + b1c
    h1c = torch.complex(F.relu(h1c.real), F.relu(h1c.imag))
    o2c = torch.einsum("...bi,bio->...bo", h1c, w2c) + b2c
    y_ft = torch.zeros_like(x_ft)
    y_ft[sl] = o2c
    y_ft = torch.view_as_complex(F.softshrink(torch.view_as_real(y_ft), lambd=0.05).contiguous())
    ref = torch.fft.irfft2(y_ft.reshape(B, H, W // 2 + 1, C), s=(H, W), dim=(1, 2), norm="ortho") + inp["x"]
    assert (out_real - ref).abs().max().item() < 1e-13

    # 4. Autograd gradcheck (sparsity=0.0 and positive bias away from ReLU kink)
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
