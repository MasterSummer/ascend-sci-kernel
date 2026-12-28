"""Golden reference for M1-L3-04: fno_2d_spectral_conv.

Source-grounded v1.0 extraction from neuraloperator/neuraloperator
(`neuralop/layers/spectral_convolution.py`, class `SpectralConv`, 2D dense path).
Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Uses 4 real-valued einsum contractions instead of complex bmm so the reference
runs cleanly on Huawei Ascend CANN 8.3 (which lacks DT_COMPLEX64 BatchMatMul)
while matching upstream `SpectralConv._forward_impl` line-by-line.
"""

from __future__ import annotations

import math
from typing import Any

import torch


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


def _cmul_2d_real_packed(a: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Complex 2D spectral channel contraction via 4 real GEMMs (Ascend CANN 8.3 safe)."""
    ar, ai = a[..., 0], a[..., 1]
    wr, wi = w[..., 0], w[..., 1]
    real = torch.einsum("bihw,iohw->bohw", ar, wr) - torch.einsum("bihw,iohw->bohw", ai, wi)
    imag = torch.einsum("bihw,iohw->bohw", ar, wi) + torch.einsum("bihw,iohw->bohw", ai, wr)
    return torch.stack((real, imag), dim=-1)


def _core(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    enforce_hermitian_symmetry: bool,
    fft_norm: str,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    out_dtype = x.dtype
    if compute_dtype is not None:
        x = x.to(compute_dtype)
        weight = weight.to(compute_dtype)
        bias = bias.to(compute_dtype)

    B, _, H, W = x.shape
    _, C_out, max_m1, max_m2, _ = weight.shape
    fft_h, fft_w = H, W // 2 + 1

    # 1. 2D RFFT + fftshift along non-last spatial dim (exact SpectralConv._forward_impl)
    x_ft = torch.fft.rfftn(x, norm=fft_norm, dim=(-2, -1))
    x_ft = torch.fft.fftshift(x_ft, dim=(-2,))
    x_ft_real = torch.view_as_real(x_ft)  # [B, C_in, H, W//2+1, 2]

    # 2. Upstream centered mode slicing (handles M1 <= H and weight truncation if M1 > H)
    start_h = max_m1 - min(fft_h, max_m1)
    start_w = max_m2 - min(fft_w, max_m2)
    sl_wh = slice(start_h // 2, -start_h // 2) if start_h else slice(0, None)
    sl_ww = slice(None, -start_w) if start_w else slice(None)
    w_kept = weight[:, :, sl_wh, sl_ww, :]
    kept_h, kept_w = w_kept.shape[2], w_kept.shape[3]

    center_h = fft_h // 2
    neg_h = kept_h // 2
    pos_h = kept_h // 2 + kept_h % 2
    sl_xh = slice(center_h - neg_h, center_h + pos_h)
    sl_xw = slice(None, kept_w) if kept_w < fft_w else slice(None)

    # 3. 4-real-GEMM spectral contraction placed in zero-initialized spectrum
    out_ft_real = torch.zeros((B, C_out, fft_h, fft_w, 2), device=x.device, dtype=x.dtype)
    out_ft_real[:, :, sl_xh, sl_xw, :] = _cmul_2d_real_packed(
        x_ft_real[:, :, sl_xh, sl_xw, :], w_kept
    )

    # 4. Inverse fftshift along H
    out_ft = torch.fft.ifftshift(torch.view_as_complex(out_ft_real.contiguous()), dim=(-2,))

    # 5. Inverse FFT with optional explicit Hermitian symmetry enforcement
    if enforce_hermitian_symmetry:
        out_ft = torch.fft.ifftn(out_ft, s=(H,), dim=(-2,), norm=fft_norm)
        # Non-inplace real/imag masking: bit-exact to .imag.zero_() and autograd-safe
        out_ri = torch.view_as_real(out_ft)
        imag_mask = torch.ones((fft_w,), device=x.device, dtype=out_ri.dtype)
        imag_mask[0] = 0.0
        if W % 2 == 0:
            imag_mask[-1] = 0.0
        out_ft = torch.view_as_complex(
            torch.stack((out_ri[..., 0], out_ri[..., 1] * imag_mask), dim=-1).contiguous()
        )
        out = torch.fft.irfft(out_ft, n=W, dim=-1, norm=fft_norm)
    else:
        out = torch.fft.irfftn(out_ft, s=(H, W), dim=(-2, -1), norm=fft_norm)

    # 6. Channel bias addition
    out = out + bias.view(1, C_out, 1, 1)
    return out.to(out_dtype).contiguous()


def fno_2d_spectral_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    enforce_hermitian_symmetry: bool = True,
    fft_norm: str = "forward",
) -> torch.Tensor:
    """Plain CANN-Bench golden (4 real GEMMs, Ascend 910B3 CANN 8.3 compatible)."""
    return _core(x, weight, bias, enforce_hermitian_symmetry, fft_norm, None)


def fno_2d_spectral_conv_oracle(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    enforce_hermitian_symmetry: bool = True,
    fft_norm: str = "forward",
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(x, weight, bias, enforce_hermitian_symmetry, fft_norm, None)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))
    B = int(case_cfg["B"])
    C_in = int(case_cfg["C_in"])
    C_out = int(case_cfg["C_out"])
    H = int(case_cfg["H"])
    W = int(case_cfg["W"])
    M1 = int(case_cfg["M1"])
    M2 = int(case_cfg["M2"])
    enforce_hermitian_symmetry = bool(case_cfg.get("enforce_hermitian_symmetry", True))
    fft_norm = str(case_cfg.get("fft_norm", "forward"))
    assert 1 <= M1 <= H and 1 <= M2 <= W // 2 + 1

    vr = case_cfg.get("value_range")
    # neuralop SpectralConv init_std = (2 / (in_channels + out_channels)) ** 0.5
    scale = math.sqrt(2.0 / (C_in + C_out))
    x = _sample_tensor((B, C_in, H, W), g, vr, device, dtype, scale=1.0)
    w_vr = [vr[0] * scale, vr[1] * scale] if vr is not None else None
    weight = _sample_tensor((C_in, C_out, M1, M2, 2), g, w_vr, device, dtype, scale=scale)
    bias = _sample_tensor((C_out,), g, w_vr, device, dtype, scale=scale)
    return {
        "x": x,
        "weight": weight,
        "bias": bias,
        "enforce_hermitian_symmetry": enforce_hermitian_symmetry,
        "fft_norm": fft_norm,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(
        inputs["x"],
        inputs["weight"],
        inputs["bias"],
        bool(inputs.get("enforce_hermitian_symmetry", True)),
        str(inputs.get("fft_norm", "forward")),
        compute_dtype,
    )
    return {"out": out}


def self_test() -> None:
    # 1. Analytical low-pass filter check with centered fftshift modes
    H, W, M1, M2 = 16, 16, 8, 5
    yy = torch.arange(H, dtype=torch.float64)[:, None]
    xx = torch.arange(W, dtype=torch.float64)[None, :]
    low_wave = torch.cos(2.0 * math.pi * (2 * yy / H + 1 * xx / W))
    high_wave = torch.cos(2.0 * math.pi * (6 * yy / H + 6 * xx / W))
    x = (low_wave + high_wave).view(1, 1, H, W)

    weight = torch.zeros((1, 1, M1, M2, 2), dtype=torch.float64)
    weight[..., 0] = 1.0
    bias = torch.tensor([0.25], dtype=torch.float64)

    out = fno_2d_spectral_conv_oracle(x, weight, bias, enforce_hermitian_symmetry=True, fft_norm="forward")
    err = (out[0, 0] - (low_wave + 0.25)).abs().max().item()
    assert err < 1e-12, f"Low-pass filter analytical check failed: max_err={err}"

    # 2. Cross-check 4-real-GEMM vs exact complex128 SpectralConv._forward_impl logic
    cfg = {"B": 2, "C_in": 3, "C_out": 2, "H": 11, "W": 12, "M1": 6, "M2": 4, "seed": 42}
    inp = get_inputs(cfg, dtype=torch.float64)
    out_real = fno_2d_spectral_conv_oracle(inp["x"], inp["weight"], inp["bias"], True, "forward")

    x_ft = torch.fft.fftshift(torch.fft.rfftn(inp["x"], norm="forward", dim=(-2, -1)), dim=(-2,))
    out_ft = torch.zeros((2, 2, 11, 7), dtype=torch.complex128)
    c = 11 // 2
    sl = (slice(None), slice(None), slice(c - 3, c + 3), slice(None, 4))
    out_ft[sl] = torch.einsum("bihw,iohw->bohw", x_ft[sl], torch.view_as_complex(inp["weight"].contiguous()))
    out_ft = torch.fft.ifftshift(out_ft, dim=(-2,))
    out_ft = torch.fft.ifftn(out_ft, s=(11,), dim=(-2,), norm="forward")
    out_ft[..., 0].imag.zero_()
    out_ft[..., -1].imag.zero_()
    out_ref = torch.fft.irfft(out_ft, n=12, dim=-1, norm="forward") + inp["bias"].view(1, 2, 1, 1)
    assert (out_real - out_ref).abs().max().item() < 1e-13

    # 3. Autograd gradcheck
    x_g = inp["x"].clone().requires_grad_(True)
    w_g = inp["weight"].clone().requires_grad_(True)
    b_g = inp["bias"].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda a, b, c_: fno_2d_spectral_conv_oracle(a, b, c_, True, "forward"),
        (x_g, w_g, b_g),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M1-L3-04 fno_2d_spectral_conv self_test")


if __name__ == "__main__":
    self_test()
