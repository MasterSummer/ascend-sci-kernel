"""Golden reference for M1-L4-03: fno_3d_spectral_conv.

Source-grounded v1.0 extraction from neuraloperator/neuraloperator
(`neuralop/layers/spectral_convolution.py`, class `SpectralConv`, 3D dense path).
Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Uses 4 real-valued einsum contractions instead of complex bmm so the reference
runs cleanly on Huawei Ascend CANN 8.3 (zero complex bmm/matmul) while matching
upstream `SpectralConv._forward_impl` line-by-line.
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


def _cmul_3d_real_packed(a: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Complex 3D spectral channel contraction via 4 real einsums (Ascend CANN 8.3 safe)."""
    ar, ai = a[..., 0], a[..., 1]
    wr, wi = w[..., 0], w[..., 1]
    real = torch.einsum("bidhw,iodhw->bodhw", ar, wr) - torch.einsum("bidhw,iodhw->bodhw", ai, wi)
    imag = torch.einsum("bidhw,iodhw->bodhw", ar, wi) + torch.einsum("bidhw,iodhw->bodhw", ai, wr)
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

    B, _, D, H, W = x.shape
    _, C_out, max_m1, max_m2, max_m3, _ = weight.shape
    fft_d, fft_h, fft_w = D, H, W // 2 + 1

    # 1. 3D RFFT + fftshift along (D, H) (exact SpectralConv._forward_impl)
    x_ft = torch.fft.rfftn(x, norm=fft_norm, dim=(-3, -2, -1))
    x_ft = torch.fft.fftshift(x_ft, dim=(-3, -2))
    x_ft_real = torch.view_as_real(x_ft)  # [B, C_in, D, H, W//2+1, 2]

    # 2. Upstream centered mode slicing along (D, H) and prefix slice along W
    start_d = max_m1 - min(fft_d, max_m1)
    start_h = max_m2 - min(fft_h, max_m2)
    start_w = max_m3 - min(fft_w, max_m3)
    sl_wd = slice(start_d // 2, -start_d // 2) if start_d else slice(0, None)
    sl_wh = slice(start_h // 2, -start_h // 2) if start_h else slice(0, None)
    sl_ww = slice(None, -start_w) if start_w else slice(None)
    w_kept = weight[:, :, sl_wd, sl_wh, sl_ww, :]
    kept_d, kept_h, kept_w = w_kept.shape[2], w_kept.shape[3], w_kept.shape[4]

    center_d = fft_d // 2
    sl_xd = slice(center_d - kept_d // 2, center_d + kept_d // 2 + kept_d % 2)
    center_h = fft_h // 2
    sl_xh = slice(center_h - kept_h // 2, center_h + kept_h // 2 + kept_h % 2)
    sl_xw = slice(None, kept_w) if kept_w < fft_w else slice(None)

    # 3. 4-real-GEMM spectral contraction placed in zero-initialized 3D spectrum
    out_ft_real = torch.zeros((B, C_out, fft_d, fft_h, fft_w, 2), device=x.device, dtype=x.dtype)
    out_ft_real[:, :, sl_xd, sl_xh, sl_xw, :] = _cmul_3d_real_packed(
        x_ft_real[:, :, sl_xd, sl_xh, sl_xw, :], w_kept
    )

    # 4. Inverse fftshift along (D, H)
    out_ft = torch.fft.ifftshift(torch.view_as_complex(out_ft_real.contiguous()), dim=(-3, -2))

    # 5. Inverse FFT with optional explicit Hermitian symmetry enforcement
    if enforce_hermitian_symmetry:
        out_ft = torch.fft.ifftn(out_ft, s=(D, H), dim=(-3, -2), norm=fft_norm)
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
        out = torch.fft.irfftn(out_ft, s=(D, H, W), dim=(-3, -2, -1), norm=fft_norm)

    # 6. Channel bias addition
    out = out + bias.view(1, C_out, 1, 1, 1)
    return out.to(out_dtype).contiguous()


def fno_3d_spectral_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    enforce_hermitian_symmetry: bool = True,
    fft_norm: str = "forward",
) -> torch.Tensor:
    """Plain CANN-Bench golden (4 real GEMMs, Ascend CANN 8.3 safe)."""
    return _core(x, weight, bias, enforce_hermitian_symmetry, fft_norm, None)


def fno_3d_spectral_conv_oracle(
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
    D = int(case_cfg["D"])
    H = int(case_cfg["H"])
    W = int(case_cfg["W"])
    M1 = int(case_cfg["M1"])
    M2 = int(case_cfg["M2"])
    M3 = int(case_cfg["M3"])
    enforce_hermitian_symmetry = bool(case_cfg.get("enforce_hermitian_symmetry", True))
    fft_norm = str(case_cfg.get("fft_norm", "forward"))
    assert 1 <= M1 <= D and 1 <= M2 <= H and 1 <= M3 <= W // 2 + 1

    vr = case_cfg.get("value_range")
    scale = math.sqrt(2.0 / (C_in + C_out))
    x = _sample_tensor((B, C_in, D, H, W), g, vr, device, dtype, scale=1.0)
    w_vr = [vr[0] * scale, vr[1] * scale] if vr is not None else None
    weight = _sample_tensor((C_in, C_out, M1, M2, M3, 2), g, w_vr, device, dtype, scale=scale)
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
    # 1. Analytical 3D low-pass filter check
    D, H, W = 12, 12, 12
    M1, M2, M3 = 6, 6, 4
    zz = torch.arange(D, dtype=torch.float64)[:, None, None]
    yy = torch.arange(H, dtype=torch.float64)[None, :, None]
    xx = torch.arange(W, dtype=torch.float64)[None, None, :]
    low_wave = torch.cos(2.0 * math.pi * (1 * zz / D + 2 * yy / H + 1 * xx / W))
    high_wave = torch.cos(2.0 * math.pi * (5 * zz / D + 5 * yy / H + 5 * xx / W))
    x = (low_wave + high_wave).view(1, 1, D, H, W)

    weight = torch.zeros((1, 1, M1, M2, M3, 2), dtype=torch.float64)
    weight[..., 0] = 1.0
    bias = torch.tensor([-0.5], dtype=torch.float64)
    out = fno_3d_spectral_conv_oracle(x, weight, bias, True, "forward")
    assert (out[0, 0] - (low_wave - 0.5)).abs().max().item() < 1e-12, "3D low-pass check failed"

    # 2. Cross-check 4-real-GEMM vs explicit complex128 SpectralConv._forward_impl logic
    cfg = {"B": 2, "C_in": 3, "C_out": 2, "D": 8, "H": 7, "W": 8, "M1": 4, "M2": 4, "M3": 3, "seed": 17}
    inp = get_inputs(cfg, dtype=torch.float64)
    out_real = fno_3d_spectral_conv_oracle(inp["x"], inp["weight"], inp["bias"], True, "forward")

    x_ft = torch.fft.fftshift(torch.fft.rfftn(inp["x"], norm="forward", dim=(-3, -2, -1)), dim=(-3, -2))
    out_ft = torch.zeros((2, 2, 8, 7, 5), dtype=torch.complex128)
    sl = (slice(None), slice(None), slice(4 - 2, 4 + 2), slice(3 - 2, 3 + 2), slice(None, 3))
    out_ft[sl] = torch.einsum("bidhw,iodhw->bodhw", x_ft[sl], torch.view_as_complex(inp["weight"].contiguous()))
    out_ft = torch.fft.ifftshift(out_ft, dim=(-3, -2))
    out_ft = torch.fft.ifftn(out_ft, s=(8, 7), dim=(-3, -2), norm="forward")
    out_ft[..., 0].imag.zero_()
    out_ft[..., -1].imag.zero_()
    out_ref = torch.fft.irfft(out_ft, n=8, dim=-1, norm="forward") + inp["bias"].view(1, 2, 1, 1, 1)
    assert (out_real - out_ref).abs().max().item() < 1e-13

    # 3. Autograd gradcheck
    inp_g = get_inputs({"B": 1, "C_in": 2, "C_out": 2, "D": 4, "H": 4, "W": 4, "M1": 2, "M2": 2, "M3": 2, "seed": 3}, dtype=torch.float64)
    args = (
        inp_g["x"].clone().requires_grad_(True),
        inp_g["weight"].clone().requires_grad_(True),
        inp_g["bias"].clone().requires_grad_(True),
    )
    assert torch.autograd.gradcheck(
        lambda a, b, c: fno_3d_spectral_conv_oracle(a, b, c, True, "forward"),
        args,
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M1-L4-03 fno_3d_spectral_conv self_test")


if __name__ == "__main__":
    self_test()
