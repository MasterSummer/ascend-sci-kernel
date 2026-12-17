"""Golden reference for M1-L3-04: fno_2d_spectral_conv.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Uses 4 real-valued einsum contractions instead of complex bmm so the reference
runs cleanly on Huawei Ascend CANN 8.3 (which lacks DT_COMPLEX64 BatchMatMul)
while keeping the exact mathematical semantics and tensor API contract intact.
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


def _cmul_real_packed(a: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Complex channel contraction via 4 real GEMMs (Ascend CANN 8.3 safe)."""
    ar, ai = a[..., 0], a[..., 1]
    wr, wi = w[..., 0], w[..., 1]
    real = torch.einsum("bihw,iohw->bohw", ar, wr) - torch.einsum("bihw,iohw->bohw", ai, wi)
    imag = torch.einsum("bihw,iohw->bohw", ar, wi) + torch.einsum("bihw,iohw->bohw", ai, wr)
    return torch.stack((real, imag), dim=-1)


def _core(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    out_dtype = x.dtype
    if compute_dtype is not None:
        x = x.to(compute_dtype)
        w1 = w1.to(compute_dtype)
        w2 = w2.to(compute_dtype)

    B, _, H, W = x.shape
    _, C_out, M1, M2, _ = w1.shape

    x_ft_real = torch.view_as_real(torch.fft.rfft2(x, dim=(-2, -1), norm="ortho"))
    out_ft_real = torch.zeros((B, C_out, H, W // 2 + 1, 2), device=x.device, dtype=x.dtype)
    out_ft_real[:, :, :M1, :M2, :] = _cmul_real_packed(x_ft_real[:, :, :M1, :M2, :], w1)
    out_ft_real[:, :, -M1:, :M2, :] = _cmul_real_packed(x_ft_real[:, :, -M1:, :M2, :], w2)

    out = torch.fft.irfft2(torch.view_as_complex(out_ft_real.contiguous()), s=(H, W), dim=(-2, -1), norm="ortho")
    return out.to(out_dtype).contiguous()


def fno_2d_spectral_conv(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
) -> torch.Tensor:
    """Plain CANN-Bench golden (4 real GEMMs, Ascend 910B3 CANN 8.3 compatible)."""
    return _core(x, w1, w2, None)


def fno_2d_spectral_conv_oracle(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(x, w1, w2, None)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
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
    assert 2 * M1 <= H and M2 <= W // 2 + 1

    vr = case_cfg.get("value_range")
    scale = 1.0 / math.sqrt(C_in * C_out)
    x = _sample_tensor((B, C_in, H, W), g, vr, device, dtype, scale=1.0)
    w_vr = [vr[0] * scale, vr[1] * scale] if vr is not None else None
    w1 = _sample_tensor((C_in, C_out, M1, M2, 2), g, w_vr, device, dtype, scale=scale)
    w2 = _sample_tensor((C_in, C_out, M1, M2, 2), g, w_vr, device, dtype, scale=scale)
    return {"x": x, "w1": w1, "w2": w2}


def golden_forward(
    inputs: dict[str, torch.Tensor],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    return {"out": _core(inputs["x"], inputs["w1"], inputs["w2"], compute_dtype)}


def self_test() -> None:
    H, W, M1, M2 = 16, 16, 4, 4
    yy = torch.arange(H, dtype=torch.float64)[:, None]
    xx = torch.arange(W, dtype=torch.float64)[None, :]
    low_wave = torch.cos(2.0 * math.pi * (2 * yy / H + 1 * xx / W))
    high_wave = torch.cos(2.0 * math.pi * (6 * yy / H + 5 * xx / W))
    x = (low_wave + high_wave).view(1, 1, H, W)

    w1 = torch.zeros((1, 1, M1, M2, 2), dtype=torch.float64)
    w2 = torch.zeros((1, 1, M1, M2, 2), dtype=torch.float64)
    w1[..., 0] = 1.0
    w2[..., 0] = 1.0

    out = fno_2d_spectral_conv_oracle(x, w1, w2)
    err = (out[0, 0] - low_wave).abs().max().item()
    assert err < 1e-12, f"Low-pass filter analytical check failed: max_err={err}"

    # Verify 4-real-GEMM matches complex einsum to machine epsilon
    cfg = {"B": 2, "C_in": 3, "C_out": 2, "H": 10, "W": 12, "M1": 3, "M2": 3, "seed": 42}
    inp = get_inputs(cfg, dtype=torch.float64)
    out_real = fno_2d_spectral_conv_oracle(inp["x"], inp["w1"], inp["w2"])
    x_ft = torch.fft.rfft2(inp["x"], dim=(-2, -1), norm="ortho")
    out_ft = torch.zeros((2, 2, 10, 7), dtype=torch.complex128)
    out_ft[:, :, :3, :3] = torch.einsum("bihw,iohw->bohw", x_ft[:, :, :3, :3], torch.view_as_complex(inp["w1"]))
    out_ft[:, :, -3:, :3] = torch.einsum("bihw,iohw->bohw", x_ft[:, :, -3:, :3], torch.view_as_complex(inp["w2"]))
    out_ref = torch.fft.irfft2(out_ft, s=(10, 12), dim=(-2, -1), norm="ortho")
    assert (out_real - out_ref).abs().max().item() < 1e-13

    x_g = inp["x"].clone().requires_grad_(True)
    w1_g = inp["w1"].clone().requires_grad_(True)
    w2_g = inp["w2"].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(fno_2d_spectral_conv_oracle, (x_g, w1_g, w2_g), eps=1e-6, atol=1e-6)
    print("[PASS] M1-L3-04 fno_2d_spectral_conv self_test")


if __name__ == "__main__":
    self_test()
