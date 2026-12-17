"""Golden reference for M1-L3-04: fno_2d_spectral_conv.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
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
    x, w1, w2 = inputs["x"], inputs["w1"], inputs["w2"]
    out_dtype = x.dtype
    if compute_dtype is not None:
        x = x.to(compute_dtype)
        w1 = w1.to(compute_dtype)
        w2 = w2.to(compute_dtype)

    B, _, H, W = x.shape
    _, C_out, M1, M2, _ = w1.shape

    x_ft = torch.fft.rfft2(x, dim=(-2, -1), norm="ortho")
    w1_c = torch.view_as_complex(w1.contiguous())
    w2_c = torch.view_as_complex(w2.contiguous())

    out_ft = torch.zeros((B, C_out, H, W // 2 + 1), device=x.device, dtype=x_ft.dtype)
    out_ft[:, :, :M1, :M2] = torch.einsum("bihw,iohw->bohw", x_ft[:, :, :M1, :M2], w1_c)
    out_ft[:, :, -M1:, :M2] = torch.einsum("bihw,iohw->bohw", x_ft[:, :, -M1:, :M2], w2_c)

    out = torch.fft.irfft2(out_ft, s=(H, W), dim=(-2, -1), norm="ortho")
    return {"out": out.to(out_dtype)}


def self_test() -> None:
    # 1. Analytical ideal low-pass filter test:
    # Identity weights pass low-frequency mode (kx=2, ky=1) unchanged and zero out high-frequency mode (kx=6, ky=5)
    H, W, M1, M2 = 16, 16, 4, 4
    yy = torch.arange(H, dtype=torch.float64)[:, None]
    xx = torch.arange(W, dtype=torch.float64)[None, :]
    low_wave = torch.cos(2.0 * math.pi * (2 * yy / H + 1 * xx / W))
    high_wave = torch.cos(2.0 * math.pi * (6 * yy / H + 5 * xx / W))
    x = (low_wave + high_wave).view(1, 1, H, W)

    w1 = torch.zeros((1, 1, M1, M2, 2), dtype=torch.float64)
    w2 = torch.zeros((1, 1, M1, M2, 2), dtype=torch.float64)
    w1[..., 0] = 1.0  # real identity = 1 + 0j
    w2[..., 0] = 1.0

    out = golden_forward({"x": x, "w1": w1, "w2": w2}, compute_dtype=torch.float64)["out"]
    err = (out[0, 0] - low_wave).abs().max().item()
    assert err < 1e-12, f"Low-pass filter analytical check failed: max_err={err}"

    # 2. Autograd gradcheck on small non-square grid (10x12)
    cfg = {"B": 2, "C_in": 2, "C_out": 2, "H": 10, "W": 12, "M1": 3, "M2": 3, "seed": 42}
    inp = get_inputs(cfg, dtype=torch.float64)
    x_g = inp["x"].clone().requires_grad_(True)
    w1_g = inp["w1"].clone().requires_grad_(True)
    w2_g = inp["w2"].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda a, b, c: golden_forward({"x": a, "w1": b, "w2": c}, compute_dtype=torch.float64)["out"],
        (x_g, w1_g, w2_g),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M1-L3-04 fno_2d_spectral_conv self_test")


if __name__ == "__main__":
    self_test()
