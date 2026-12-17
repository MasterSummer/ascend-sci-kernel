"""Golden reference for M1-L4-03: fno_3d_spectral_conv.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Decomposes all 4 3D octant complex channel contractions into 4 real einsums
(zero complex bmm/matmul, 100% Ascend CANN 8.3 safe).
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
    """3D complex channel contraction via 4 real einsums (Ascend CANN 8.3 safe)."""
    ar, ai = a[..., 0], a[..., 1]
    wr, wi = w[..., 0], w[..., 1]
    real = torch.einsum("bidhw,iodhw->bodhw", ar, wr) - torch.einsum("bidhw,iodhw->bodhw", ai, wi)
    imag = torch.einsum("bidhw,iodhw->bodhw", ar, wi) + torch.einsum("bidhw,iodhw->bodhw", ai, wr)
    return torch.stack((real, imag), dim=-1)


def _core(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w3: torch.Tensor,
    w4: torch.Tensor,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    out_dtype = x.dtype
    if compute_dtype is not None:
        x = x.to(compute_dtype)
        w1 = w1.to(compute_dtype)
        w2 = w2.to(compute_dtype)
        w3 = w3.to(compute_dtype)
        w4 = w4.to(compute_dtype)

    B, _, D, H, W = x.shape
    _, C_out, M1, M2, M3, _ = w1.shape

    x_ft_real = torch.view_as_real(torch.fft.rfftn(x, dim=(-3, -2, -1), norm="ortho"))
    out_ft_real = torch.zeros((B, C_out, D, H, W // 2 + 1, 2), device=x.device, dtype=x.dtype)
    out_ft_real[:, :, :M1, :M2, :M3, :] = _cmul_3d_real_packed(x_ft_real[:, :, :M1, :M2, :M3, :], w1)
    out_ft_real[:, :, -M1:, :M2, :M3, :] = _cmul_3d_real_packed(x_ft_real[:, :, -M1:, :M2, :M3, :], w2)
    out_ft_real[:, :, :M1, -M2:, :M3, :] = _cmul_3d_real_packed(x_ft_real[:, :, :M1, -M2:, :M3, :], w3)
    out_ft_real[:, :, -M1:, -M2:, :M3, :] = _cmul_3d_real_packed(x_ft_real[:, :, -M1:, -M2:, :M3, :], w4)

    out = torch.fft.irfftn(
        torch.view_as_complex(out_ft_real.contiguous()),
        s=(D, H, W),
        dim=(-3, -2, -1),
        norm="ortho",
    )
    return out.to(out_dtype).contiguous()


def fno_3d_spectral_conv(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w3: torch.Tensor,
    w4: torch.Tensor,
) -> torch.Tensor:
    """Plain CANN-Bench golden (4 real GEMMs per octant, Ascend CANN 8.3 safe)."""
    return _core(x, w1, w2, w3, w4, None)


def fno_3d_spectral_conv_oracle(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w3: torch.Tensor,
    w4: torch.Tensor,
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(x, w1, w2, w3, w4, None)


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
    D = int(case_cfg["D"])
    H = int(case_cfg["H"])
    W = int(case_cfg["W"])
    M1 = int(case_cfg["M1"])
    M2 = int(case_cfg["M2"])
    M3 = int(case_cfg["M3"])
    assert 2 * M1 <= D and 2 * M2 <= H and M3 <= W // 2 + 1

    vr = case_cfg.get("value_range")
    scale = 1.0 / math.sqrt(C_in * C_out)
    x = _sample_tensor((B, C_in, D, H, W), g, vr, device, dtype, scale=1.0)
    w_vr = [vr[0] * scale, vr[1] * scale] if vr is not None else None
    wshape = (C_in, C_out, M1, M2, M3, 2)
    w1 = _sample_tensor(wshape, g, w_vr, device, dtype, scale=scale)
    w2 = _sample_tensor(wshape, g, w_vr, device, dtype, scale=scale)
    w3 = _sample_tensor(wshape, g, w_vr, device, dtype, scale=scale)
    w4 = _sample_tensor(wshape, g, w_vr, device, dtype, scale=scale)
    return {"x": x, "w1": w1, "w2": w2, "w3": w3, "w4": w4}


def golden_forward(
    inputs: dict[str, torch.Tensor],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(inputs["x"], inputs["w1"], inputs["w2"], inputs["w3"], inputs["w4"], compute_dtype)
    return {"out": out}


def self_test() -> None:
    # 1. Analytical 3D low-pass filter check
    D, H, W = 12, 12, 12
    M1, M2, M3 = 3, 3, 3
    zz = torch.arange(D, dtype=torch.float64)[:, None, None]
    yy = torch.arange(H, dtype=torch.float64)[None, :, None]
    xx = torch.arange(W, dtype=torch.float64)[None, None, :]
    low_wave = torch.cos(2.0 * math.pi * (1 * zz / D + 2 * yy / H + 1 * xx / W))
    high_wave = torch.cos(2.0 * math.pi * (5 * zz / D + 5 * yy / H + 4 * xx / W))
    x = (low_wave + high_wave).view(1, 1, D, H, W)

    ws = []
    for _ in range(4):
        w = torch.zeros((1, 1, M1, M2, M3, 2), dtype=torch.float64)
        w[..., 0] = 1.0
        ws.append(w)
    out = fno_3d_spectral_conv_oracle(x, ws[0], ws[1], ws[2], ws[3])
    assert (out[0, 0] - low_wave).abs().max().item() < 1e-12, "3D low-pass check failed"

    # 2. Cross-check 4-real-GEMM vs explicit complex128 einsum
    cfg = {"B": 2, "C_in": 3, "C_out": 2, "D": 8, "H": 6, "W": 8, "M1": 2, "M2": 2, "M3": 3, "seed": 17}
    inp = get_inputs(cfg, dtype=torch.float64)
    out_real = fno_3d_spectral_conv_oracle(inp["x"], inp["w1"], inp["w2"], inp["w3"], inp["w4"])
    x_ft = torch.fft.rfftn(inp["x"], dim=(-3, -2, -1), norm="ortho")
    out_ft = torch.zeros((2, 2, 8, 6, 5), dtype=torch.complex128)
    out_ft[:, :, :2, :2, :3] = torch.einsum("bidhw,iodhw->bodhw", x_ft[:, :, :2, :2, :3], torch.view_as_complex(inp["w1"]))
    out_ft[:, :, -2:, :2, :3] = torch.einsum("bidhw,iodhw->bodhw", x_ft[:, :, -2:, :2, :3], torch.view_as_complex(inp["w2"]))
    out_ft[:, :, :2, -2:, :3] = torch.einsum("bidhw,iodhw->bodhw", x_ft[:, :, :2, -2:, :3], torch.view_as_complex(inp["w3"]))
    out_ft[:, :, -2:, -2:, :3] = torch.einsum("bidhw,iodhw->bodhw", x_ft[:, :, -2:, -2:, :3], torch.view_as_complex(inp["w4"]))
    out_ref = torch.fft.irfftn(out_ft, s=(8, 6, 8), dim=(-3, -2, -1), norm="ortho")
    assert (out_real - out_ref).abs().max().item() < 1e-13

    # 3. Autograd gradcheck
    inp_g = get_inputs({"B": 1, "C_in": 2, "C_out": 2, "D": 4, "H": 4, "W": 4, "M1": 2, "M2": 2, "M3": 2, "seed": 3}, dtype=torch.float64)
    args = tuple(inp_g[k].clone().requires_grad_(True) for k in ("x", "w1", "w2", "w3", "w4"))
    assert torch.autograd.gradcheck(fno_3d_spectral_conv_oracle, args, eps=1e-6, atol=1e-6)
    print("[PASS] M1-L4-03 fno_3d_spectral_conv self_test")


if __name__ == "__main__":
    self_test()
