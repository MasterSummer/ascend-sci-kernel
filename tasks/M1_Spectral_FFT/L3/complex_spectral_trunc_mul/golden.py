"""Golden reference for M1-L3-08: complex_spectral_trunc_mul.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`complex_spectral_trunc_mul` / `complex_spectral_trunc_mul_oracle`)
and ASK standalone runner (`get_inputs` / `golden_forward` / `self_test`).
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


def _cmul_2d(a: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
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

    B, _, H, W_f, _ = x.shape
    _, C_out, M1, M2, _ = w1.shape

    out = torch.zeros((B, C_out, H, W_f, 2), device=x.device, dtype=x.dtype)
    out[:, :, :M1, :M2, :] = _cmul_2d(x[:, :, :M1, :M2, :], w1)
    out[:, :, -M1:, :M2, :] = _cmul_2d(x[:, :, -M1:, :M2, :], w2)
    return out.to(out_dtype).contiguous()


def complex_spectral_trunc_mul(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
) -> torch.Tensor:
    """Plain CANN-Bench golden (4 real GEMMs, 100% NPU-safe without complex bmm)."""
    return _core(x, w1, w2, None)


def complex_spectral_trunc_mul_oracle(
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
    W_f = int(case_cfg["W_f"])
    M1 = int(case_cfg["M1"])
    M2 = int(case_cfg["M2"])
    assert 2 * M1 <= H and M2 <= W_f, "Invalid mode truncation bounds"

    vr = case_cfg.get("value_range")
    scale = 1.0 / math.sqrt(C_in)
    x = _sample_tensor((B, C_in, H, W_f, 2), g, vr, device, dtype, scale=1.0)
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
    cfg = {"B": 2, "C_in": 4, "C_out": 3, "H": 10, "W_f": 6, "M1": 3, "M2": 4, "seed": 7}
    inp = get_inputs(cfg, device="cpu", dtype=torch.float64)
    out = complex_spectral_trunc_mul_oracle(inp["x"], inp["w1"], inp["w2"])

    xc = torch.view_as_complex(inp["x"].contiguous())
    w1c = torch.view_as_complex(inp["w1"].contiguous())
    w2c = torch.view_as_complex(inp["w2"].contiguous())
    ref = torch.zeros((2, 3, 10, 6), dtype=torch.complex128)
    ref[:, :, :3, :4] = torch.einsum("bihw,iohw->bohw", xc[:, :, :3, :4], w1c)
    ref[:, :, -3:, :4] = torch.einsum("bihw,iohw->bohw", xc[:, :, -3:, :4], w2c)
    err = (out - torch.view_as_real(ref)).abs().max().item()
    assert err < 1e-13, f"Complex cross-check failed: max_err={err}"
    assert out[:, :, 3:7, :, :].abs().max().item() == 0.0
    assert out[:, :, :, 4:, :].abs().max().item() == 0.0

    x = inp["x"].clone().requires_grad_(True)
    w1 = inp["w1"].clone().requires_grad_(True)
    w2 = inp["w2"].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(complex_spectral_trunc_mul_oracle, (x, w1, w2), eps=1e-6, atol=1e-6)
    print("[PASS] M1-L3-08 complex_spectral_trunc_mul self_test")


if __name__ == "__main__":
    self_test()
