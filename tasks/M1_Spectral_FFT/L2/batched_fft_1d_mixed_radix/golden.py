"""Golden reference for M1-L2-01: batched_fft_1d_mixed_radix.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`batched_fft_1d_mixed_radix` / `batched_fft_1d_mixed_radix_oracle`)
and ASK standalone runner (`get_inputs` / `golden_forward` / `self_test`).
"""

from __future__ import annotations

import math
from typing import Any

import torch


def _core(x: torch.Tensor, compute_dtype: torch.dtype | None) -> torch.Tensor:
    out_dtype = x.dtype
    xc = x.to(compute_dtype) if compute_dtype is not None else x
    y_complex = torch.fft.rfft(xc, dim=-1, norm="ortho")
    y_packed = torch.view_as_real(y_complex).contiguous()
    return y_packed.to(out_dtype)


def batched_fft_1d_mixed_radix(x: torch.Tensor) -> torch.Tensor:
    """Plain CANN-Bench golden (executes in native/fp32 dtype)."""
    return _core(x, None)


def batched_fft_1d_mixed_radix_oracle(x: torch.Tensor) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(x, None)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))
    B = int(case_cfg["B"])
    N = int(case_cfg["N"])
    vr = case_cfg.get("value_range")
    if vr is not None:
        lo, hi = float(vr[0]), float(vr[1])
        x = torch.rand((B, N), generator=g, dtype=torch.float64) * (hi - lo) + lo
    else:
        x = torch.randn((B, N), generator=g, dtype=torch.float64)
    return {"x": x.to(device=device, dtype=dtype)}


def golden_forward(
    inputs: dict[str, torch.Tensor],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    return {"out": _core(inputs["x"], compute_dtype)}


def self_test() -> None:
    N = 120
    k0 = 7
    n = torch.arange(N, dtype=torch.float64)
    x_cos = torch.cos(2.0 * math.pi * k0 * n / N).unsqueeze(0)
    y = batched_fft_1d_mixed_radix_oracle(x_cos)[0]
    expected_amp = math.sqrt(N) / 2.0
    assert abs(y[k0, 0].item() - expected_amp) < 1e-12
    assert abs(y[k0, 1].item()) < 1e-12
    mask = torch.ones(y.shape[0], dtype=torch.bool)
    mask[k0] = False
    assert y[mask].abs().max().item() < 1e-12

    for N_test in (96, 105, 210):
        inp = get_inputs({"B": 4, "N": N_test, "seed": N_test}, dtype=torch.float64)
        out = golden_forward(inp, compute_dtype=torch.float64)["out"]
        energy_space = (inp["x"] ** 2).sum(dim=-1)
        mag2 = out[..., 0] ** 2 + out[..., 1] ** 2
        weights = torch.full((out.shape[1],), 2.0, dtype=torch.float64)
        weights[0] = 1.0
        if N_test % 2 == 0:
            weights[-1] = 1.0
        energy_freq = (mag2 * weights).sum(dim=-1)
        assert (energy_space - energy_freq).abs().max().item() < 1e-10, f"Parseval failed for N={N_test}"
        recon = torch.fft.irfft(torch.view_as_complex(out), n=N_test, dim=-1, norm="ortho")
        assert (recon - inp["x"]).abs().max().item() < 1e-12, f"Roundtrip failed for N={N_test}"

    x_gc = get_inputs({"B": 2, "N": 30, "seed": 9}, dtype=torch.float64)["x"].requires_grad_(True)
    assert torch.autograd.gradcheck(batched_fft_1d_mixed_radix_oracle, (x_gc,), eps=1e-6, atol=1e-6)
    print("[PASS] M1-L2-01 batched_fft_1d_mixed_radix self_test")


if __name__ == "__main__":
    self_test()
