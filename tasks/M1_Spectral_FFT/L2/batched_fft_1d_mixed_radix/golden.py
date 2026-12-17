"""Golden reference for M1-L2-01: batched_fft_1d_mixed_radix.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
"""

from __future__ import annotations

import math
from typing import Any

import torch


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
    x = inputs["x"]
    out_dtype = x.dtype
    if compute_dtype is not None:
        x = x.to(compute_dtype)
    y_complex = torch.fft.rfft(x, dim=-1, norm="ortho")
    y_packed = torch.view_as_real(y_complex).contiguous()
    return {"out": y_packed.to(out_dtype)}


def self_test() -> None:
    # 1. Analytical cosine peak test on mixed-radix N=120 (2^3 * 3 * 5)
    N = 120
    k0 = 7
    n = torch.arange(N, dtype=torch.float64)
    x_cos = torch.cos(2.0 * math.pi * k0 * n / N).unsqueeze(0)
    y = golden_forward({"x": x_cos}, compute_dtype=torch.float64)["out"][0]
    expected_amp = math.sqrt(N) / 2.0
    assert abs(y[k0, 0].item() - expected_amp) < 1e-12
    assert abs(y[k0, 1].item()) < 1e-12
    # All other bins must be ~0
    mask = torch.ones(y.shape[0], dtype=torch.bool)
    mask[k0] = False
    assert y[mask].abs().max().item() < 1e-12

    # 2. Parseval energy conservation + IRFFT round-trip on even (96) and odd-factor (210, 105)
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

    # 3. Autograd gradcheck on small mixed-radix N=30 (2*3*5)
    x_gc = get_inputs({"B": 2, "N": 30, "seed": 9}, dtype=torch.float64)["x"].requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda t: golden_forward({"x": t}, compute_dtype=torch.float64)["out"],
        (x_gc,),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M1-L2-01 batched_fft_1d_mixed_radix self_test")


if __name__ == "__main__":
    self_test()
