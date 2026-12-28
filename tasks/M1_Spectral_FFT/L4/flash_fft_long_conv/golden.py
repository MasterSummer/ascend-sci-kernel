"""Golden reference for M1-L4-01: flash_fft_long_conv.

Source-grounded v1.0 extraction from HazyResearch/flash-fft-conv
(`flashfftconv/conv.py`: `FlashFFTConv.forward`, `FlashFFTConvFunc`, `GatedFlashFFTConvFunc`).
Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Implements exact causal depthwise long FFT convolution with optional fused input/output
gating (`pregate`, `postgate`) matching `FlashFFTConv(seqlen=N).forward(u, k, pregate, postgate)`,
using explicit real/imag complex pointwise multiplication (Ascend CANN 8.3 safe).
"""

from __future__ import annotations

import math
from typing import Any

import torch


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


def _core(
    u: torch.Tensor,
    k: torch.Tensor,
    pregate: torch.Tensor,
    postgate: torch.Tensor,
    fft_size: int,
    gated: bool,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    out_dtype = u.dtype
    if compute_dtype is not None:
        work_dt = compute_dtype
    elif u.dtype in (torch.float16, torch.bfloat16):
        work_dt = torch.float32
    else:
        work_dt = u.dtype

    uc = u.to(work_dt)
    kc = k.to(work_dt)
    B, H, L = uc.shape
    H_k, L_k = kc.shape
    assert H == H_k, f"Channel mismatch: u={uc.shape}, k={kc.shape}"

    min_fft = L + L_k - 1
    n_fft = _next_pow2(min_fft) if fft_size <= 0 else int(fft_size)
    assert n_fft >= min_fft, f"fft_size={n_fft} must be >= L + L_k - 1 = {min_fft}"

    # 1. Optional pregate (exact GatedFlashFFTConvFunc path)
    if gated:
        assert pregate.shape == uc.shape and postgate.shape == uc.shape
        u_in = uc * pregate.to(work_dt)
    else:
        u_in = uc

    # 2. Zero-padded 1D RFFT of u_in and k to length n_fft (exact linear causal convolution)
    U = torch.view_as_real(torch.fft.rfft(u_in, n=n_fft, dim=-1))  # [B, H, N_f, 2]
    K = torch.view_as_real(torch.fft.rfft(kc, n=n_fft, dim=-1))    # [H, N_f, 2]

    # 3. Explicit real/imag pointwise complex multiplication (Ascend CANN 8.3 safe)
    ur, ui = U[..., 0], U[..., 1]
    kr, ki = K[None, ..., 0], K[None, ..., 1]
    yr = ur * kr - ui * ki
    yi = ur * ki + ui * kr
    Y = torch.view_as_complex(torch.stack((yr, yi), dim=-1).contiguous())

    # 4. Inverse 1D RFFT + causal truncation to [:L] + optional postgate
    y = torch.fft.irfft(Y, n=n_fft, dim=-1)[..., :L]
    if gated:
        y = y * postgate.to(work_dt)
    return y.to(out_dtype).contiguous()


def flash_fft_long_conv(
    u: torch.Tensor,
    k: torch.Tensor,
    pregate: torch.Tensor,
    postgate: torch.Tensor,
    fft_size: int = 0,
    gated: bool = True,
) -> torch.Tensor:
    """Plain CANN-Bench golden (matches FlashFFTConv.forward ungated/gated paths)."""
    return _core(u, k, pregate, postgate, fft_size, gated, None)


def flash_fft_long_conv_oracle(
    u: torch.Tensor,
    k: torch.Tensor,
    pregate: torch.Tensor,
    postgate: torch.Tensor,
    fft_size: int = 0,
    gated: bool = True,
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(u, k, pregate, postgate, fft_size, gated, None)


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
    L = int(case_cfg["L"])
    L_k = int(case_cfg.get("L_k", L))
    fft_size = int(case_cfg.get("fft_size", 0))
    gated = bool(case_cfg.get("gated", True))
    vr = case_cfg.get("value_range")

    # Exponentially decaying kernel envelope (as in Hyena / S4 / Evo 2 long filters)
    decay = torch.exp(-torch.linspace(0.0, 4.0, L_k, dtype=torch.float64)).unsqueeze(0) / math.sqrt(L_k)
    if vr is not None:
        lo, hi = float(vr[0]), float(vr[1])
        u = torch.rand((B, H, L), generator=g, dtype=torch.float64) * (hi - lo) + lo
        k = (torch.rand((H, L_k), generator=g, dtype=torch.float64) * (hi - lo) + lo) * decay
        if gated:
            pregate = torch.rand((B, H, L), generator=g, dtype=torch.float64) * (hi - lo) + lo
            postgate = torch.rand((B, H, L), generator=g, dtype=torch.float64) * (hi - lo) + lo
        else:
            pregate = torch.ones((B, H, L), dtype=torch.float64)
            postgate = torch.ones((B, H, L), dtype=torch.float64)
    else:
        u = torch.randn((B, H, L), generator=g, dtype=torch.float64)
        k = torch.randn((H, L_k), generator=g, dtype=torch.float64) * decay
        if gated:
            pregate = torch.randn((B, H, L), generator=g, dtype=torch.float64)
            postgate = torch.randn((B, H, L), generator=g, dtype=torch.float64)
        else:
            pregate = torch.ones((B, H, L), dtype=torch.float64)
            postgate = torch.ones((B, H, L), dtype=torch.float64)

    return {
        "u": u.to(device=device, dtype=dtype).contiguous(),
        "k": k.to(device=device, dtype=dtype).contiguous(),
        "pregate": pregate.to(device=device, dtype=dtype).contiguous(),
        "postgate": postgate.to(device=device, dtype=dtype).contiguous(),
        "fft_size": fft_size,
        "gated": gated,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(
        inputs["u"],
        inputs["k"],
        inputs["pregate"],
        inputs["postgate"],
        int(inputs.get("fft_size", 0)),
        bool(inputs.get("gated", True)),
        compute_dtype,
    )
    return {"out": out}


def self_test() -> None:
    # 1. Exact agreement with direct O(L^2) time-domain causal gated convolution
    g = torch.Generator().manual_seed(101)
    B, H, L, L_k = 2, 4, 37, 19
    u = torch.randn((B, H, L), generator=g, dtype=torch.float64)
    k = torch.randn((H, L_k), generator=g, dtype=torch.float64) * 0.3
    pre = torch.randn((B, H, L), generator=g, dtype=torch.float64)
    post = torch.randn((B, H, L), generator=g, dtype=torch.float64)

    out_gated = flash_fft_long_conv_oracle(u, k, pre, post, fft_size=0, gated=True)
    u_pre = u * pre
    ref_gated = torch.zeros_like(u)
    for t in range(L):
        jmax = min(t + 1, L_k)
        u_slice = u_pre[:, :, t - jmax + 1 : t + 1].flip(-1)
        ref_gated[:, :, t] = (u_slice * k[:, :jmax].unsqueeze(0)).sum(dim=-1) * post[:, :, t]
    assert (out_gated - ref_gated).abs().max().item() < 1e-12, "Direct gated causal conv mismatch"

    # 2. Ungated path equals gated path with unit gates
    ones = torch.ones_like(u)
    out_ungated = flash_fft_long_conv_oracle(u, k, pre, post, fft_size=0, gated=False)
    out_unit_gates = flash_fft_long_conv_oracle(u, k, ones, ones, fft_size=0, gated=True)
    assert (out_ungated - out_unit_gates).abs().max().item() < 1e-13

    # 3. Strict causality check: modifying future token u[:, :, t0:] must NOT change out[:, :, :t0]
    t0 = 15
    u_mod = u.clone()
    u_mod[:, :, t0:] += 7.5
    out_mod = flash_fft_long_conv_oracle(u_mod, k, pre, post, fft_size=0, gated=True)
    assert (out_mod[:, :, :t0] - out_gated[:, :, :t0]).abs().max().item() < 1e-12, "Causality violated!"

    # 4. Exact agreement with FlashFFTConv 2-factor Monarch DFT/IDFT (N=256 = 16x16)
    N, sN, Lm = 256, 16, 128
    n_idx = torch.arange(sN, dtype=torch.float64)
    k_idx = n_idx.view(-1, 1)
    F_m = torch.exp(-2j * math.pi * n_idx * k_idx / sN)
    IF_m = torch.exp(2j * math.pi * n_idx * k_idx / sN)
    tw_f = torch.exp(-2j * math.pi * k_idx * n_idx / N) / N
    tw_i = torch.exp(2j * math.pi * k_idx * n_idx / N)
    um = torch.randn((2, 3, Lm), generator=g, dtype=torch.float64)
    km = torch.randn((3, Lm), generator=g, dtype=torch.float64) * 0.2
    prem = torch.randn((2, 3, Lm), generator=g, dtype=torch.float64)
    postm = torch.randn((2, 3, Lm), generator=g, dtype=torch.float64)
    u_pad = torch.nn.functional.pad(um * prem, (0, N - Lm)).to(torch.complex128).reshape(2, 3, sN, sN)
    xm = ((u_pad.transpose(-1, -2) @ F_m).transpose(-1, -2) * tw_f) @ F_m
    kf = torch.fft.fft(km, n=N).reshape(3, sN, sN).transpose(-1, -2)
    ym = ((xm * kf) @ IF_m) * tw_i
    ym = (ym.transpose(-1, -2) @ IF_m).transpose(-1, -2).reshape(2, 3, N).real[..., :Lm] * postm
    y_gold = flash_fft_long_conv_oracle(um, km, prem, postm, fft_size=N, gated=True)
    assert (y_gold - ym).abs().max().item() < 1e-12, "Monarch 2-factor FFT mismatch"

    # 5. Autograd gradcheck
    ug = u[:1, :2, :12].clone().requires_grad_(True)
    kg = k[:2, :7].clone().requires_grad_(True)
    preg = pre[:1, :2, :12].clone().requires_grad_(True)
    postg = post[:1, :2, :12].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda a, b, c, d: flash_fft_long_conv_oracle(a, b, c, d, fft_size=0, gated=True),
        (ug, kg, preg, postg),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M1-L4-01 flash_fft_long_conv self_test")


if __name__ == "__main__":
    self_test()
