"""Golden reference for M1-L4-01: flash_fft_long_conv.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Implements causal depthwise long FFT convolution with optional frequency sparsity
and feedthrough skip connection (FlashFFTConv / Evo 2 / Hyena), using explicit
real/imag multiplication (Ascend CANN 8.3 safe).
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
    d_skip: torch.Tensor,
    fft_size: int,
    freq_keep_ratio: float,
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
    dc = d_skip.to(work_dt)

    _B, D, L = uc.shape
    D_k, L_k = kc.shape
    assert D == D_k and dc.shape == (D,), f"Channel mismatch: u={uc.shape}, k={kc.shape}, d_skip={dc.shape}"
    min_fft = L + L_k - 1
    n_fft = _next_pow2(min_fft) if fft_size <= 0 else int(fft_size)
    assert n_fft >= min_fft, f"fft_size={n_fft} must be >= L + L_k - 1 = {min_fft}"

    U = torch.view_as_real(torch.fft.rfft(uc, n=n_fft, dim=-1))  # [B, D, N_f, 2]
    K = torch.view_as_real(torch.fft.rfft(kc, n=n_fft, dim=-1))  # [D, N_f, 2]
    N_f = U.shape[2]
    kept = max(1, min(N_f, int(math.ceil(N_f * float(freq_keep_ratio)))))

    # Explicit real/imag complex pointwise multiply on kept frequencies
    ur, ui = U[:, :, :kept, 0], U[:, :, :kept, 1]
    kr, ki = K[None, :, :kept, 0], K[None, :, :kept, 1]
    yr = ur * kr - ui * ki
    yi = ur * ki + ui * kr

    if kept < N_f:
        Y_real = torch.zeros_like(U)
        Y_real[:, :, :kept, 0] = yr
        Y_real[:, :, :kept, 1] = yi
    else:
        Y_real = torch.stack((yr, yi), dim=-1)

    y_conv = torch.fft.irfft(torch.view_as_complex(Y_real.contiguous()), n=n_fft, dim=-1)[..., :L]
    out = y_conv + dc.view(1, D, 1) * uc
    return out.to(out_dtype).contiguous()


def flash_fft_long_conv(
    u: torch.Tensor,
    k: torch.Tensor,
    d_skip: torch.Tensor,
    fft_size: int = 0,
    freq_keep_ratio: float = 1.0,
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(u, k, d_skip, fft_size, freq_keep_ratio, None)


def flash_fft_long_conv_oracle(
    u: torch.Tensor,
    k: torch.Tensor,
    d_skip: torch.Tensor,
    fft_size: int = 0,
    freq_keep_ratio: float = 1.0,
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(u, k, d_skip, fft_size, freq_keep_ratio, None)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))
    B = int(case_cfg["B"])
    D = int(case_cfg["D"])
    L = int(case_cfg["L"])
    L_k = int(case_cfg.get("L_k", L))
    fft_size = int(case_cfg.get("fft_size", 0))
    freq_keep_ratio = float(case_cfg.get("freq_keep_ratio", 1.0))
    vr = case_cfg.get("value_range")

    # Decaying kernel envelope (like Hyena / S4 exponential decay) keeps output well-conditioned
    decay = torch.exp(-torch.linspace(0.0, 4.0, L_k, dtype=torch.float64)).unsqueeze(0) / math.sqrt(L_k)
    if vr is not None:
        lo, hi = float(vr[0]), float(vr[1])
        u = torch.rand((B, D, L), generator=g, dtype=torch.float64) * (hi - lo) + lo
        k = (torch.rand((D, L_k), generator=g, dtype=torch.float64) * (hi - lo) + lo) * decay
        d_skip = torch.rand((D,), generator=g, dtype=torch.float64) * (hi - lo) + lo
    else:
        u = torch.randn((B, D, L), generator=g, dtype=torch.float64)
        k = torch.randn((D, L_k), generator=g, dtype=torch.float64) * decay
        d_skip = torch.randn((D,), generator=g, dtype=torch.float64) * 0.5

    return {
        "u": u.to(device=device, dtype=dtype).contiguous(),
        "k": k.to(device=device, dtype=dtype).contiguous(),
        "d_skip": d_skip.to(device=device, dtype=dtype).contiguous(),
        "fft_size": fft_size,
        "freq_keep_ratio": freq_keep_ratio,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(
        inputs["u"],
        inputs["k"],
        inputs["d_skip"],
        int(inputs.get("fft_size", 0)),
        float(inputs.get("freq_keep_ratio", 1.0)),
        compute_dtype,
    )
    return {"out": out}


def self_test() -> None:
    # 1. Exact agreement with direct O(L^2) time-domain causal linear convolution
    g = torch.Generator().manual_seed(101)
    B, D, L, L_k = 2, 4, 37, 19
    u = torch.randn((B, D, L), generator=g, dtype=torch.float64)
    k = torch.randn((D, L_k), generator=g, dtype=torch.float64) * 0.3
    d_skip = torch.randn((D,), generator=g, dtype=torch.float64)

    out = flash_fft_long_conv_oracle(u, k, d_skip, fft_size=0, freq_keep_ratio=1.0)
    ref = torch.zeros_like(u)
    for t in range(L):
        jmax = min(t + 1, L_k)
        # sum_{j=0}^{jmax-1} k[:, j] * u[:, :, t - j]
        u_slice = u[:, :, t - jmax + 1 : t + 1].flip(-1)
        ref[:, :, t] = (u_slice * k[:, :jmax].unsqueeze(0)).sum(dim=-1) + d_skip.unsqueeze(0) * u[:, :, t]
    assert (out - ref).abs().max().item() < 1e-12, "Direct causal conv mismatch"

    # 2. Strict causality check: modifying future token u[:, :, t0:] must NOT change out[:, :, :t0]
    t0 = 15
    u_mod = u.clone()
    u_mod[:, :, t0:] += 7.5
    out_mod = flash_fft_long_conv_oracle(u_mod, k, d_skip, fft_size=0, freq_keep_ratio=1.0)
    assert (out_mod[:, :, :t0] - out[:, :, :t0]).abs().max().item() < 1e-12, "Causality violated!"

    # 3. Frequency sparsity check: pure high-frequency cosine is eliminated when freq_keep_ratio=0.25
    L_sp = 64
    t = torch.arange(L_sp, dtype=torch.float64)
    u_hi = torch.cos(2.0 * math.pi * 24 * t / L_sp).view(1, 1, L_sp)
    k_imp = torch.zeros((1, L_sp), dtype=torch.float64)
    k_imp[0, 0] = 1.0
    d_zero = torch.zeros((1,), dtype=torch.float64)
    out_sp = flash_fft_long_conv_oracle(u_hi, k_imp, d_zero, fft_size=128, freq_keep_ratio=0.25)
    # High freq bin 24*2=48 > 65*0.25=17 should be strongly attenuated vs full pass
    out_full = flash_fft_long_conv_oracle(u_hi, k_imp, d_zero, fft_size=128, freq_keep_ratio=1.0)
    assert (out_full - u_hi).abs().max().item() < 1e-12
    assert out_sp.norm().item() < 0.25 * out_full.norm().item()

    # 4. Autograd gradcheck
    ug = u[:1, :2, :12].clone().requires_grad_(True)
    kg = k[:2, :7].clone().requires_grad_(True)
    dg = d_skip[:2].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda a, b, c: flash_fft_long_conv_oracle(a, b, c, fft_size=0, freq_keep_ratio=0.75),
        (ug, kg, dg),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M1-L4-01 flash_fft_long_conv self_test")


if __name__ == "__main__":
    self_test()
