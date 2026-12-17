"""Golden reference for M4-L3-06: hyena_short_long_gated_conv.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`hyena_short_long_gated_conv` /
`hyena_short_long_gated_conv_oracle`) and ASK standalone runner
(`get_inputs` / `golden_forward` / `self_test`).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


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


def _causal_short_dwconv(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    # x: [B, D, L], w: [D, K_s] with w[d, tau] multiplying x[b, d, t - tau]
    D, K_s = w.shape
    x_pad = F.pad(x, (K_s - 1, 0))
    # Flip kernel along last dim so F.conv1d computes sum_tau w[tau] * x[t - tau]
    w_conv = w.flip(-1).unsqueeze(1)  # [D, 1, K_s]
    return F.conv1d(x_pad, w_conv, groups=D)


def _core(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    short_w: torch.Tensor,
    long_h: torch.Tensor,
    d_skip: torch.Tensor,
    use_short_conv: bool,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    out_dtype = q.dtype
    if compute_dtype is not None:
        acc_dtype = compute_dtype
    elif q.dtype in (torch.float16, torch.bfloat16):
        acc_dtype = torch.float32
    else:
        acc_dtype = q.dtype

    qc = q.to(acc_dtype)
    kc = k.to(acc_dtype)
    vc = v.to(acc_dtype)
    swc = short_w.to(acc_dtype)
    lhc = long_h.to(acc_dtype)
    dsc = d_skip.to(acc_dtype)

    B, D, L = qc.shape

    if use_short_conv:
        qt = _causal_short_dwconv(qc, swc[0])
        kt = _causal_short_dwconv(kc, swc[1])
        vt = _causal_short_dwconv(vc, swc[2])
    else:
        qt, kt, vt = qc, kc, vc

    u = kt * vt  # [B, D, L]

    # Exact linear causal long depthwise convolution via zero-padded RFFT
    n_fft = max(2, 1 << (2 * L - 1).bit_length())
    u_f = torch.fft.rfft(u, n=n_fft, dim=-1)
    h_f = torch.fft.rfft(lhc, n=n_fft, dim=-1).unsqueeze(0)
    conv_long = torch.fft.irfft(u_f * h_f, n=n_fft, dim=-1)[..., :L]

    z = conv_long + dsc.view(1, D, 1) * u
    out = qt * z
    return out.to(out_dtype).contiguous()


def hyena_short_long_gated_conv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    short_w: torch.Tensor,
    long_h: torch.Tensor,
    d_skip: torch.Tensor,
    use_short_conv: bool = True,
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(q, k, v, short_w, long_h, d_skip, bool(use_short_conv), None)


def hyena_short_long_gated_conv_oracle(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    short_w: torch.Tensor,
    long_h: torch.Tensor,
    d_skip: torch.Tensor,
    use_short_conv: bool = True,
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(q, k, v, short_w, long_h, d_skip, bool(use_short_conv), None)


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
    K_s = int(case_cfg.get("K_s", 3))
    use_short_conv = bool(case_cfg.get("use_short_conv", True))
    vr = case_cfg.get("value_range")

    q = _sample_tensor((B, D, L), g, vr, device, dtype)
    k = _sample_tensor((B, D, L), g, vr, device, dtype)
    v = _sample_tensor((B, D, L), g, vr, device, dtype)

    sw_scale = 1.0 / math.sqrt(K_s)
    sw_vr = [vr[0] * sw_scale, vr[1] * sw_scale] if vr is not None else None
    short_w = _sample_tensor((3, D, K_s), g, sw_vr, device, dtype, scale=sw_scale)

    # Exponentially decaying Hyena impulse response (realistic & well-conditioned for large L)
    decay = torch.exp(-torch.linspace(0.0, 4.0, L, dtype=torch.float64)).view(1, L)
    lh_scale = 1.0 / math.sqrt(min(L, 64))
    if vr is not None:
        lo, hi = float(vr[0]) * lh_scale, float(vr[1]) * lh_scale
        raw_h = torch.rand((D, L), generator=g, dtype=torch.float64) * (hi - lo) + lo
    else:
        raw_h = torch.randn((D, L), generator=g, dtype=torch.float64) * lh_scale
    long_h = (raw_h * decay).to(device=device, dtype=dtype)

    d_skip = _sample_tensor((D,), g, vr, device, dtype, scale=0.5)

    return {
        "q": q,
        "k": k,
        "v": v,
        "short_w": short_w,
        "long_h": long_h,
        "d_skip": d_skip,
        "use_short_conv": use_short_conv,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(
        inputs["q"],
        inputs["k"],
        inputs["v"],
        inputs["short_w"],
        inputs["long_h"],
        inputs["d_skip"],
        bool(inputs.get("use_short_conv", True)),
        compute_dtype,
    )
    return {"out": out}


def self_test() -> None:
    cfg = {"B": 2, "D": 4, "L": 15, "K_s": 4, "use_short_conv": True, "seed": 71}
    inp = get_inputs(cfg, device="cpu", dtype=torch.float64)
    out = hyena_short_long_gated_conv_oracle(
        inp["q"], inp["k"], inp["v"], inp["short_w"], inp["long_h"], inp["d_skip"], True
    )

    # 1. Exact O(L^2) time-domain causal convolution cross-check
    B, D, L = inp["q"].shape
    K_s = inp["short_w"].shape[-1]
    streams = []
    for idx, x in enumerate((inp["q"], inp["k"], inp["v"])):
        y = torch.zeros_like(x)
        for t in range(L):
            for tau in range(min(K_s, t + 1)):
                y[:, :, t] += inp["short_w"][idx, :, tau].unsqueeze(0) * x[:, :, t - tau]
        streams.append(y)
    qt, kt, vt = streams
    u = kt * vt
    z = torch.zeros_like(u)
    for t in range(L):
        for tau in range(t + 1):
            z[:, :, t] += inp["long_h"][:, tau].unsqueeze(0) * u[:, :, t - tau]
        z[:, :, t] += inp["d_skip"].unsqueeze(0) * u[:, :, t]
    ref = qt * z
    err = (out - ref).abs().max().item()
    assert err < 1e-12, f"Time-domain causal conv mismatch: err={err}"

    # 2. Strict causality: perturbing inputs at t >= 8 must not affect out[:, :, :8]
    q_p = inp["q"].clone()
    k_p = inp["k"].clone()
    v_p = inp["v"].clone()
    q_p[:, :, 8:] += 5.0
    k_p[:, :, 8:] -= 3.0
    v_p[:, :, 8:] *= -2.0
    out_p = hyena_short_long_gated_conv_oracle(
        q_p, k_p, v_p, inp["short_w"], inp["long_h"], inp["d_skip"], True
    )
    causal_err = (out[:, :, :8] - out_p[:, :, :8]).abs().max().item()
    assert causal_err < 1e-12, f"Causality violated: err={causal_err}"

    # 3. Gradcheck
    qg = inp["q"][:1, :2, :6].clone().requires_grad_(True)
    kg = inp["k"][:1, :2, :6].clone().requires_grad_(True)
    vg = inp["v"][:1, :2, :6].clone().requires_grad_(True)
    swg = inp["short_w"][:, :2, :3].clone().requires_grad_(True)
    lhg = inp["long_h"][:2, :6].clone().requires_grad_(True)
    dsg = inp["d_skip"][:2].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda q_, k_, v_, sw_, lh_, ds_: hyena_short_long_gated_conv_oracle(q_, k_, v_, sw_, lh_, ds_, True),
        (qg, kg, vg, swg, lhg, dsg),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M4-L3-06 hyena_short_long_gated_conv self_test")


if __name__ == "__main__":
    self_test()
