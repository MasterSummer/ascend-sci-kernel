"""Golden reference for M4-L4-05: earth_3d_shifted_window_attention.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`earth_3d_shifted_window_attention` /
`earth_3d_shifted_window_attention_oracle`) and ASK standalone runner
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


def _core(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    earth_bias: torch.Tensor,
    wp: int,
    wh: int,
    ww: int,
    shift_p: int,
    shift_h: int,
    shift_w: int,
    scale: float,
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
    bc = earth_bias.to(acc_dtype)

    B, P, H, W, NH, D = qc.shape
    assert wp >= 1 and wh >= 1 and ww >= 1, "Window dimensions must be >= 1"
    assert W % ww == 0, f"Periodic longitude W={W} must be divisible by ww={ww}"
    assert 0 <= shift_p < wp and 0 <= shift_h < wh and 0 <= shift_w < ww, "Invalid shifts"

    N_pw = (P + wp - 1) // wp
    N_hw = (H + wh - 1) // wh
    N_ww = W // ww
    P_pad = N_pw * wp
    H_pad = N_hw * wh
    pad_p = P_pad - P
    pad_h = H_pad - H
    M = wp * wh * ww

    assert bc.shape == (N_pw, N_hw, NH, 2 * wp - 1, 2 * wh - 1, 2 * ww - 1), (
        f"earth_bias shape {bc.shape} mismatch"
    )

    sc = float(scale) if float(scale) > 0.0 else (1.0 / math.sqrt(D))
    device = qc.device

    # 1. Zero-pad non-periodic P and H axes to window multiples
    if pad_p > 0 or pad_h > 0:
        # F.pad pads from last dim backward: (D, NH, W, H, P)
        pad_spec = (0, 0, 0, 0, 0, 0, 0, pad_h, 0, pad_p)
        qc = F.pad(qc, pad_spec)
        kc = F.pad(kc, pad_spec)
        vc = F.pad(vc, pad_spec)

    # 2. Build non-cyclic region IDs (P and H only; longitude W wraps cyclically!) & validity mask
    p_idx = torch.arange(P_pad, device=device)
    h_idx = torch.arange(H_pad, device=device)
    valid_ph = (p_idx[:, None] < P) & (h_idx[None, :] < H)  # [P_pad, H_pad]

    # Cyclic shift along (P, H, W)
    if shift_p > 0 or shift_h > 0 or shift_w > 0:
        qc = torch.roll(qc, shifts=(-shift_p, -shift_h, -shift_w), dims=(1, 2, 3))
        kc = torch.roll(kc, shifts=(-shift_p, -shift_h, -shift_w), dims=(1, 2, 3))
        vc = torch.roll(vc, shifts=(-shift_p, -shift_h, -shift_w), dims=(1, 2, 3))
        valid_ph = torch.roll(valid_ph, shifts=(-shift_p, -shift_h), dims=(0, 1))

    reg_p = (p_idx >= (P_pad - shift_p)).to(torch.int64) if shift_p > 0 else torch.zeros_like(p_idx)
    reg_h = (h_idx >= (H_pad - shift_h)).to(torch.int64) if shift_h > 0 else torch.zeros_like(h_idx)
    reg_ph = reg_p[:, None] * 2 + reg_h[None, :]  # [P_pad, H_pad]

    # Expand to [P_pad, H_pad, W] and partition into 3D windows: [N_pw, N_hw, N_ww, M]
    reg_win = (
        reg_ph.unsqueeze(-1)
        .expand(P_pad, H_pad, W)
        .reshape(N_pw, wp, N_hw, wh, N_ww, ww)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(N_pw, N_hw, N_ww, M)
    )
    valid_win = (
        valid_ph.unsqueeze(-1)
        .expand(P_pad, H_pad, W)
        .reshape(N_pw, wp, N_hw, wh, N_ww, ww)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(N_pw, N_hw, N_ww, M)
    )

    # Attention allowed iff same (P, H) region AND key is valid (not P/H padding)
    # Shape: [1, N_pw, N_hw, N_ww, 1, M, M]
    same_reg = reg_win.unsqueeze(-1) == reg_win.unsqueeze(-2)
    key_ok = same_reg & valid_win.unsqueeze(-2)
    key_ok = key_ok.unsqueeze(0).unsqueeze(4)

    # 3. Partition Q, K, V into windows: [B, N_pw, N_hw, N_ww, NH, M, D]
    def _part(t: torch.Tensor) -> torch.Tensor:
        return (
            t.reshape(B, N_pw, wp, N_hw, wh, N_ww, ww, NH, D)
            .permute(0, 1, 3, 5, 7, 2, 4, 6, 8)
            .reshape(B, N_pw, N_hw, N_ww, NH, M, D)
        )

    qw = _part(qc)
    kw = _part(kc)
    vw = _part(vc)

    # 4. Gather Earth-specific 3D relative position bias (invariant along longitude windows N_ww)
    cp = torch.arange(wp, device=device)
    ch = torch.arange(wh, device=device)
    cw = torch.arange(ww, device=device)
    gp, gh, gw = torch.meshgrid(cp, ch, cw, indexing="ij")
    fp, fh, fw = gp.reshape(-1), gh.reshape(-1), gw.reshape(-1)
    dp = fp[:, None] - fp[None, :] + (wp - 1)  # [M, M]
    dh = fh[:, None] - fh[None, :] + (wh - 1)
    dw = fw[:, None] - fw[None, :] + (ww - 1)
    # [N_pw, N_hw, NH, M, M] -> [1, N_pw, N_hw, 1, NH, M, M]
    bias_win = bc[:, :, :, dp, dh, dw].unsqueeze(0).unsqueeze(3)

    # 5. Windowed multi-head attention with safe masking
    logits = torch.matmul(qw, kw.transpose(-2, -1)) * sc + bias_win
    has_valid = key_ok.any(dim=-1, keepdim=True)
    zeros = torch.zeros_like(logits)
    neg_inf = torch.full_like(logits, float("-inf"))
    safe_logits = torch.where(key_ok, logits, torch.where(has_valid, neg_inf, zeros))
    attn = torch.softmax(safe_logits, dim=-1)
    attn = torch.where(has_valid & key_ok, attn, zeros)

    out_w = torch.matmul(attn, vw)  # [B, N_pw, N_hw, N_ww, NH, M, D]
    q_valid = valid_win.to(acc_dtype).view(1, N_pw, N_hw, N_ww, 1, M, 1)
    out_w = out_w * q_valid

    # 6. Unpartition windows back to [B, P_pad, H_pad, W, NH, D]
    out = (
        out_w.reshape(B, N_pw, N_hw, N_ww, NH, wp, wh, ww, D)
        .permute(0, 1, 5, 2, 6, 3, 7, 4, 8)
        .reshape(B, P_pad, H_pad, W, NH, D)
    )

    # 7. Reverse cyclic shift & slice back to original [B, P, H, W, NH, D]
    if shift_p > 0 or shift_h > 0 or shift_w > 0:
        out = torch.roll(out, shifts=(shift_p, shift_h, shift_w), dims=(1, 2, 3))

    out = out[:, :P, :H, :, :, :]
    return out.to(out_dtype).contiguous()


def earth_3d_shifted_window_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    earth_bias: torch.Tensor,
    wp: int = 2,
    wh: int = 6,
    ww: int = 12,
    shift_p: int = 1,
    shift_h: int = 3,
    shift_w: int = 6,
    scale: float = 0.0,
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(
        q,
        k,
        v,
        earth_bias,
        int(wp),
        int(wh),
        int(ww),
        int(shift_p),
        int(shift_h),
        int(shift_w),
        float(scale),
        None,
    )


def earth_3d_shifted_window_attention_oracle(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    earth_bias: torch.Tensor,
    wp: int = 2,
    wh: int = 6,
    ww: int = 12,
    shift_p: int = 1,
    shift_h: int = 3,
    shift_w: int = 6,
    scale: float = 0.0,
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(
        q,
        k,
        v,
        earth_bias,
        int(wp),
        int(wh),
        int(ww),
        int(shift_p),
        int(shift_h),
        int(shift_w),
        float(scale),
        None,
    )


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))

    B = int(case_cfg["B"])
    P = int(case_cfg["P"])
    H = int(case_cfg["H"])
    W = int(case_cfg["W"])
    NumHeads = int(case_cfg["NumHeads"])
    D = int(case_cfg["D"])
    wp = int(case_cfg.get("wp", 2))
    wh = int(case_cfg.get("wh", 6))
    ww = int(case_cfg.get("ww", 12))
    shift_p = int(case_cfg.get("shift_p", wp // 2))
    shift_h = int(case_cfg.get("shift_h", wh // 2))
    shift_w = int(case_cfg.get("shift_w", ww // 2))
    scale = float(case_cfg.get("scale", 0.0))
    vr = case_cfg.get("value_range")

    N_pw = (P + wp - 1) // wp
    N_hw = (H + wh - 1) // wh

    q = _sample_tensor((B, P, H, W, NumHeads, D), g, vr, device, dtype)
    k = _sample_tensor((B, P, H, W, NumHeads, D), g, vr, device, dtype)
    v = _sample_tensor((B, P, H, W, NumHeads, D), g, vr, device, dtype)
    earth_bias = _sample_tensor(
        (N_pw, N_hw, NumHeads, 2 * wp - 1, 2 * wh - 1, 2 * ww - 1), g, vr, device, dtype, scale=0.4
    )

    return {
        "q": q,
        "k": k,
        "v": v,
        "earth_bias": earth_bias,
        "wp": wp,
        "wh": wh,
        "ww": ww,
        "shift_p": shift_p,
        "shift_h": shift_h,
        "shift_w": shift_w,
        "scale": scale,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(
        inputs["q"],
        inputs["k"],
        inputs["v"],
        inputs["earth_bias"],
        int(inputs.get("wp", 2)),
        int(inputs.get("wh", 6)),
        int(inputs.get("ww", 12)),
        int(inputs.get("shift_p", 1)),
        int(inputs.get("shift_h", 3)),
        int(inputs.get("shift_w", 6)),
        float(inputs.get("scale", 0.0)),
        compute_dtype,
    )
    return {"out": out}


def self_test() -> None:
    # Unaligned P=3, H=7 (tests padding), cyclic W=12 with ww=4, shift_w=2
    cfg = {
        "B": 1,
        "P": 3,
        "H": 7,
        "W": 12,
        "NumHeads": 2,
        "D": 4,
        "wp": 2,
        "wh": 4,
        "ww": 4,
        "shift_p": 1,
        "shift_h": 2,
        "shift_w": 2,
        "seed": 121,
    }
    inp = get_inputs(cfg, device="cpu", dtype=torch.float64)
    out = earth_3d_shifted_window_attention_oracle(
        inp["q"], inp["k"], inp["v"], inp["earth_bias"], 2, 4, 4, 1, 2, 2, 0.0
    )
    assert out.shape == inp["q"].shape

    # 1. Exact longitude translation equivariance by multiples of ww (4)
    out_lon_shift = earth_3d_shifted_window_attention_oracle(
        torch.roll(inp["q"], shifts=4, dims=3),
        torch.roll(inp["k"], shifts=4, dims=3),
        torch.roll(inp["v"], shifts=4, dims=3),
        inp["earth_bias"],
        2,
        4,
        4,
        1,
        2,
        2,
        0.0,
    )
    lon_eq_err = (torch.roll(out, shifts=4, dims=3) - out_lon_shift).abs().max().item()
    assert lon_eq_err < 1e-13, f"Longitude shift equivariance failed: err={lon_eq_err}"

    # 2. Physical topology check:
    #    - Longitude wraps cyclically: v at w=W-1 (11) MUST influence out at w=0!
    #    - Latitude does NOT wrap: v at h=H-1 (6) MUST NOT influence out at h=0!
    v_req = inp["v"].clone().requires_grad_(True)
    out_req = earth_3d_shifted_window_attention_oracle(
        inp["q"], inp["k"], v_req, inp["earth_bias"], 2, 4, 4, 1, 2, 2, 0.0
    )
    # Gradient of out[:, 0, 0, 0] w.r.t. v
    out_req[0, 0, 0, 0].sum().backward()
    grad_lon_wrap = v_req.grad[0, 0, 0, -1].abs().max().item()
    grad_pole_wrap = v_req.grad[0, :, -1, :].abs().max().item()
    assert grad_lon_wrap > 1e-6, f"Cyclic longitude wrap missing! grad={grad_lon_wrap}"
    assert grad_pole_wrap == 0.0, f"Poles leaked across non-cyclic latitude! grad={grad_pole_wrap}"

    # 3. Gradcheck on compact grid
    cfg_g = {
        "B": 1,
        "P": 2,
        "H": 4,
        "W": 4,
        "NumHeads": 1,
        "D": 2,
        "wp": 2,
        "wh": 2,
        "ww": 2,
        "shift_p": 1,
        "shift_h": 1,
        "shift_w": 1,
        "seed": 122,
    }
    ig = get_inputs(cfg_g, device="cpu", dtype=torch.float64)
    qg = ig["q"].clone().requires_grad_(True)
    kg = ig["k"].clone().requires_grad_(True)
    vg = ig["v"].clone().requires_grad_(True)
    bg = ig["earth_bias"].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda q_, k_, v_, b_: earth_3d_shifted_window_attention_oracle(q_, k_, v_, b_, 2, 2, 2, 1, 1, 1, 0.0),
        (qg, kg, vg, bg),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M4-L4-05 earth_3d_shifted_window_attention self_test")


if __name__ == "__main__":
    self_test()
