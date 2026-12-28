"""Golden reference for M4-L4-05: earth_3d_shifted_window_attention.

Source-grounded v1.0 extracted from:
  microsoft/aurora @ 52c7c1ef001a20a9bd128ed232173014de0cc583
  aurora/model/swin3d.py :: WindowAttention / Swin3DTransformerBlock /
                            compute_3d_shifted_window_mask / window_partition_3d /
                            window_reverse_3d / pad_3d / crop_3d

ASCEND NPU COMPATIBILITY:
  All intermediate tensors strictly obey max rank <= 8 (Ascend CANN 8.3 rejects
  >8D reshapes). `(NH, D)` is merged into `C_total = NH * D` during 3D window
  partition/unpartition so peak tensor rank is exactly 8.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`earth_3d_shifted_window_attention` /
`earth_3d_shifted_window_attention_oracle`) and ASK standalone runner
(`get_inputs` / `golden_forward` / `self_test`).
"""

from __future__ import annotations

import itertools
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


def _get_two_sided_padding(h_pad: int, w_pad: int) -> tuple[int, int, int, int]:
    if h_pad:
        pad_top = h_pad // 2
        pad_bottom = h_pad - pad_top
    else:
        pad_top = pad_bottom = 0
    if w_pad:
        pad_left = w_pad // 2
        pad_right = w_pad - pad_left
    else:
        pad_left = pad_right = 0
    return pad_left, pad_right, pad_top, pad_bottom


def _get_three_sided_padding(
    p_pad: int, h_pad: int, w_pad: int
) -> tuple[int, int, int, int, int, int]:
    if p_pad:
        pad_front = p_pad // 2
        pad_back = p_pad - pad_front
    else:
        pad_front = pad_back = 0
    return (*_get_two_sided_padding(h_pad, w_pad), pad_front, pad_back)


def _pad_3d(x: torch.Tensor, pad_size: tuple[int, int, int], value: float = 0.0) -> torch.Tensor:
    # x: [B, P, H, W, C_total] (5D)
    return F.pad(x, (0, 0, *_get_three_sided_padding(*pad_size)), value=value)


def _crop_3d(x: torch.Tensor, pad_size: tuple[int, int, int]) -> torch.Tensor:
    # x: [B, P_pad, H_pad, W_pad, C_total] (5D)
    _, P_pad, H_pad, W_pad, _ = x.shape
    pleft, pright, ptop, pbottom, pfront, pback = _get_three_sided_padding(*pad_size)
    return x[:, pfront : P_pad - pback, ptop : H_pad - pbottom, pleft : W_pad - pright, :]


def _window_partition_3d(x: torch.Tensor, ws: tuple[int, int, int]) -> torch.Tensor:
    # x: [B, P_pad, H_pad, W_pad, C_total] (5D) -> [B * nW, wp, wh, ww, C_total] (5D)
    # Peak tensor rank = 8 (Ascend CANN 8.3 safe!)
    B, P, H, W, C_total = x.shape
    wp, wh, ww = ws
    n_pw, n_hw, n_ww = P // wp, H // wh, W // ww
    x8 = x.view(B, n_pw, wp, n_hw, wh, n_ww, ww, C_total)
    return x8.permute(0, 1, 3, 5, 2, 4, 6, 7).reshape(B * n_pw * n_hw * n_ww, wp, wh, ww, C_total)


def _window_reverse_3d(
    windows: torch.Tensor,
    ws: tuple[int, int, int],
    P: int,
    H: int,
    W: int,
) -> torch.Tensor:
    # windows: [B * nW, wp, wh, ww, C_total] (5D) -> [B, P, H, W, C_total] (5D)
    # Peak tensor rank = 8 (Ascend CANN 8.3 safe!)
    wp, wh, ww = ws
    n_pw, n_hw, n_ww = P // wp, H // wh, W // ww
    B = windows.shape[0] // (n_pw * n_hw * n_ww)
    C_total = windows.shape[-1]
    x8 = windows.reshape(B, n_pw, n_hw, n_ww, wp, wh, ww, C_total)
    return x8.permute(0, 1, 4, 2, 5, 3, 6, 7).reshape(B, P, H, W, C_total)


def _get_3d_merge_groups() -> list[tuple[int, int]]:
    merge_groups_2d = [(1, 2), (4, 5), (7, 8)]
    merge_groups_3d = []
    for i_p_slice in range(3):
        offset = i_p_slice * 9
        for grp1, grp2 in merge_groups_2d:
            merge_groups_3d.append((grp1 + offset, grp2 + offset))
    return merge_groups_3d


def _compute_3d_shifted_window_mask(
    P: int,
    H: int,
    W: int,
    ws: tuple[int, int, int],
    ss: tuple[int, int, int],
    device: torch.device,
    dtype: torch.dtype,
    warped: bool = True,
) -> torch.Tensor:
    # Exact port of microsoft/aurora aurora/model/swin3d.py :: compute_3d_shifted_window_mask
    img_mask = torch.zeros((1, P, H, W, 1), device=device, dtype=dtype)
    p_slices = (slice(0, -ws[0]), slice(-ws[0], -ss[0]), slice(-ss[0], None))
    h_slices = (slice(0, -ws[1]), slice(-ws[1], -ss[1]), slice(-ss[1], None))
    w_slices = (slice(0, -ws[2]), slice(-ws[2], -ss[2]), slice(-ss[2], None))

    cnt = 0
    for p_sl, h_sl, w_sl in itertools.product(p_slices, h_slices, w_slices):
        img_mask[:, p_sl, h_sl, w_sl, :] = cnt
        cnt += 1

    if warped:
        for grp1, grp2 in _get_3d_merge_groups():
            img_mask = img_mask.masked_fill(img_mask == grp1, grp2)

    pad_size = ((-P) % ws[0], (-H) % ws[1], (-W) % ws[2])
    img_mask = _pad_3d(img_mask, pad_size, value=float(cnt))

    mask_windows = _window_partition_3d(img_mask, ws)  # [nW, wp, wh, ww, 1]
    mask_windows = mask_windows.reshape(-1, ws[0] * ws[1] * ws[2])  # [nW, M]
    attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)  # [nW, M, M]
    attn_mask = attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(attn_mask == 0, 0.0)
    return attn_mask


def _core(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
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

    B, P, H, W, NH, D = qc.shape
    assert wp >= 1 and wh >= 1 and ww >= 1, "Window dimensions must be >= 1"
    assert 0 <= shift_p < wp and 0 <= shift_h < wh and 0 <= shift_w < ww, "Invalid shifts"

    ws = (wp, wh, ww)
    ss = (shift_p, shift_h, shift_w)
    C_total = NH * D
    M = wp * wh * ww
    sc = float(scale) if float(scale) > 0.0 else (1.0 / math.sqrt(D))

    # Merge (NH, D) -> C_total so window partition/reverse never exceeds 8D (Ascend CANN 8.3 safe)
    q5 = qc.reshape(B, P, H, W, C_total)
    k5 = kc.reshape(B, P, H, W, C_total)
    v5 = vc.reshape(B, P, H, W, C_total)

    # 1. Cyclic shift BEFORE padding (Aurora Swin3DTransformerBlock.forward lines 411-419)
    has_shift = any(s != 0 for s in ss)
    if has_shift:
        q5 = torch.roll(q5, shifts=(-ss[0], -ss[1], -ss[2]), dims=(1, 2, 3))
        k5 = torch.roll(k5, shifts=(-ss[0], -ss[1], -ss[2]), dims=(1, 2, 3))
        v5 = torch.roll(v5, shifts=(-ss[0], -ss[1], -ss[2]), dims=(1, 2, 3))
        attn_mask = _compute_3d_shifted_window_mask(
            P, H, W, ws, ss, q5.device, acc_dtype, warped=True
        )  # [nW, M, M]
    else:
        attn_mask = None

    # 2. Symmetric two-sided padding to window multiples (Aurora pad_3d)
    pad_size = ((-P) % wp, (-H) % wh, (-W) % ww)
    q5 = _pad_3d(q5, pad_size)
    k5 = _pad_3d(k5, pad_size)
    v5 = _pad_3d(v5, pad_size)
    _, P_pad, H_pad, W_pad, _ = q5.shape

    # 3. Partition into 3D windows: [B * nW, M, C_total] -> [B * nW, NH, M, D] (max rank = 8)
    qw = _window_partition_3d(q5, ws).reshape(-1, M, NH, D).transpose(1, 2)
    kw = _window_partition_3d(k5, ws).reshape(-1, M, NH, D).transpose(1, 2)
    vw = _window_partition_3d(v5, ws).reshape(-1, M, NH, D).transpose(1, 2)

    # 4. WindowAttention scaled dot-product attention (Aurora lines 163-186)
    logits = torch.matmul(qw, kw.transpose(-2, -1)) * sc  # [B * nW, NH, M, M]
    if attn_mask is not None:
        # [1, nW, 1, M, M] -> repeat B -> [B * nW, 1, M, M]
        nW = attn_mask.shape[0]
        mask_b = attn_mask.view(1, nW, 1, M, M).expand(B, nW, 1, M, M).reshape(B * nW, 1, M, M)
        logits = logits + mask_b

    attn = torch.softmax(logits, dim=-1)
    out_w = torch.matmul(attn, vw)  # [B * nW, NH, M, D]

    # 5. Unpartition windows back to [B, P_pad, H_pad, W_pad, C_total] (max rank = 8)
    out_w = out_w.transpose(1, 2).reshape(-1, wp, wh, ww, C_total)
    out5 = _window_reverse_3d(out_w, ws, P_pad, H_pad, W_pad)

    # 6. Crop padding & reverse cyclic shift (Aurora crop_3d + roll)
    out5 = _crop_3d(out5, pad_size)
    if has_shift:
        out5 = torch.roll(out5, shifts=(ss[0], ss[1], ss[2]), dims=(1, 2, 3))

    out = out5.reshape(B, P, H, W, NH, D)
    return out.to(out_dtype).contiguous()


def earth_3d_shifted_window_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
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

    q = _sample_tensor((B, P, H, W, NumHeads, D), g, vr, device, dtype)
    k = _sample_tensor((B, P, H, W, NumHeads, D), g, vr, device, dtype)
    v = _sample_tensor((B, P, H, W, NumHeads, D), g, vr, device, dtype)

    return {
        "q": q,
        "k": k,
        "v": v,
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
    # Unaligned P=3, H=7 (tests symmetric pad_3d/crop_3d), cyclic W=12 with ww=4, shift_w=2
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
        inp["q"], inp["k"], inp["v"], 2, 4, 4, 1, 2, 2, 0.0
    )
    assert out.shape == inp["q"].shape

    # 1. Exact longitude translation equivariance by multiples of ww (4)
    out_lon_shift = earth_3d_shifted_window_attention_oracle(
        torch.roll(inp["q"], shifts=4, dims=3),
        torch.roll(inp["k"], shifts=4, dims=3),
        torch.roll(inp["v"], shifts=4, dims=3),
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

    # 2. Physical topology check (Aurora warped=True):
    #    - Longitude wraps cyclically: v at w=W-1 (11) MUST influence out at w=0!
    #    - Latitude does NOT wrap: v at h=H-1 (6) is masked (-100.0) from out at h=0!
    v_req = inp["v"].clone().requires_grad_(True)
    out_req = earth_3d_shifted_window_attention_oracle(
        inp["q"], inp["k"], v_req, 2, 4, 4, 1, 2, 2, 0.0
    )
    out_req[0, 0, 0, 0].sum().backward()
    grad_lon_wrap = v_req.grad[0, 0, 0, -1].abs().max().item()
    grad_pole_wrap = v_req.grad[0, :, -1, :].abs().max().item()
    assert grad_lon_wrap > 1e-6, f"Cyclic longitude wrap missing! grad={grad_lon_wrap}"
    assert grad_pole_wrap < 1e-35, f"Poles leaked across non-cyclic latitude! grad={grad_pole_wrap}"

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
    assert torch.autograd.gradcheck(
        lambda q_, k_, v_: earth_3d_shifted_window_attention_oracle(q_, k_, v_, 2, 2, 2, 1, 1, 1, 0.0),
        (qg, kg, vg),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M4-L4-05 earth_3d_shifted_window_attention self_test")


if __name__ == "__main__":
    self_test()
