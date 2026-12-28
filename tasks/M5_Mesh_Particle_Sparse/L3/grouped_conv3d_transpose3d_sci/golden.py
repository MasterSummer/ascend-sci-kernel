"""Golden reference for M5-L3-08: grouped_conv3d_transpose3d_sci.

Source-grounded v1.1 golden referencing `MIC-DKFZ/nnUNet`
(commit f672540abfed7dbb76e99974192ee09f6a4abdcd, Apache-2.0) and
Ascend/pytorch issues #52 & #85 (grouped 3D conv & 3D transpose conv).

Implements the standard nnU-Net 3D volumetric decoder block:
  grouped F.conv3d -> F.instance_norm (affine) -> F.leaky_relu -> F.conv_transpose3d
matching `nn.Sequential(Conv3d, InstanceNorm3d, LeakyReLU, ConvTranspose3d)`
1:1 in FP64, covering `groups in {1, 2, 4, 8}`, stride-2 3D upsampling,
non-aligned D/H/W volume shapes, and FP32/BF16 dtypes.

Pure PyTorch + stdlib only, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`grouped_conv3d_transpose3d_sci` /
`grouped_conv3d_transpose3d_sci_oracle`) and ASK standalone runner.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def _core(
    x: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    deconv_weight: torch.Tensor,
    deconv_bias: torch.Tensor,
    groups: int,
    up_groups: int,
    conv_padding: int,
    up_stride: int,
    eps: float,
    negative_slope: float,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    out_dtype = x.dtype
    if compute_dtype is not None:
        x = x.to(compute_dtype)
        conv_weight = conv_weight.to(compute_dtype)
        conv_bias = conv_bias.to(compute_dtype)
        norm_weight = norm_weight.to(compute_dtype)
        norm_bias = norm_bias.to(compute_dtype)
        deconv_weight = deconv_weight.to(compute_dtype)
        deconv_bias = deconv_bias.to(compute_dtype)

    # 1. Grouped 3D convolution
    h = F.conv3d(
        x,
        conv_weight,
        conv_bias,
        stride=1,
        padding=int(conv_padding),
        groups=int(groups),
    )

    # 2. 3D Instance Normalization (per-sample, per-channel biased variance over D, H, W)
    h = F.instance_norm(
        h,
        running_mean=None,
        running_var=None,
        weight=norm_weight,
        bias=norm_bias,
        use_input_stats=True,
        momentum=0.1,
        eps=float(eps),
    )

    # 3. LeakyReLU activation
    h = F.leaky_relu(h, negative_slope=float(negative_slope))

    # 4. 3D Transposed Convolution upsampling
    out = F.conv_transpose3d(
        h,
        deconv_weight,
        deconv_bias,
        stride=int(up_stride),
        padding=0,
        output_padding=0,
        groups=int(up_groups),
    )

    return out.to(out_dtype).contiguous()


def grouped_conv3d_transpose3d_sci(
    x: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    deconv_weight: torch.Tensor,
    deconv_bias: torch.Tensor,
    groups: int = 1,
    up_groups: int = 1,
    conv_padding: int = 1,
    up_stride: int = 2,
    eps: float = 1e-5,
    negative_slope: float = 0.01,
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(
        x, conv_weight, conv_bias, norm_weight, norm_bias, deconv_weight, deconv_bias,
        groups, up_groups, conv_padding, up_stride, eps, negative_slope, None,
    )


def grouped_conv3d_transpose3d_sci_oracle(
    x: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    deconv_weight: torch.Tensor,
    deconv_bias: torch.Tensor,
    groups: int = 1,
    up_groups: int = 1,
    conv_padding: int = 1,
    up_stride: int = 2,
    eps: float = 1e-5,
    negative_slope: float = 0.01,
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(
        x, conv_weight, conv_bias, norm_weight, norm_bias, deconv_weight, deconv_bias,
        groups, up_groups, conv_padding, up_stride, eps, negative_slope, None,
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
    C_in = int(case_cfg["C_in"])
    C_mid = int(case_cfg.get("C_mid", C_in))
    C_out = int(case_cfg.get("C_out", C_mid))
    D = int(case_cfg["D"])
    H = int(case_cfg["H"])
    W = int(case_cfg["W"])
    k = int(case_cfg.get("kernel_size", 3))
    groups = int(case_cfg.get("groups", 1))
    up_groups = int(case_cfg.get("up_groups", 1))
    conv_padding = int(case_cfg.get("conv_padding", k // 2))
    up_stride = int(case_cfg.get("up_stride", 2))
    up_k = int(case_cfg.get("up_kernel", up_stride))
    eps = float(case_cfg.get("eps", 1e-5))
    negative_slope = float(case_cfg.get("negative_slope", 0.01))
    vr = case_cfg.get("value_range", [-1.5, 1.5])
    lo, hi = float(vr[0]), float(vr[1])

    x = torch.rand((B, C_in, D, H, W), generator=g, dtype=torch.float64) * (hi - lo) + lo
    # Kaiming-like weight scaling for clean conditioning across shapes and BF16
    fan_conv = (C_in // groups) * (k ** 3)
    conv_weight = torch.randn((C_mid, C_in // groups, k, k, k), generator=g, dtype=torch.float64) * (1.0 / math.sqrt(max(fan_conv, 1)))
    conv_bias = torch.randn((C_mid,), generator=g, dtype=torch.float64) * 0.1
    norm_weight = torch.rand((C_mid,), generator=g, dtype=torch.float64) * 0.6 + 0.7
    norm_bias = torch.randn((C_mid,), generator=g, dtype=torch.float64) * 0.1
    fan_deconv = (C_mid // up_groups) * (up_k ** 3)
    deconv_weight = torch.randn((C_mid, C_out // up_groups, up_k, up_k, up_k), generator=g, dtype=torch.float64) * (1.0 / math.sqrt(max(fan_deconv, 1)))
    deconv_bias = torch.randn((C_out,), generator=g, dtype=torch.float64) * 0.1

    return {
        "x": x.to(device=device, dtype=dtype),
        "conv_weight": conv_weight.to(device=device, dtype=dtype),
        "conv_bias": conv_bias.to(device=device, dtype=dtype),
        "norm_weight": norm_weight.to(device=device, dtype=dtype),
        "norm_bias": norm_bias.to(device=device, dtype=dtype),
        "deconv_weight": deconv_weight.to(device=device, dtype=dtype),
        "deconv_bias": deconv_bias.to(device=device, dtype=dtype),
        "groups": groups,
        "up_groups": up_groups,
        "conv_padding": conv_padding,
        "up_stride": up_stride,
        "eps": eps,
        "negative_slope": negative_slope,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(
        inputs["x"],
        inputs["conv_weight"],
        inputs["conv_bias"],
        inputs["norm_weight"],
        inputs["norm_bias"],
        inputs["deconv_weight"],
        inputs["deconv_bias"],
        int(inputs.get("groups", 1)),
        int(inputs.get("up_groups", 1)),
        int(inputs.get("conv_padding", 1)),
        int(inputs.get("up_stride", 2)),
        float(inputs.get("eps", 1e-5)),
        float(inputs.get("negative_slope", 0.01)),
        compute_dtype,
    )
    return {"out": out}


def self_test() -> None:
    max_err_all = 0.0
    for groups in (1, 2, 4, 8):
        cfg = {
            "B": 2,
            "C_in": 16,
            "C_mid": 16,
            "C_out": 8,
            "D": 5,
            "H": 7,
            "W": 9,
            "groups": groups,
            "up_groups": 1 if groups == 1 else 2,
            "conv_padding": 1,
            "up_stride": 2,
            "eps": 1e-5,
            "negative_slope": 0.01,
            "seed": 30 + groups,
        }
        inp = get_inputs(cfg, device="cpu", dtype=torch.float64)
        out = grouped_conv3d_transpose3d_sci_oracle(
            inp["x"], inp["conv_weight"], inp["conv_bias"],
            inp["norm_weight"], inp["norm_bias"],
            inp["deconv_weight"], inp["deconv_bias"],
            groups=inp["groups"], up_groups=inp["up_groups"],
            conv_padding=inp["conv_padding"], up_stride=inp["up_stride"],
            eps=inp["eps"], negative_slope=inp["negative_slope"],
        )

        # Exact 1:1 match against standard nn.Sequential(Conv3d, InstanceNorm3d, LeakyReLU, ConvTranspose3d)
        conv = nn.Conv3d(
            cfg["C_in"], cfg["C_mid"], kernel_size=3, stride=1,
            padding=cfg["conv_padding"], groups=cfg["groups"], bias=True, dtype=torch.float64,
        )
        norm = nn.InstanceNorm3d(cfg["C_mid"], eps=cfg["eps"], affine=True, dtype=torch.float64)
        act = nn.LeakyReLU(negative_slope=cfg["negative_slope"])
        deconv = nn.ConvTranspose3d(
            cfg["C_mid"], cfg["C_out"], kernel_size=cfg["up_stride"], stride=cfg["up_stride"],
            padding=0, groups=cfg["up_groups"], bias=True, dtype=torch.float64,
        )
        with torch.no_grad():
            conv.weight.copy_(inp["conv_weight"])
            conv.bias.copy_(inp["conv_bias"])
            norm.weight.copy_(inp["norm_weight"])
            norm.bias.copy_(inp["norm_bias"])
            deconv.weight.copy_(inp["deconv_weight"])
            deconv.bias.copy_(inp["deconv_bias"])
        seq = nn.Sequential(conv, norm, act, deconv)
        ref = seq(inp["x"])

        err = (out - ref).abs().max().item()
        max_err_all = max(max_err_all, err)
        assert err < 1e-13, f"nn.Sequential mismatch for groups={groups}: {err}"

    # Verify BF16 finite execution
    inp_bf16 = get_inputs(
        {"B": 1, "C_in": 8, "C_mid": 8, "C_out": 8, "D": 5, "H": 6, "W": 7, "groups": 4, "dtype": "bfloat16", "seed": 99},
        device="cpu",
        dtype=torch.bfloat16,
    )
    out_bf16 = grouped_conv3d_transpose3d_sci(
        inp_bf16["x"], inp_bf16["conv_weight"], inp_bf16["conv_bias"],
        inp_bf16["norm_weight"], inp_bf16["norm_bias"],
        inp_bf16["deconv_weight"], inp_bf16["deconv_bias"],
        groups=inp_bf16["groups"], up_groups=inp_bf16["up_groups"],
        conv_padding=inp_bf16["conv_padding"], up_stride=inp_bf16["up_stride"],
        eps=inp_bf16["eps"], negative_slope=inp_bf16["negative_slope"],
    )
    assert out_bf16.dtype == torch.bfloat16 and torch.isfinite(out_bf16).all()

    # Gradcheck
    inp_gc = get_inputs(
        {"B": 1, "C_in": 4, "C_mid": 4, "C_out": 2, "D": 3, "H": 3, "W": 3, "groups": 2, "up_groups": 1, "seed": 17},
        dtype=torch.float64,
    )
    x_gc = inp_gc["x"].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda x_in: grouped_conv3d_transpose3d_sci_oracle(
            x_in, inp_gc["conv_weight"], inp_gc["conv_bias"],
            inp_gc["norm_weight"], inp_gc["norm_bias"],
            inp_gc["deconv_weight"], inp_gc["deconv_bias"],
            groups=inp_gc["groups"], up_groups=inp_gc["up_groups"],
            conv_padding=inp_gc["conv_padding"], up_stride=inp_gc["up_stride"],
            eps=inp_gc["eps"], negative_slope=inp_gc["negative_slope"],
        ),
        (x_gc,),
        eps=1e-6,
        atol=1e-6,
    )
    print(f"[PASS] M5-L3-08 grouped_conv3d_transpose3d_sci self_test (max_err={max_err_all:.3e})")


if __name__ == "__main__":
    self_test()
