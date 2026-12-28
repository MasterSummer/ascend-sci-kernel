"""Golden reference for M1-L3-10: differentiable_radon_fbp_ct.

Source-grounded v1.1 extraction from deepinv/deepinv
(`deepinv/physics/tomography.py` :: `Tomography.A` / `Tomography.fbp` and
`deepinv/physics/functional/radon.py` :: `Radon`, `RampFilter`, `IRadon`).
Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Implements parallel-beam Radon forward projection + FFT Ram-Lak Ramp filter +
filtered backprojection (FBP) via batched `F.affine_grid`, `F.grid_sample`,
and `torch.fft.rfft`/`irfft` with zero complex matmul.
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


def _ramp_filter_1d(sino: torch.Tensor) -> torch.Tensor:
    """Exact deepinv RampFilter.forward along detector dim=-2 (real-valued spectral multiplier)."""
    input_size = sino.shape[-2]
    proj_pad = max(64, 1 << math.ceil(math.log2(2 * input_size)))
    pad_width = proj_pad - input_size
    device, dtype = sino.device, sino.dtype

    n_idx = torch.cat(
        (
            torch.arange(1, proj_pad // 2 + 1, 2, device=device, dtype=dtype),
            torch.arange(proj_pad // 2 - 1, 0, -2, device=device, dtype=dtype),
        )
    )
    f_kern = torch.zeros(proj_pad, device=device, dtype=dtype)
    f_kern[0] = 0.25
    f_kern[1::2] = -1.0 / (math.pi * n_idx) ** 2

    # f_kern is real and even-symmetric so its RFFT is purely real
    fourier_filter = 2.0 * torch.fft.rfft(f_kern, dim=-1).real  # [proj_pad // 2 + 1]

    padded = F.pad(sino, (0, 0, 0, pad_width))
    proj_ft = torch.fft.rfft(padded, dim=-2)
    proj_ri = torch.view_as_real(proj_ft) * fourier_filter.view(1, 1, -1, 1, 1)
    result = torch.fft.irfft(torch.view_as_complex(proj_ri.contiguous()), n=proj_pad, dim=-2)
    return result[:, :, :input_size, :]


def _core(
    x: torch.Tensor,
    angles: torch.Tensor,
    circle: bool,
    fbp_interpolate_boundary: bool,
    compute_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_dtype = x.dtype
    if compute_dtype is not None:
        acc_dtype = compute_dtype
    elif x.dtype in (torch.float16, torch.bfloat16):
        acc_dtype = torch.float32
    else:
        acc_dtype = x.dtype

    xc = x.to(acc_dtype)
    ac = angles.to(acc_dtype)
    B, C, H, W = xc.shape
    assert H == W, f"Input image must be square, got {(H, W)}"
    A = ac.shape[0]
    assert A >= 1, "At least one projection angle is required"
    device = xc.device

    # 1. Geometry preparation (exact deepinv Radon.forward)
    if not circle:
        grid_size = int(math.ceil(math.sqrt(2.0) * W))
        pad = grid_size - W
        new_center = (W + pad) // 2
        old_center = W // 2
        pad_before = new_center - old_center
        pad_after = pad - pad_before
        x_in = F.pad(xc, (pad_before, pad_after, pad_before, pad_after))
    else:
        grid_size = W
        pad_before = 0
        pad_after = 0
        yax = (
            2.0
            * torch.arange(W, device=device, dtype=acc_dtype)[None, :].expand(W, -1)[None, None, :, :]
            / (W - 1)
            - 1.0
        )
        xax = yax.transpose(-2, -1)
        disk_mask = (xax * xax + yax * yax <= 1.0).to(acc_dtype)
        x_in = xc * disk_mask

    # 2. Vectorized parallel-beam Radon forward projection (exact deepinv Radon._create_grids + forward)
    rad = ac * (math.pi / 180.0)
    cos_a = torch.cos(rad)
    sin_a = torch.sin(rad)
    zeros = torch.zeros_like(cos_a)
    rot_mats = torch.stack(
        (
            torch.stack((cos_a, sin_a, zeros), dim=-1),
            torch.stack((-sin_a, cos_a, zeros), dim=-1),
        ),
        dim=-2,
    )  # [A, 2, 3]
    fwd_grids = F.affine_grid(rot_mats, torch.Size([A, 1, grid_size, grid_size]), align_corners=True)
    fwd_grids = fwd_grids.permute(1, 0, 2, 3).reshape(1, grid_size, A * grid_size, 2)
    rotated = F.grid_sample(x_in, fwd_grids.expand(B, -1, -1, -1), mode="bilinear", align_corners=True)
    sinogram = rotated.sum(dim=2).reshape(B, C, A, grid_size).transpose(-2, -1)  # [B, C, grid_size, A]

    # 3. FFT Ram-Lak Ramp filter (exact deepinv RampFilter.forward)
    sino_filtered = _ramp_filter_1d(sinogram)

    # 4. Filtered Backprojection (exact deepinv IRadon._create_grids + forward)
    unitrange = torch.linspace(-1.0, 1.0, grid_size, device=device, dtype=acc_dtype)
    ygrid, xgrid = torch.meshgrid(unitrange, unitrange, indexing="ij")
    if A > 1:
        x_ang = torch.arange(A, device=device, dtype=acc_dtype) * (2.0 / (A - 1)) - 1.0
    else:
        x_ang = torch.zeros(1, device=device, dtype=acc_dtype)
    x_coords = x_ang.view(1, A, 1).expand(grid_size, A, grid_size)
    y_coords = xgrid[:, None, :] * cos_a.view(1, A, 1) - ygrid[:, None, :] * sin_a.view(1, A, 1)
    bp_grids = torch.stack((x_coords, y_coords), dim=-1).reshape(1, grid_size, A * grid_size, 2)

    reco = F.grid_sample(sino_filtered, bp_grids.expand(B, -1, -1, -1), mode="bilinear", align_corners=True)
    reco = reco.reshape(B, C, grid_size, A, grid_size).sum(dim=-2)  # [B, C, grid_size, grid_size]

    if not circle:
        reco = reco[:, :, pad_before : grid_size - pad_after, pad_before : grid_size - pad_after]
    else:
        c_mask = (xgrid * xgrid + ygrid * ygrid) <= 1.0
        reco = torch.where(c_mask.view(1, 1, grid_size, grid_size), reco, torch.zeros_like(reco))

    fbp_recon = reco * (math.pi / (2.0 * A))

    if fbp_interpolate_boundary and not circle:
        assert W >= 5, f"fbp_interpolate_boundary requires W >= 5, got {W}"
        fbp_recon = F.pad(fbp_recon[:, :, 2:-2, 2:-2], (2, 2, 2, 2), mode="replicate")

    return sinogram.to(out_dtype).contiguous(), fbp_recon.to(out_dtype).contiguous()


def differentiable_radon_fbp_ct(
    x: torch.Tensor,
    angles: torch.Tensor,
    circle: bool = False,
    fbp_interpolate_boundary: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Plain CANN-Bench golden."""
    return _core(x, angles, bool(circle), bool(fbp_interpolate_boundary), None)


def differentiable_radon_fbp_ct_oracle(
    x: torch.Tensor,
    angles: torch.Tensor,
    circle: bool = False,
    fbp_interpolate_boundary: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(x, angles, bool(circle), bool(fbp_interpolate_boundary), None)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))

    B = int(case_cfg["B"])
    C = int(case_cfg["C"])
    W = int(case_cfg["W"])
    A = int(case_cfg["A"])
    circle = bool(case_cfg.get("circle", False))
    fbp_interpolate_boundary = bool(case_cfg.get("fbp_interpolate_boundary", False))
    angle_span = float(case_cfg.get("angle_span", 180.0))

    vr = case_cfg.get("value_range")
    x = _sample_tensor((B, C, W, W), g, vr, device, dtype, scale=1.0)
    angles = torch.linspace(0.0, angle_span, steps=A + 1, dtype=torch.float64)[:-1].to(device=device, dtype=dtype)

    return {
        "x": x,
        "angles": angles,
        "circle": circle,
        "fbp_interpolate_boundary": fbp_interpolate_boundary,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    sino, fbp = _core(
        inputs["x"],
        inputs["angles"],
        bool(inputs.get("circle", False)),
        bool(inputs.get("fbp_interpolate_boundary", False)),
        compute_dtype,
    )
    return {"sinogram": sino, "fbp_recon": fbp}


def self_test() -> None:
    # 1. Zero-angle projection equals exact column sum (mass conservation across all angles)
    W = 16
    g = torch.Generator(device="cpu").manual_seed(42)
    x = torch.rand((1, 1, W, W), generator=g, dtype=torch.float64)
    angles = torch.tensor([0.0, 90.0, 45.0, 135.0], dtype=torch.float64)
    sino, fbp = differentiable_radon_fbp_ct_oracle(x, angles, circle=False, fbp_interpolate_boundary=False)
    # At 0 degrees, rotated image equals zero-padded x, so sum over rows equals exact column sum of x
    N_det = int(math.ceil(math.sqrt(2.0) * W))
    pad = N_det - W
    pb = (W + pad) // 2 - W // 2
    col_sum = x[0, 0].sum(dim=0)
    assert (sino[0, 0, pb : pb + W, 0] - col_sum).abs().max().item() < 1e-13, "0-deg projection mismatch"
    # At 90 degrees, total sinogram mass equals total image mass (within interior)
    assert abs(sino[0, 0, :, 0].sum().item() - x.sum().item()) < 1e-12, "Mass conservation failed at 0 deg"
    assert abs(sino[0, 0, :, 1].sum().item() - x.sum().item()) < 1e-12, "Mass conservation failed at 90 deg"

    # 2. Linearity of both Radon and FBP
    x2 = torch.rand((1, 1, W, W), generator=g, dtype=torch.float64)
    s1, f1 = differentiable_radon_fbp_ct_oracle(x, angles, circle=True, fbp_interpolate_boundary=False)
    s2, f2 = differentiable_radon_fbp_ct_oracle(x2, angles, circle=True, fbp_interpolate_boundary=False)
    s12, f12 = differentiable_radon_fbp_ct_oracle(2.0 * x - 0.5 * x2, angles, circle=True, fbp_interpolate_boundary=False)
    assert (s12 - (2.0 * s1 - 0.5 * s2)).abs().max().item() < 1e-12, "Radon linearity failed"
    assert (f12 - (2.0 * f1 - 0.5 * f2)).abs().max().item() < 1e-12, "FBP linearity failed"

    # 3. Autograd gradcheck on x
    xs = torch.randn((1, 1, 8, 8), generator=g, dtype=torch.float64, requires_grad=True)
    ang_s = torch.linspace(0.0, 180.0, steps=7, dtype=torch.float64)[:-1]
    assert torch.autograd.gradcheck(
        lambda t: differentiable_radon_fbp_ct_oracle(t, ang_s, False, False)[1],
        (xs,),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M1-L3-10 differentiable_radon_fbp_ct self_test")


if __name__ == "__main__":
    self_test()
