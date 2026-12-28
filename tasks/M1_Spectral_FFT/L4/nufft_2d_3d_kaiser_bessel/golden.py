"""Golden reference for M1-L4-02: nufft_2d_3d_kaiser_bessel.

Source-grounded v1.1 extraction from mmuckley/torchkbnufft
(`torchkbnufft/functional/nufft.py` :: `kb_table_nufft`,
`torchkbnufft/_nufft/fft.py` :: `fft_and_scale`,
`torchkbnufft/_nufft/interp.py` :: `table_interp_one_batch`,
`torchkbnufft/_nufft/utils.py` :: `build_table`, `compute_scaling_coefs`).
Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Uses explicit real/imag channel arithmetic (zero complex matmul/bmm) and
separable 2D Kaiser-Bessel table interpolation matching upstream to < 5e-14 in FP64.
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


def _kb_ft_1d(omega_1d: torch.Tensor, numpoints: int, alpha: float) -> torch.Tensor:
    """Closed-form 1D Kaiser-Bessel FT for order=0, d=1 (exact match to scipy iv/jv)."""
    u = math.pi * numpoints * omega_1d
    diff = alpha * alpha - u * u
    i0_alpha = torch.special.i0(torch.tensor(alpha, dtype=torch.float64, device=omega_1d.device))
    pos = diff > 0.0
    neg = diff < 0.0
    b = torch.sqrt(diff.clamp(min=0.0))
    g = torch.sqrt((-diff).clamp(min=0.0))
    ratio = torch.ones_like(u)
    ratio = torch.where(pos, torch.sinh(b) / torch.where(pos, b, torch.ones_like(b)), ratio)
    ratio = torch.where(neg, torch.sin(g) / torch.where(neg, g, torch.ones_like(g)), ratio)
    return (numpoints / i0_alpha) * ratio


def _compute_scaling_coefs_2d(
    im_h: int,
    im_w: int,
    grid_h: int,
    grid_w: int,
    numpoints: int,
    alpha: float,
) -> torch.Tensor:
    """Pure-PyTorch FP64 equivalent of torchkbnufft.compute_scaling_coefs (order=0)."""
    nh = (torch.arange(im_h, dtype=torch.float64) - (im_h - 1) / 2.0) / grid_h
    nw = (torch.arange(im_w, dtype=torch.float64) - (im_w - 1) / 2.0) / grid_w
    sh = 1.0 / _kb_ft_1d(nh, numpoints, alpha) if numpoints > 1 else torch.ones(im_h, dtype=torch.float64)
    sw = 1.0 / _kb_ft_1d(nw, numpoints, alpha) if numpoints > 1 else torch.ones(im_w, dtype=torch.float64)
    return sh[:, None] * sw[None, :]


def _build_kb_table_1d(
    im_size: int,
    grid_size: int,
    numpoints: int,
    table_oversamp: int,
    alpha: float,
) -> torch.Tensor:
    """Pure-PyTorch FP64 equivalent of torchkbnufft.build_table (order=0), real/imag packed."""
    idx = torch.arange(numpoints * table_oversamp, dtype=torch.float64)
    kern_in = -0.5 * numpoints + idx / table_oversamp
    inside = kern_in.abs() < (0.5 * numpoints)
    arg = torch.sqrt((1.0 - (kern_in / (0.5 * numpoints)) ** 2).clamp(min=0.0))
    i0_alpha = torch.special.i0(torch.tensor(alpha, dtype=torch.float64))
    cur_coeff = torch.where(inside, torch.special.i0(alpha * arg) / i0_alpha, torch.zeros_like(kern_in))
    gam = 2.0 * math.pi / grid_size
    phase_arg = -gam * ((im_size - 1) / 2.0) * kern_in
    re = torch.cat((cur_coeff * torch.cos(phase_arg), torch.zeros(1, dtype=torch.float64)))
    im = torch.cat((cur_coeff * torch.sin(phase_arg), torch.zeros(1, dtype=torch.float64)))
    return torch.stack((re, im), dim=-1)


def _core(
    image: torch.Tensor,
    omega: torch.Tensor,
    scaling_coef: torch.Tensor,
    table_h: torch.Tensor,
    table_w: torch.Tensor,
    grid_h: int,
    grid_w: int,
    numpoints: int,
    table_oversamp: int,
    norm: str,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    out_dtype = image.dtype
    if compute_dtype is not None:
        acc_dtype = compute_dtype
    elif image.dtype in (torch.float16, torch.bfloat16):
        acc_dtype = torch.float32
    else:
        acc_dtype = image.dtype

    img = image.to(acc_dtype)
    om = omega.to(acc_dtype)
    sc = scaling_coef.to(acc_dtype)
    th = table_h.to(acc_dtype)
    tw = table_w.to(acc_dtype)

    B, C, H, W, two = img.shape
    assert two == 2, f"Expected real/imag packed last dim=2, got {img.shape}"
    assert om.ndim == 3 and om.shape[0] == B and om.shape[1] == 2, (
        f"Expected omega [B, 2, M], got {tuple(om.shape)}"
    )
    M = om.shape[2]
    gh = 2 * H if grid_h <= 0 else int(grid_h)
    gw = 2 * W if grid_w <= 0 else int(grid_w)
    assert gh >= H and gw >= W, f"Oversampled grid ({gh}, {gw}) must be >= image ({H}, {W})"
    J = int(numpoints)
    L_os = int(table_oversamp)
    table_max_idx = J * L_os
    assert th.shape == (table_max_idx + 1, 2) and tw.shape == (table_max_idx + 1, 2), (
        f"Expected table shape {(table_max_idx + 1, 2)}, got {tuple(th.shape)}, {tuple(tw.shape)}"
    )

    fft_norm = "ortho" if norm == "ortho" else None
    device = img.device

    # 1. Image-domain apodization scaling + zero-padding to oversampled grid + 2D FFT
    img_scaled = img * sc.view(1, 1, H, W, 1)
    padded = F.pad(img_scaled, (0, 0, 0, gw - W, 0, gh - H))
    grid_ft_c = torch.fft.fftn(torch.view_as_complex(padded.contiguous()), dim=(-2, -1), norm=fft_norm)
    grid_flat = torch.view_as_real(grid_ft_c).reshape(B, C, gh * gw, 2)

    # 2. Normalized k-space coordinates and base neighbor offsets (exact torchkbnufft)
    tm_h = om[:, 0, :] * (gh / (2.0 * math.pi))  # [B, M]
    tm_w = om[:, 1, :] * (gw / (2.0 * math.pi))  # [B, M]
    center = (J * L_os) // 2
    base_h = 1 + torch.floor(tm_h - 0.5 * J).to(torch.long)  # [B, M]
    base_w = 1 + torch.floor(tm_w - 0.5 * J).to(torch.long)  # [B, M]

    # Precompute all J offsets along W axis: [B, M, J]
    offs = torch.arange(J, device=device, dtype=torch.long)
    gw_all = base_w[:, :, None] + offs[None, None, :]
    dw_all = (torch.round((tm_w[:, :, None] - gw_all.to(acc_dtype)) * L_os).to(torch.long) + center).clamp(
        0, table_max_idx
    )
    cw_all = tw[dw_all]  # [B, M, J, 2]
    iw_all = torch.remainder(gw_all, gw)  # [B, M, J]
    cwr = cw_all[:, None, :, :, 0]  # [B, 1, M, J]
    cwi = cw_all[:, None, :, :, 1]

    # 3. Separable 2D Kaiser-Bessel table interpolation (pure real/imag ops, max rank 5)
    acc_r = torch.zeros((B, C, M), device=device, dtype=acc_dtype)
    acc_i = torch.zeros((B, C, M), device=device, dtype=acc_dtype)
    for oh in range(J):
        gh_idx = base_h + oh  # [B, M]
        dh = (torch.round((tm_h - gh_idx.to(acc_dtype)) * L_os).to(torch.long) + center).clamp(
            0, table_max_idx
        )
        ch = th[dh]  # [B, M, 2]
        ih = torch.remainder(gh_idx, gh)  # [B, M]

        flat_idx = (ih[:, :, None] * gw + iw_all).reshape(B, M * J)
        idx_exp = flat_idx[:, None, :, None].expand(B, C, M * J, 2)
        vals = torch.gather(grid_flat, 2, idx_exp).reshape(B, C, M, J, 2)
        vr, vi = vals[..., 0], vals[..., 1]

        row_r = (vr * cwr - vi * cwi).sum(dim=-1)  # [B, C, M]
        row_i = (vr * cwi + vi * cwr).sum(dim=-1)

        chr_ = ch[:, None, :, 0]
        chi_ = ch[:, None, :, 1]
        acc_r = acc_r + (row_r * chr_ - row_i * chi_)
        acc_i = acc_i + (row_r * chi_ + row_i * chr_)

    # 4. FFT-shift phase factor: exp(i * (omega_h * (H//2) + omega_w * (W//2)))
    phase_arg = om[:, 0, :] * (H // 2) + om[:, 1, :] * (W // 2)  # [B, M]
    cos_p = torch.cos(phase_arg)[:, None, :]
    sin_p = torch.sin(phase_arg)[:, None, :]
    out_r = acc_r * cos_p - acc_i * sin_p
    out_i = acc_r * sin_p + acc_i * cos_p

    out = torch.stack((out_r, out_i), dim=-1)
    return out.to(out_dtype).contiguous()


def nufft_2d_3d_kaiser_bessel(
    image: torch.Tensor,
    omega: torch.Tensor,
    scaling_coef: torch.Tensor,
    table_h: torch.Tensor,
    table_w: torch.Tensor,
    grid_h: int = 0,
    grid_w: int = 0,
    numpoints: int = 6,
    table_oversamp: int = 1024,
    norm: str = "ortho",
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(
        image, omega, scaling_coef, table_h, table_w,
        int(grid_h), int(grid_w), int(numpoints), int(table_oversamp), str(norm), None,
    )


def nufft_2d_3d_kaiser_bessel_oracle(
    image: torch.Tensor,
    omega: torch.Tensor,
    scaling_coef: torch.Tensor,
    table_h: torch.Tensor,
    table_w: torch.Tensor,
    grid_h: int = 0,
    grid_w: int = 0,
    numpoints: int = 6,
    table_oversamp: int = 1024,
    norm: str = "ortho",
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(
        image, omega, scaling_coef, table_h, table_w,
        int(grid_h), int(grid_w), int(numpoints), int(table_oversamp), str(norm), None,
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
    C = int(case_cfg["C"])
    H = int(case_cfg["H"])
    W = int(case_cfg["W"])
    M = int(case_cfg["M"])
    grid_h = int(case_cfg.get("grid_h", 2 * H))
    grid_w = int(case_cfg.get("grid_w", 2 * W))
    numpoints = int(case_cfg.get("numpoints", 6))
    table_oversamp = int(case_cfg.get("table_oversamp", 1024))
    norm = str(case_cfg.get("norm", "ortho"))
    kbwidth = 2.34
    alpha = kbwidth * numpoints

    vr = case_cfg.get("value_range")
    image = _sample_tensor((B, C, H, W, 2), g, vr, device, dtype, scale=1.0)
    # Non-uniform k-space trajectory in [-pi, pi]
    omega = (torch.rand((B, 2, M), generator=g, dtype=torch.float64) * 2.0 - 1.0) * math.pi
    omega = omega.to(device=device, dtype=dtype)

    scaling_coef = _compute_scaling_coefs_2d(H, W, grid_h, grid_w, numpoints, alpha).to(device=device, dtype=dtype)
    table_h = _build_kb_table_1d(H, grid_h, numpoints, table_oversamp, alpha).to(device=device, dtype=dtype)
    table_w = _build_kb_table_1d(W, grid_w, numpoints, table_oversamp, alpha).to(device=device, dtype=dtype)

    return {
        "image": image,
        "omega": omega,
        "scaling_coef": scaling_coef,
        "table_h": table_h,
        "table_w": table_w,
        "grid_h": grid_h,
        "grid_w": grid_w,
        "numpoints": numpoints,
        "table_oversamp": table_oversamp,
        "norm": norm,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(
        inputs["image"],
        inputs["omega"],
        inputs["scaling_coef"],
        inputs["table_h"],
        inputs["table_w"],
        int(inputs.get("grid_h", 0)),
        int(inputs.get("grid_w", 0)),
        int(inputs.get("numpoints", 6)),
        int(inputs.get("table_oversamp", 1024)),
        str(inputs.get("norm", "ortho")),
        compute_dtype,
    )
    return {"kspace": out}


def self_test() -> None:
    # 1. Exact Type-2 NUDFT analytical check against direct DFT sum:
    #    F(omega) = (1/sqrt(G_h*G_w)) * sum_{n_h, n_w} x[n_h, n_w] * exp(-i*(omega_h*(n_h - H//2) + omega_w*(n_w - W//2)))
    H, W = 12, 16
    grid_h, grid_w = 24, 32
    M = 32
    cfg = {
        "B": 1, "C": 1, "H": H, "W": W, "M": M,
        "grid_h": grid_h, "grid_w": grid_w, "numpoints": 6, "table_oversamp": 1024,
        "norm": "ortho", "seed": 11,
    }
    inp = get_inputs(cfg, dtype=torch.float64)
    k_nufft = nufft_2d_3d_kaiser_bessel_oracle(
        inp["image"], inp["omega"], inp["scaling_coef"], inp["table_h"], inp["table_w"],
        grid_h, grid_w, 6, 1024, "ortho",
    )

    # Direct exact NUDFT reference (O(H*W*M))
    nh = torch.arange(H, dtype=torch.float64) - (H // 2)
    nw = torch.arange(W, dtype=torch.float64) - (W // 2)
    om_h = inp["omega"][0, 0]  # [M]
    om_w = inp["omega"][0, 1]  # [M]
    phase = -(om_h[:, None, None] * nh[None, :, None] + om_w[:, None, None] * nw[None, None, :])
    img_c = torch.view_as_complex(inp["image"][0, 0].contiguous())
    k_exact = (img_c[None, :, :] * torch.exp(1j * phase)).sum(dim=(-2, -1)) / math.sqrt(grid_h * grid_w)
    rel_err = (torch.view_as_complex(k_nufft[0, 0].contiguous()) - k_exact).abs().max().item() / k_exact.abs().max().item()
    # Nearest-neighbor table lookup at table_oversamp=1024 has O(1/1024) ~ 1e-3 discretization error vs exact NUDFT
    assert rel_err < 2e-3, f"NUFFT vs exact NUDFT relative error too large: {rel_err}"

    # 2. Exact 1:1 check vs direct complex128 double-loop torchkbnufft table_interp_one_batch formula
    padded_ref = F.pad(img_c * inp["scaling_coef"], (0, grid_w - W, 0, grid_h - H))
    grid_ft_ref = torch.fft.fftn(padded_ref, dim=(-2, -1), norm="ortho").reshape(grid_h * grid_w)
    th_c = torch.view_as_complex(inp["table_h"].contiguous())
    tw_c = torch.view_as_complex(inp["table_w"].contiguous())
    tm_h = om_h / (2.0 * math.pi / grid_h)
    tm_w = om_w / (2.0 * math.pi / grid_w)
    base_h = 1 + torch.floor(tm_h - 3.0).to(torch.long)
    base_w = 1 + torch.floor(tm_w - 3.0).to(torch.long)
    center = (6 * 1024) // 2
    acc_ref = torch.zeros(M, dtype=torch.complex128)
    for oh in range(6):
        gh_i = base_h + oh
        dh = torch.round((tm_h - gh_i.to(torch.float64)) * 1024).to(torch.long) + center
        ih = torch.remainder(gh_i, grid_h)
        for ow in range(6):
            gw_i = base_w + ow
            dw = torch.round((tm_w - gw_i.to(torch.float64)) * 1024).to(torch.long) + center
            iw = torch.remainder(gw_i, grid_w)
            acc_ref = acc_ref + th_c[dh] * tw_c[dw] * grid_ft_ref[ih * grid_w + iw]
    k_ref = torch.view_as_real(acc_ref * torch.exp(1j * (om_h * (H // 2) + om_w * (W // 2))))
    assert (k_nufft[0, 0] - k_ref).abs().max().item() < 1e-13, "Separable vs direct table_interp mismatch"

    # 3. Autograd gradcheck on image, scaling_coef, table_h, table_w
    cfg_sm = {
        "B": 1, "C": 1, "H": 4, "W": 4, "M": 5,
        "grid_h": 8, "grid_w": 8, "numpoints": 4, "table_oversamp": 16,
        "norm": "ortho", "seed": 23,
    }
    inp_sm = get_inputs(cfg_sm, dtype=torch.float64)
    ig = inp_sm["image"].clone().requires_grad_(True)
    sg = inp_sm["scaling_coef"].clone().requires_grad_(True)
    thg = inp_sm["table_h"].clone().requires_grad_(True)
    twg = inp_sm["table_w"].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda im, sc, th, tw: nufft_2d_3d_kaiser_bessel_oracle(im, inp_sm["omega"], sc, th, tw, 8, 8, 4, 16, "ortho"),
        (ig, sg, thg, twg),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M1-L4-02 nufft_2d_3d_kaiser_bessel self_test")


if __name__ == "__main__":
    self_test()
