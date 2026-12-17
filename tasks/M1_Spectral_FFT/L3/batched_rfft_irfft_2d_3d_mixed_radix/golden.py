"""Golden reference for M1-L3-01: batched_rfft_irfft_2d_3d_mixed_radix.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`batched_rfft_irfft_2d_3d_mixed_radix` /
`batched_rfft_irfft_2d_3d_mixed_radix_oracle`) and ASK standalone runner.
"""

from __future__ import annotations

import math
from typing import Any

import torch


def _core(
    x: torch.Tensor,
    ndim: int,
    inverse: bool,
    last_dim_size: int,
    norm: str,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    assert ndim in (2, 3), f"ndim must be 2 or 3, got {ndim}"
    out_dtype = x.dtype
    xc = x.to(compute_dtype) if compute_dtype is not None else x
    if xc.dtype in (torch.float16, torch.bfloat16):
        xc = xc.to(torch.float32)

    dims = tuple(range(-ndim, 0))
    if not inverse:
        y_c = torch.fft.rfftn(xc, dim=dims, norm=norm)
        return torch.view_as_real(y_c).to(out_dtype).contiguous()

    z = torch.view_as_complex(xc.contiguous())
    w_out = last_dim_size if last_dim_size > 0 else 2 * (z.shape[-1] - 1)
    spatial_shape = tuple(z.shape[-ndim:-1]) + (w_out,)
    y_r = torch.fft.irfftn(z, s=spatial_shape, dim=dims, norm=norm)
    return y_r.to(out_dtype).contiguous()


def batched_rfft_irfft_2d_3d_mixed_radix(
    x: torch.Tensor,
    ndim: int = 2,
    inverse: bool = False,
    last_dim_size: int = 0,
    norm: str = "ortho",
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(x, ndim, inverse, last_dim_size, norm, None)


def batched_rfft_irfft_2d_3d_mixed_radix_oracle(
    x: torch.Tensor,
    ndim: int = 2,
    inverse: bool = False,
    last_dim_size: int = 0,
    norm: str = "ortho",
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(x, ndim, inverse, last_dim_size, norm, None)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))
    B = int(case_cfg["B"])
    ndim = int(case_cfg.get("ndim", 2))
    inverse = bool(case_cfg.get("inverse", False))
    norm = str(case_cfg.get("norm", "ortho"))
    H = int(case_cfg["H"])
    W = int(case_cfg["W"])
    D = int(case_cfg.get("D", 0))
    vr = case_cfg.get("value_range")

    if not inverse:
        shape = (B, H, W) if ndim == 2 else (B, D, H, W)
        if vr is not None:
            lo, hi = float(vr[0]), float(vr[1])
            x = torch.rand(shape, generator=g, dtype=torch.float64) * (hi - lo) + lo
        else:
            x = torch.randn(shape, generator=g, dtype=torch.float64)
        last_dim_size = 0
    else:
        # Generate Hermitian-consistent spectrum from a real field in value_range so IRFFT is physically valid
        spatial = (B, H, W) if ndim == 2 else (B, D, H, W)
        if vr is not None:
            lo, hi = float(vr[0]), float(vr[1])
            xr = torch.rand(spatial, generator=g, dtype=torch.float64) * (hi - lo) + lo
        else:
            xr = torch.randn(spatial, generator=g, dtype=torch.float64)
        dims = (-2, -1) if ndim == 2 else (-3, -2, -1)
        x = torch.view_as_real(torch.fft.rfftn(xr, dim=dims, norm=norm))
        last_dim_size = W

    return {
        "x": x.to(device=device, dtype=dtype).contiguous(),
        "ndim": ndim,
        "inverse": inverse,
        "last_dim_size": last_dim_size,
        "norm": norm,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(
        inputs["x"],
        int(inputs.get("ndim", 2)),
        bool(inputs.get("inverse", False)),
        int(inputs.get("last_dim_size", 0)),
        str(inputs.get("norm", "ortho")),
        compute_dtype,
    )
    return {"out": out}


def self_test() -> None:
    # 1. Analytical 2D cosine plane wave on mixed-radix grid (12, 15)
    H, W = 12, 15
    kh, kw = 2, 3
    yy = torch.arange(H, dtype=torch.float64)[:, None]
    xx = torch.arange(W, dtype=torch.float64)[None, :]
    wave2d = torch.cos(2.0 * math.pi * (kh * yy / H + kw * xx / W)).unsqueeze(0)
    spec2d = batched_rfft_irfft_2d_3d_mixed_radix_oracle(wave2d, ndim=2, inverse=False, norm="ortho")
    expected_amp = math.sqrt(H * W) / 2.0
    assert abs(spec2d[0, kh, kw, 0].item() - expected_amp) < 1e-12
    assert abs(spec2d[0, kh, kw, 1].item()) < 1e-12
    rec2d = batched_rfft_irfft_2d_3d_mixed_radix_oracle(spec2d, ndim=2, inverse=True, last_dim_size=W, norm="ortho")
    assert (rec2d - wave2d).abs().max().item() < 1e-12

    # 2. Analytical 3D cosine plane wave on mixed-radix grid (6, 9, 10)
    D, H3, W3 = 6, 9, 10
    kd, kh3, kw3 = 1, 2, 3
    zz = torch.arange(D, dtype=torch.float64)[:, None, None]
    yy3 = torch.arange(H3, dtype=torch.float64)[None, :, None]
    xx3 = torch.arange(W3, dtype=torch.float64)[None, None, :]
    wave3d = torch.cos(2.0 * math.pi * (kd * zz / D + kh3 * yy3 / H3 + kw3 * xx3 / W3)).unsqueeze(0)
    spec3d = batched_rfft_irfft_2d_3d_mixed_radix_oracle(wave3d, ndim=3, inverse=False, norm="ortho")
    assert abs(spec3d[0, kd, kh3, kw3, 0].item() - math.sqrt(D * H3 * W3) / 2.0) < 1e-12
    rec3d = batched_rfft_irfft_2d_3d_mixed_radix_oracle(spec3d, ndim=3, inverse=True, last_dim_size=W3, norm="ortho")
    assert (rec3d - wave3d).abs().max().item() < 1e-12

    # 3. Parseval energy conservation + roundtrip for even & odd last dim in 2D and 3D
    for shape in ((3, 12, 16), (3, 15, 17), (2, 6, 9, 10), (2, 5, 7, 9)):
        ndim = len(shape) - 1
        W_cur = shape[-1]
        g = torch.Generator().manual_seed(sum(shape))
        x = torch.randn(shape, generator=g, dtype=torch.float64)
        y = batched_rfft_irfft_2d_3d_mixed_radix_oracle(x, ndim=ndim, inverse=False, norm="ortho")
        e_space = (x**2).sum(dim=tuple(range(1, len(shape))))
        mag2 = y[..., 0] ** 2 + y[..., 1] ** 2
        wt = torch.full((y.shape[-2],), 2.0, dtype=torch.float64)
        wt[0] = 1.0
        if W_cur % 2 == 0:
            wt[-1] = 1.0
        e_freq = (mag2 * wt).sum(dim=tuple(range(1, len(shape))))
        assert (e_space - e_freq).abs().max().item() < 1e-10, f"Parseval failed for {shape}"
        x_rec = batched_rfft_irfft_2d_3d_mixed_radix_oracle(y, ndim=ndim, inverse=True, last_dim_size=W_cur, norm="ortho")
        assert (x_rec - x).abs().max().item() < 1e-12, f"Roundtrip failed for {shape}"

    # 4. Autograd gradcheck (2D & 3D, fwd & inv)
    x2 = torch.randn((2, 6, 7), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda t: batched_rfft_irfft_2d_3d_mixed_radix_oracle(t, ndim=2, inverse=False, norm="ortho"),
        (x2,),
        eps=1e-6,
        atol=1e-6,
    )
    x3 = torch.randn((1, 4, 5, 6), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda t: batched_rfft_irfft_2d_3d_mixed_radix_oracle(t, ndim=3, inverse=False, norm="ortho"),
        (x3,),
        eps=1e-6,
        atol=1e-6,
    )
    s3 = torch.randn((1, 4, 5, 4, 2), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda t: batched_rfft_irfft_2d_3d_mixed_radix_oracle(t, ndim=3, inverse=True, last_dim_size=6, norm="ortho"),
        (s3,),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M1-L3-01 batched_rfft_irfft_2d_3d_mixed_radix self_test")


if __name__ == "__main__":
    self_test()
