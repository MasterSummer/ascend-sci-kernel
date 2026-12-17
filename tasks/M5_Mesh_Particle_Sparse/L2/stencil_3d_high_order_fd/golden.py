"""Golden reference for M5-L2-04: stencil_3d_high_order_fd.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`stencil_3d_high_order_fd` / `stencil_3d_high_order_fd_oracle`)
and ASK standalone runner (`get_inputs` / `golden_forward` / `self_test`).
"""

from __future__ import annotations

import math
from typing import Any

import torch


def _stencil_radius(stencil_type: str) -> int:
    if stencil_type in ("star_7", "iso_19", "iso_27"):
        return 1
    if stencil_type == "star_13":
        return 2
    if stencil_type == "star_19":
        return 3
    raise ValueError(f"Unsupported stencil_type: {stencil_type}")


def _core(
    u: torch.Tensor,
    stencil_type: str,
    dx: float,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    out_dtype = u.dtype
    uc = u.to(compute_dtype) if compute_dtype is not None else u
    R = _stencil_radius(stencil_type)
    _, D, H, W = uc.shape
    assert D > 2 * R and H > 2 * R and W > 2 * R, (
        f"Grid ({D},{H},{W}) too small for stencil_type={stencil_type} (R={R})"
    )

    inv_h2 = 1.0 / (float(dx) * float(dx))

    def sl(dz: int, dy: int, dx_i: int) -> torch.Tensor:
        z0, z1 = R + dz, D - R + dz
        y0, y1 = R + dy, H - R + dy
        x0, x1 = R + dx_i, W - R + dx_i
        return uc[:, z0:z1, y0:y1, x0:x1]

    c0 = sl(0, 0, 0)

    if stencil_type == "star_7":
        face = (
            sl(-1, 0, 0) + sl(1, 0, 0)
            + sl(0, -1, 0) + sl(0, 1, 0)
            + sl(0, 0, -1) + sl(0, 0, 1)
        )
        out = (-6.0 * c0 + face) * inv_h2

    elif stencil_type == "star_13":
        s1 = (
            sl(-1, 0, 0) + sl(1, 0, 0)
            + sl(0, -1, 0) + sl(0, 1, 0)
            + sl(0, 0, -1) + sl(0, 0, 1)
        )
        s2 = (
            sl(-2, 0, 0) + sl(2, 0, 0)
            + sl(0, -2, 0) + sl(0, 2, 0)
            + sl(0, 0, -2) + sl(0, 0, 2)
        )
        out = (-7.5 * c0 + (4.0 / 3.0) * s1 - (1.0 / 12.0) * s2) * inv_h2

    elif stencil_type == "star_19":
        s1 = (
            sl(-1, 0, 0) + sl(1, 0, 0)
            + sl(0, -1, 0) + sl(0, 1, 0)
            + sl(0, 0, -1) + sl(0, 0, 1)
        )
        s2 = (
            sl(-2, 0, 0) + sl(2, 0, 0)
            + sl(0, -2, 0) + sl(0, 2, 0)
            + sl(0, 0, -2) + sl(0, 0, 2)
        )
        s3 = (
            sl(-3, 0, 0) + sl(3, 0, 0)
            + sl(0, -3, 0) + sl(0, 3, 0)
            + sl(0, 0, -3) + sl(0, 0, 3)
        )
        out = ((-49.0 / 6.0) * c0 + 1.5 * s1 - 0.15 * s2 + (1.0 / 90.0) * s3) * inv_h2

    elif stencil_type in ("iso_19", "iso_27"):
        face = (
            sl(-1, 0, 0) + sl(1, 0, 0)
            + sl(0, -1, 0) + sl(0, 1, 0)
            + sl(0, 0, -1) + sl(0, 0, 1)
        )
        edge = (
            sl(-1, -1, 0) + sl(-1, 1, 0) + sl(1, -1, 0) + sl(1, 1, 0)
            + sl(-1, 0, -1) + sl(-1, 0, 1) + sl(1, 0, -1) + sl(1, 0, 1)
            + sl(0, -1, -1) + sl(0, -1, 1) + sl(0, 1, -1) + sl(0, 1, 1)
        )
        if stencil_type == "iso_19":
            out = (-4.0 * c0 + (1.0 / 3.0) * face + (1.0 / 6.0) * edge) * inv_h2
        else:
            corner = (
                sl(-1, -1, -1) + sl(-1, -1, 1) + sl(-1, 1, -1) + sl(-1, 1, 1)
                + sl(1, -1, -1) + sl(1, -1, 1) + sl(1, 1, -1) + sl(1, 1, 1)
            )
            out = (
                (-64.0 / 15.0) * c0
                + (7.0 / 15.0) * face
                + 0.1 * edge
                + (1.0 / 30.0) * corner
            ) * inv_h2
    else:
        raise ValueError(f"Unsupported stencil_type: {stencil_type}")

    return out.to(out_dtype).contiguous()


def stencil_3d_high_order_fd(
    u: torch.Tensor,
    stencil_type: str = "star_7",
    dx: float = 1.0,
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(u, stencil_type, dx, None)


def stencil_3d_high_order_fd_oracle(
    u: torch.Tensor,
    stencil_type: str = "star_7",
    dx: float = 1.0,
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(u, stencil_type, dx, None)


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
    H = int(case_cfg["H"])
    W = int(case_cfg["W"])
    stencil_type = str(case_cfg.get("stencil_type", "star_7"))
    dx = float(case_cfg.get("dx", 1.0))
    vr = case_cfg.get("value_range", [-1.0, 1.0])
    lo, hi = float(vr[0]), float(vr[1])

    u = torch.rand((B, D, H, W), generator=g, dtype=torch.float64) * (hi - lo) + lo
    return {
        "u": u.to(device=device, dtype=dtype),
        "stencil_type": stencil_type,
        "dx": dx,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    lap = _core(
        inputs["u"],
        str(inputs.get("stencil_type", "star_7")),
        float(inputs.get("dx", 1.0)),
        compute_dtype,
    )
    return {"lap": lap}


def self_test() -> None:
    # 1. Exact Laplacian on a general 3D quadratic polynomial across all 5 stencil types & non-unit dx
    for dx in (1.0, 0.25):
        D, H, W = 13, 12, 11
        zz = torch.arange(D, dtype=torch.float64) * dx
        yy = torch.arange(H, dtype=torch.float64) * dx
        xx = torch.arange(W, dtype=torch.float64) * dx
        Z, Y, X = torch.meshgrid(zz, yy, xx, indexing="ij")
        # u = 1.7*x^2 - 2.3*y^2 + 0.9*z^2 + 3.1*x*y - 1.4*y*z + 0.5*z*x + 2*x - y + 4*z + 7
        u_quad = (
            1.7 * X**2 - 2.3 * Y**2 + 0.9 * Z**2
            + 3.1 * X * Y - 1.4 * Y * Z + 0.5 * Z * X
            + 2.0 * X - Y + 4.0 * Z + 7.0
        ).unsqueeze(0)
        exact_lap = 2.0 * (1.7 - 2.3 + 0.9)  # = 0.6

        for st in ("star_7", "star_13", "star_19", "iso_19", "iso_27"):
            out = stencil_3d_high_order_fd_oracle(u_quad, stencil_type=st, dx=dx)
            err = (out - exact_lap).abs().max().item()
            assert err < 1e-10, f"Quadratic exactness failed for {st} (dx={dx}): err={err}"

    # 2. Higher-order polynomial exactness: star_13 exact on degree 4, star_19 exact on degree 6
    dx = 0.2
    D = H = W = 13
    coords = torch.arange(D, dtype=torch.float64) * dx
    Z, Y, X = torch.meshgrid(coords, coords, coords, indexing="ij")
    u_deg4 = (X**4 - 0.5 * Y**4 + 0.3 * Z**4).unsqueeze(0)
    lap_deg4_exact = (12.0 * X**2 - 6.0 * Y**2 + 3.6 * Z**2)[2:-2, 2:-2, 2:-2].unsqueeze(0)
    err4 = (stencil_3d_high_order_fd_oracle(u_deg4, stencil_type="star_13", dx=dx) - lap_deg4_exact).abs().max().item()
    assert err4 < 1e-10, f"star_13 degree-4 exactness failed: err={err4}"

    u_deg6 = (X**6 + 0.25 * Y**6 - 0.1 * Z**6).unsqueeze(0)
    lap_deg6_exact = (30.0 * X**4 + 7.5 * Y**4 - 3.0 * Z**4)[3:-3, 3:-3, 3:-3].unsqueeze(0)
    err6 = (stencil_3d_high_order_fd_oracle(u_deg6, stencil_type="star_19", dx=dx) - lap_deg6_exact).abs().max().item()
    assert err6 < 1e-9, f"star_19 degree-6 exactness failed: err={err6}"

    # 3. Convergence order check at fixed interior point (0.5, 0.5, 0.5) on smooth wave
    def trig_err(st: str, N: int) -> float:
        h = 1.0 / N
        c = torch.arange(N, dtype=torch.float64) * h
        Z, Y, X = torch.meshgrid(c, c, c, indexing="ij")
        u = (torch.sin(2.0 * X) * torch.cos(3.0 * Y) * torch.sin(1.5 * Z)).unsqueeze(0)
        R = _stencil_radius(st)
        exact = -(4.0 + 9.0 + 2.25) * u[:, R:-R, R:-R, R:-R]
        got = stencil_3d_high_order_fd_oracle(u, stencil_type=st, dx=h)
        mid = N // 2 - R
        return abs(got[0, mid, mid, mid].item() - exact[0, mid, mid, mid].item())

    for st, expected_order in (("star_7", 2.0), ("star_13", 4.0), ("star_19", 6.0)):
        e1 = trig_err(st, 12)
        e2 = trig_err(st, 24)
        obs_order = math.log2(e1 / e2)
        assert obs_order > expected_order - 0.1, f"Order check failed for {st}: got {obs_order:.2f}"

    # 4. Gradcheck
    u_gc = torch.randn((1, 8, 8, 8), dtype=torch.float64, requires_grad=True)
    for st in ("star_7", "star_13", "iso_27"):
        assert torch.autograd.gradcheck(
            lambda x: stencil_3d_high_order_fd_oracle(x, stencil_type=st, dx=0.5),
            (u_gc,),
            eps=1e-6,
            atol=1e-6,
        )

    print("[PASS] M5-L2-04 stencil_3d_high_order_fd self_test")


if __name__ == "__main__":
    self_test()
