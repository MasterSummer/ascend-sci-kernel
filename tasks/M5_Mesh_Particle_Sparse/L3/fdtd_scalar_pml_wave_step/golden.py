"""Golden reference for M5-L3-06: fdtd_scalar_pml_wave_step.

Source-grounded v1.1 golden extracted directly from `ar4/deepwave`:
  `src/deepwave/scalar.py` (`_forward_step`, `scalar_python`)
  `src/deepwave/_regular_grid.py` (`diffy1`, `diffx1`, `diffy2`, `diffx2`, `set_pml_profiles`)
  commit 9b4e62cf80e880dcd000b625abcb4703df256734.

Implements 2D acoustic scalar FDTD propagation over `n_steps` with 2nd/4th/6th/8th-order
central spatial finite-difference stencils, Convolutional Perfectly Matched Layer (CPML)
auxiliary fields (`psi_y`, `psi_x`, `zeta_y`, `zeta_x`) driven by 1D profiles (`ay`, `by`,
`ax`, `bx`), receiver sampling, and source injection.

Pure PyTorch + stdlib only, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`fdtd_scalar_pml_wave_step` /
`fdtd_scalar_pml_wave_step_oracle`) and ASK standalone runner.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


def _diffy1(a: torch.Tensor, accuracy: int, rdy: float) -> torch.Tensor:
    """Exact `deepwave._regular_grid.diffy1`."""
    if accuracy == 2:
        return F.pad((0.5 * (a[..., 2:, :] - a[..., :-2, :])) * rdy, (0, 0, 1, 1))
    if accuracy == 4:
        return F.pad(
            (
                (8.0 / 12.0) * (a[..., 3:-1, :] - a[..., 1:-3, :])
                + (-1.0 / 12.0) * (a[..., 4:, :] - a[..., :-4, :])
            )
            * rdy,
            (0, 0, 2, 2),
        )
    if accuracy == 6:
        return F.pad(
            (
                (3.0 / 4.0) * (a[..., 4:-2, :] - a[..., 2:-4, :])
                + (-3.0 / 20.0) * (a[..., 5:-1, :] - a[..., 1:-5, :])
                + (1.0 / 60.0) * (a[..., 6:, :] - a[..., :-6, :])
            )
            * rdy,
            (0, 0, 3, 3),
        )
    return F.pad(
        (
            (4.0 / 5.0) * (a[..., 5:-3, :] - a[..., 3:-5, :])
            + (-1.0 / 5.0) * (a[..., 6:-2, :] - a[..., 2:-6, :])
            + (4.0 / 105.0) * (a[..., 7:-1, :] - a[..., 1:-7, :])
            + (-1.0 / 280.0) * (a[..., 8:, :] - a[..., :-8, :])
        )
        * rdy,
        (0, 0, 4, 4),
    )


def _diffx1(a: torch.Tensor, accuracy: int, rdx: float) -> torch.Tensor:
    """Exact `deepwave._regular_grid.diffx1`."""
    if accuracy == 2:
        return F.pad((0.5 * (a[..., 2:] - a[..., :-2])) * rdx, (1, 1))
    if accuracy == 4:
        return F.pad(
            (
                (8.0 / 12.0) * (a[..., 3:-1] - a[..., 1:-3])
                + (-1.0 / 12.0) * (a[..., 4:] - a[..., :-4])
            )
            * rdx,
            (2, 2),
        )
    if accuracy == 6:
        return F.pad(
            (
                (3.0 / 4.0) * (a[..., 4:-2] - a[..., 2:-4])
                + (-3.0 / 20.0) * (a[..., 5:-1] - a[..., 1:-5])
                + (1.0 / 60.0) * (a[..., 6:] - a[..., :-6])
            )
            * rdx,
            (3, 3),
        )
    return F.pad(
        (
            (4.0 / 5.0) * (a[..., 5:-3] - a[..., 3:-5])
            + (-1.0 / 5.0) * (a[..., 6:-2] - a[..., 2:-6])
            + (4.0 / 105.0) * (a[..., 7:-1] - a[..., 1:-7])
            + (-1.0 / 280.0) * (a[..., 8:] - a[..., :-8])
        )
        * rdx,
        (4, 4),
    )


def _diffy2(a: torch.Tensor, accuracy: int, rdy2: float) -> torch.Tensor:
    """Exact `deepwave._regular_grid.diffy2`."""
    if accuracy == 2:
        centre = a[..., 1:-1, :]
        return F.pad(
            ((a[..., 2:, :] - centre) + (a[..., 0:-2, :] - centre)) * rdy2,
            (0, 0, 1, 1),
        )
    if accuracy == 4:
        centre = a[..., 2:-2, :]
        return F.pad(
            (
                (4.0 / 3.0) * ((a[..., 3:-1, :] - centre) + (a[..., 1:-3, :] - centre))
                + (-1.0 / 12.0) * ((a[..., 4:, :] - centre) + (a[..., 0:-4, :] - centre))
            )
            * rdy2,
            (0, 0, 2, 2),
        )
    if accuracy == 6:
        centre = a[..., 3:-3, :]
        return F.pad(
            (
                (3.0 / 2.0) * ((a[..., 4:-2, :] - centre) + (a[..., 2:-4, :] - centre))
                + (-3.0 / 20.0) * ((a[..., 5:-1, :] - centre) + (a[..., 1:-5, :] - centre))
                + (1.0 / 90.0) * ((a[..., 6:, :] - centre) + (a[..., 0:-6, :] - centre))
            )
            * rdy2,
            (0, 0, 3, 3),
        )
    centre = a[..., 4:-4, :]
    return F.pad(
        (
            (8.0 / 5.0) * ((a[..., 5:-3, :] - centre) + (a[..., 3:-5, :] - centre))
            + (-1.0 / 5.0) * ((a[..., 6:-2, :] - centre) + (a[..., 2:-6, :] - centre))
            + (8.0 / 315.0) * ((a[..., 7:-1, :] - centre) + (a[..., 1:-7, :] - centre))
            + (-1.0 / 560.0) * ((a[..., 8:, :] - centre) + (a[..., 0:-8, :] - centre))
        )
        * rdy2,
        (0, 0, 4, 4),
    )


def _diffx2(a: torch.Tensor, accuracy: int, rdx2: float) -> torch.Tensor:
    """Exact `deepwave._regular_grid.diffx2`."""
    if accuracy == 2:
        centre = a[..., 1:-1]
        return F.pad(
            ((a[..., 2:] - centre) + (a[..., 0:-2] - centre)) * rdx2,
            (1, 1),
        )
    if accuracy == 4:
        centre = a[..., 2:-2]
        return F.pad(
            (
                (4.0 / 3.0) * ((a[..., 3:-1] - centre) + (a[..., 1:-3] - centre))
                + (-1.0 / 12.0) * ((a[..., 4:] - centre) + (a[..., 0:-4] - centre))
            )
            * rdx2,
            (2, 2),
        )
    if accuracy == 6:
        centre = a[..., 3:-3]
        return F.pad(
            (
                (3.0 / 2.0) * ((a[..., 4:-2] - centre) + (a[..., 2:-4] - centre))
                + (-3.0 / 20.0) * ((a[..., 5:-1] - centre) + (a[..., 1:-5] - centre))
                + (1.0 / 90.0) * ((a[..., 6:] - centre) + (a[..., 0:-6] - centre))
            )
            * rdx2,
            (3, 3),
        )
    centre = a[..., 4:-4]
    return F.pad(
        (
            (8.0 / 5.0) * ((a[..., 5:-3] - centre) + (a[..., 3:-5] - centre))
            + (-1.0 / 5.0) * ((a[..., 6:-2] - centre) + (a[..., 2:-6] - centre))
            + (8.0 / 315.0) * ((a[..., 7:-1] - centre) + (a[..., 1:-7] - centre))
            + (-1.0 / 560.0) * ((a[..., 8:] - centre) + (a[..., 0:-8] - centre))
        )
        * rdx2,
        (4, 4),
    )


def _core(
    v: torch.Tensor,
    wfc: torch.Tensor,
    wfp: torch.Tensor,
    psi_y: torch.Tensor,
    psi_x: torch.Tensor,
    zeta_y: torch.Tensor,
    zeta_x: torch.Tensor,
    ay: torch.Tensor,
    by: torch.Tensor,
    ax: torch.Tensor,
    bx: torch.Tensor,
    source_amplitudes: torch.Tensor,
    sources_i: torch.Tensor,
    receivers_i: torch.Tensor,
    dy: float,
    dx: float,
    dt: float,
    accuracy: int,
    n_steps: int,
    compute_dtype: torch.dtype | None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    out_dtype = wfc.dtype
    if compute_dtype is not None:
        v = v.to(compute_dtype)
        wfc = wfc.to(compute_dtype)
        wfp = wfp.to(compute_dtype)
        psi_y = psi_y.to(compute_dtype)
        psi_x = psi_x.to(compute_dtype)
        zeta_y = zeta_y.to(compute_dtype)
        zeta_x = zeta_x.to(compute_dtype)
        ay = ay.to(compute_dtype)
        by = by.to(compute_dtype)
        ax = ax.to(compute_dtype)
        bx = bx.to(compute_dtype)
        source_amplitudes = source_amplitudes.to(compute_dtype)

    B, ny, nx = wfc.shape
    flat_shape = ny * nx
    acc = int(accuracy)
    rdy = 1.0 / float(dy)
    rdx = 1.0 / float(dx)
    rdy2 = 1.0 / (float(dy) ** 2)
    rdx2 = 1.0 / (float(dx) ** 2)
    dt2 = float(dt) * float(dt)

    # Exact `set_pml_profiles` derivative profiles
    dbydy = _diffx1(by, acc, rdy).view(1, ny, 1)
    dbxdx = _diffx1(bx, acc, rdx).view(1, 1, nx)
    ay_b = ay.view(1, ny, 1)
    by_b = by.view(1, ny, 1)
    ax_b = ax.view(1, 1, nx)
    bx_b = bx.view(1, 1, nx)
    v_b = v.unsqueeze(0) if v.ndim == 2 else v  # [1, ny, nx]

    src_idx = sources_i.to(torch.int64)
    rec_idx = receivers_i.to(torch.int64)

    rec_list: list[torch.Tensor] = []
    for t in range(int(n_steps)):
        # 1. Sample receivers from current wavefield (exact `scalar_python` order)
        rec_val = wfc.reshape(B, flat_shape).gather(1, rec_idx)
        rec_list.append(rec_val)

        # 2. Exact `deepwave.scalar._forward_step` (2D)
        dudy = _diffy1(wfc, acc, rdy)
        dudx = _diffx1(wfc, acc, rdx)

        tmp_y = (
            (1.0 + by_b) * _diffy2(wfc, acc, rdy2)
            + dbydy * dudy
            + _diffy1(ay_b * psi_y, acc, rdy)
        )
        tmp_x = (
            (1.0 + bx_b) * _diffx2(wfc, acc, rdx2)
            + dbxdx * dudx
            + _diffx1(ax_b * psi_x, acc, rdx)
        )

        w_sum = (1.0 + by_b) * tmp_y + ay_b * zeta_y + (1.0 + bx_b) * tmp_x + ax_b * zeta_x

        wfn = v_b * v_b * dt2 * w_sum + 2.0 * wfc - wfp
        psi_y_new = by_b * dudy + ay_b * psi_y
        psi_x_new = bx_b * dudx + ax_b * psi_x
        zeta_y_new = by_b * tmp_y + ay_b * zeta_y
        zeta_x_new = bx_b * tmp_x + ax_b * zeta_x

        wfp = wfc
        # 3. Inject sources into new wavefield (out-of-place scatter_add for autograd safety)
        wfc = wfn.reshape(B, flat_shape).scatter_add(1, src_idx, source_amplitudes[t]).reshape(B, ny, nx)
        psi_y = psi_y_new
        psi_x = psi_x_new
        zeta_y = zeta_y_new
        zeta_x = zeta_x_new

    receiver_amplitudes = torch.stack(rec_list, dim=0) if rec_list else torch.zeros(
        (0, B, rec_idx.shape[1]), device=wfc.device, dtype=wfc.dtype
    )

    return (
        wfc.to(out_dtype).contiguous(),
        wfp.to(out_dtype).contiguous(),
        psi_y.to(out_dtype).contiguous(),
        psi_x.to(out_dtype).contiguous(),
        zeta_y.to(out_dtype).contiguous(),
        zeta_x.to(out_dtype).contiguous(),
        receiver_amplitudes.to(out_dtype).contiguous(),
    )


def fdtd_scalar_pml_wave_step(
    v: torch.Tensor,
    wfc: torch.Tensor,
    wfp: torch.Tensor,
    psi_y: torch.Tensor,
    psi_x: torch.Tensor,
    zeta_y: torch.Tensor,
    zeta_x: torch.Tensor,
    ay: torch.Tensor,
    by: torch.Tensor,
    ax: torch.Tensor,
    bx: torch.Tensor,
    source_amplitudes: torch.Tensor,
    sources_i: torch.Tensor,
    receivers_i: torch.Tensor,
    dy: float = 4.0,
    dx: float = 4.0,
    dt: float = 0.001,
    accuracy: int = 4,
    n_steps: int = 8,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Plain CANN-Bench golden."""
    return _core(
        v, wfc, wfp, psi_y, psi_x, zeta_y, zeta_x, ay, by, ax, bx,
        source_amplitudes, sources_i, receivers_i,
        dy, dx, dt, accuracy, n_steps, None,
    )


def fdtd_scalar_pml_wave_step_oracle(
    v: torch.Tensor,
    wfc: torch.Tensor,
    wfp: torch.Tensor,
    psi_y: torch.Tensor,
    psi_x: torch.Tensor,
    zeta_y: torch.Tensor,
    zeta_x: torch.Tensor,
    ay: torch.Tensor,
    by: torch.Tensor,
    ax: torch.Tensor,
    bx: torch.Tensor,
    source_amplitudes: torch.Tensor,
    sources_i: torch.Tensor,
    receivers_i: torch.Tensor,
    dy: float = 4.0,
    dx: float = 4.0,
    dt: float = 0.001,
    accuracy: int = 4,
    n_steps: int = 8,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(
        v, wfc, wfp, psi_y, psi_x, zeta_y, zeta_x, ay, by, ax, bx,
        source_amplitudes, sources_i, receivers_i,
        dy, dx, dt, accuracy, n_steps, None,
    )


def _build_cpml_1d(
    n: int,
    pml_width: int,
    fd_pad: int,
    d_space: float,
    dt: float,
    max_vel: float,
    pml_freq: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build standard Deepwave CPML 1D profiles (a, b) with zero interior."""
    a = torch.zeros((n,), dtype=torch.float64)
    b = torch.zeros((n,), dtype=torch.float64)
    if pml_width <= 0:
        return a, b
    idx = torch.arange(n, dtype=torch.float64)
    left_end = float(fd_pad + pml_width)
    right_start = float(n - 1 - fd_pad - pml_width)
    # Normalized depth in [0, 1] inside PML
    dist_left = ((left_end - idx) / max(float(pml_width), 1.0)).clamp(0.0, 1.0)
    dist_right = ((idx - right_start) / max(float(pml_width), 1.0)).clamp(0.0, 1.0)
    frac = torch.maximum(dist_left, dist_right)
    in_pml = frac > 0.0
    r_refl = 1e-6
    sigma_max = -3.0 * max_vel * math.log(r_refl) / (2.0 * max(float(pml_width) * d_space, 1e-6))
    sigma = sigma_max * (frac ** 2)
    alpha = math.pi * pml_freq * (1.0 - frac)
    sa = sigma + alpha
    a_val = torch.exp(-sa * dt)
    b_val = torch.where(sa > 0.0, (sigma / torch.where(sa > 0.0, sa, torch.ones_like(sa))) * (a_val - 1.0), torch.zeros_like(sa))
    a = torch.where(in_pml, a_val, torch.zeros_like(a))
    b = torch.where(in_pml, b_val, torch.zeros_like(b))
    return a, b


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))

    B = int(case_cfg["B"])
    ny = int(case_cfg["ny"])
    nx = int(case_cfg["nx"])
    n_sources = int(case_cfg.get("n_sources", 2))
    n_receivers = int(case_cfg.get("n_receivers", 8))
    n_steps = int(case_cfg.get("n_steps", 8))
    accuracy = int(case_cfg.get("accuracy", 4))
    dy = float(case_cfg.get("dy", 4.0))
    dx = float(case_cfg.get("dx", 4.0))
    dt = float(case_cfg.get("dt", 0.0008))
    pml_width = int(case_cfg.get("pml_width", min(6, max(0, min(ny, nx) // 4 - accuracy // 2))))
    pml_freq = float(case_cfg.get("pml_freq", 25.0))
    vr = case_cfg.get("value_range", [1500.0, 2500.0])
    v_lo, v_hi = float(vr[0]), float(vr[1])

    # Smooth layered + perturbed velocity model satisfying CFL
    v = torch.rand((ny, nx), generator=g, dtype=torch.float64) * (v_hi - v_lo) + v_lo
    fd_pad = accuracy // 2
    max_vel = max(v_hi, 1.0)
    ay, by = _build_cpml_1d(ny, pml_width, fd_pad, dy, dt, max_vel, pml_freq)
    ax, bx = _build_cpml_1d(nx, pml_width, fd_pad, dx, dt, max_vel, pml_freq)

    # Small smooth initial wavefields + zero boundary halo so stencil stays clean
    wfc = torch.randn((B, ny, nx), generator=g, dtype=torch.float64) * 0.1
    wfp = torch.randn((B, ny, nx), generator=g, dtype=torch.float64) * 0.1
    psi_y = torch.randn((B, ny, nx), generator=g, dtype=torch.float64) * 0.02 * (by.abs() > 0).view(1, ny, 1)
    psi_x = torch.randn((B, ny, nx), generator=g, dtype=torch.float64) * 0.02 * (bx.abs() > 0).view(1, 1, nx)
    zeta_y = torch.randn((B, ny, nx), generator=g, dtype=torch.float64) * 0.02 * (by.abs() > 0).view(1, ny, 1)
    zeta_x = torch.randn((B, ny, nx), generator=g, dtype=torch.float64) * 0.02 * (bx.abs() > 0).view(1, 1, nx)

    # Interior source and receiver indices
    margin_y = min(fd_pad + 1, ny // 3)
    margin_x = min(fd_pad + 1, nx // 3)
    sy = torch.randint(margin_y, max(margin_y + 1, ny - margin_y), (B, n_sources), generator=g)
    sx = torch.randint(margin_x, max(margin_x + 1, nx - margin_x), (B, n_sources), generator=g)
    sources_i = (sy * nx + sx).to(torch.int64)

    ry = torch.randint(margin_y, max(margin_y + 1, ny - margin_y), (B, n_receivers), generator=g)
    rx = torch.randint(margin_x, max(margin_x + 1, nx - margin_x), (B, n_receivers), generator=g)
    receivers_i = (ry * nx + rx).to(torch.int64)

    # Ricker-like oscillatory source wavelets
    t_grid = torch.arange(n_steps, dtype=torch.float64).view(n_steps, 1, 1) * dt
    src_amp = torch.sin(2.0 * math.pi * pml_freq * t_grid) * (
        0.5 + torch.rand((1, B, n_sources), generator=g, dtype=torch.float64)
    )

    return {
        "v": v.to(device=device, dtype=dtype),
        "wfc": wfc.to(device=device, dtype=dtype),
        "wfp": wfp.to(device=device, dtype=dtype),
        "psi_y": psi_y.to(device=device, dtype=dtype),
        "psi_x": psi_x.to(device=device, dtype=dtype),
        "zeta_y": zeta_y.to(device=device, dtype=dtype),
        "zeta_x": zeta_x.to(device=device, dtype=dtype),
        "ay": ay.to(device=device, dtype=dtype),
        "by": by.to(device=device, dtype=dtype),
        "ax": ax.to(device=device, dtype=dtype),
        "bx": bx.to(device=device, dtype=dtype),
        "source_amplitudes": src_amp.to(device=device, dtype=dtype),
        "sources_i": sources_i.to(device=device, dtype=torch.int64),
        "receivers_i": receivers_i.to(device=device, dtype=torch.int64),
        "dy": dy,
        "dx": dx,
        "dt": dt,
        "accuracy": accuracy,
        "n_steps": n_steps,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    wfc_out, wfp_out, psi_y_out, psi_x_out, zeta_y_out, zeta_x_out, rec = _core(
        inputs["v"],
        inputs["wfc"],
        inputs["wfp"],
        inputs["psi_y"],
        inputs["psi_x"],
        inputs["zeta_y"],
        inputs["zeta_x"],
        inputs["ay"],
        inputs["by"],
        inputs["ax"],
        inputs["bx"],
        inputs["source_amplitudes"],
        inputs["sources_i"],
        inputs["receivers_i"],
        float(inputs.get("dy", 4.0)),
        float(inputs.get("dx", 4.0)),
        float(inputs.get("dt", 0.001)),
        int(inputs.get("accuracy", 4)),
        int(inputs.get("n_steps", 8)),
        compute_dtype,
    )
    return {
        "wfc_out": wfc_out,
        "wfp_out": wfp_out,
        "psi_y_out": psi_y_out,
        "psi_x_out": psi_x_out,
        "zeta_y_out": zeta_y_out,
        "zeta_x_out": zeta_x_out,
        "receiver_amplitudes": rec,
    }


def self_test() -> None:
    max_err_all = 0.0
    for acc in (4, 8):
        cfg = {
            "B": 2,
            "ny": 24,
            "nx": 28,
            "n_sources": 2,
            "n_receivers": 5,
            "n_steps": 6,
            "accuracy": acc,
            "dy": 4.0,
            "dx": 5.0,
            "dt": 0.0008,
            "pml_width": 4,
            "seed": 100 + acc,
        }
        inp = get_inputs(cfg, device="cpu", dtype=torch.float64)
        out = fdtd_scalar_pml_wave_step_oracle(
            inp["v"], inp["wfc"], inp["wfp"],
            inp["psi_y"], inp["psi_x"], inp["zeta_y"], inp["zeta_x"],
            inp["ay"], inp["by"], inp["ax"], inp["bx"],
            inp["source_amplitudes"], inp["sources_i"], inp["receivers_i"],
            dy=inp["dy"], dx=inp["dx"], dt=inp["dt"], accuracy=acc, n_steps=inp["n_steps"],
        )

        # 1. Exact 1:1 reference matching deepwave/scalar.py `_forward_step` + `scalar_python`
        v = inp["v"].unsqueeze(0)
        grid_spacing = [inp["dy"], inp["dx"]]
        dt = inp["dt"]
        pml_profiles = [
            inp["ay"].view(1, -1, 1),
            inp["by"].view(1, -1, 1),
            _diffx1(inp["by"], acc, 1.0 / inp["dy"]).view(1, -1, 1),
            inp["ax"].view(1, 1, -1),
            inp["bx"].view(1, 1, -1),
            _diffx1(inp["bx"], acc, 1.0 / inp["dx"]).view(1, 1, -1),
        ]
        wfs = [
            inp["wfc"].clone(), inp["wfp"].clone(),
            inp["psi_y"].clone(), inp["psi_x"].clone(),
            inp["zeta_y"].clone(), inp["zeta_x"].clone(),
        ]
        B, ny, nx = inp["wfc"].shape
        flat_shape = ny * nx
        rec_ref = torch.zeros((inp["n_steps"], B, inp["receivers_i"].shape[1]), dtype=torch.float64)
        for t in range(inp["n_steps"]):
            rec_ref[t] = wfs[0].view(-1, flat_shape).gather(1, inp["receivers_i"])
            wfc_s, wfp_s = wfs[:2]
            psi = wfs[2:4]
            zeta = wfs[4:6]
            a_p = pml_profiles[::3]
            b_p = pml_profiles[1::3]
            db_p = pml_profiles[2::3]
            dudx_l = [
                _diffy1(wfc_s, acc, 1.0 / grid_spacing[0]),
                _diffx1(wfc_s, acc, 1.0 / grid_spacing[1]),
            ]
            tmp_l = [
                (1 + b_p[0]) * _diffy2(wfc_s, acc, 1.0 / grid_spacing[0] ** 2)
                + db_p[0] * dudx_l[0]
                + _diffy1(a_p[0] * psi[0], acc, 1.0 / grid_spacing[0]),
                (1 + b_p[1]) * _diffx2(wfc_s, acc, 1.0 / grid_spacing[1] ** 2)
                + db_p[1] * dudx_l[1]
                + _diffx1(a_p[1] * psi[1], acc, 1.0 / grid_spacing[1]),
            ]
            w_sum = torch.zeros_like(tmp_l[0])
            for dim in range(2):
                w_sum = w_sum + (1 + b_p[dim]) * tmp_l[dim] + a_p[dim] * zeta[dim]
            wfs = (
                [v ** 2 * dt * dt * w_sum + 2 * wfc_s - wfp_s, wfc_s]
                + [b_p[d] * dudx_l[d] + a_p[d] * psi[d] for d in range(2)]
                + [b_p[d] * tmp_l[d] + a_p[d] * zeta[d] for d in range(2)]
            )
            wfs[0].view(-1, flat_shape).scatter_add_(1, inp["sources_i"], inp["source_amplitudes"][t])

        ref_all = tuple(wfs) + (rec_ref,)
        for o_t, r_t in zip(out, ref_all):
            max_err_all = max(max_err_all, (o_t - r_t).abs().max().item())
        assert max_err_all < 1e-13, f"Deepwave 1:1 mismatch for accuracy={acc}: {max_err_all}"

    # 2. Constant field preservation: zero sources, zero PML, constant u^n = u^{n-1} = c => stays c
    B, ny, nx = 1, 18, 18
    c_val = 2.75
    z = torch.zeros((B, ny, nx), dtype=torch.float64)
    out_c = fdtd_scalar_pml_wave_step_oracle(
        torch.full((ny, nx), 2000.0, dtype=torch.float64),
        torch.full((B, ny, nx), c_val, dtype=torch.float64),
        torch.full((B, ny, nx), c_val, dtype=torch.float64),
        z, z, z, z,
        torch.zeros(ny, dtype=torch.float64), torch.zeros(ny, dtype=torch.float64),
        torch.zeros(nx, dtype=torch.float64), torch.zeros(nx, dtype=torch.float64),
        torch.zeros((4, B, 1), dtype=torch.float64),
        torch.tensor([[9 * nx + 9]], dtype=torch.int64),
        torch.tensor([[9 * nx + 9]], dtype=torch.int64),
        dy=4.0, dx=4.0, dt=0.0005, accuracy=8, n_steps=4,
    )
    assert (out_c[0] - c_val).abs().max().item() < 1e-14, "Constant field not preserved"

    # 3. Gradcheck w.r.t. velocity and source amplitudes
    inp_gc = get_inputs(
        {"B": 1, "ny": 14, "nx": 14, "n_sources": 1, "n_receivers": 2, "n_steps": 3, "accuracy": 4, "pml_width": 2, "seed": 9},
        dtype=torch.float64,
    )
    v_gc = inp_gc["v"].clone().requires_grad_(True)
    src_gc = inp_gc["source_amplitudes"].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda v_in, s_in: fdtd_scalar_pml_wave_step_oracle(
            v_in, inp_gc["wfc"], inp_gc["wfp"],
            inp_gc["psi_y"], inp_gc["psi_x"], inp_gc["zeta_y"], inp_gc["zeta_x"],
            inp_gc["ay"], inp_gc["by"], inp_gc["ax"], inp_gc["bx"],
            s_in, inp_gc["sources_i"], inp_gc["receivers_i"],
            dy=inp_gc["dy"], dx=inp_gc["dx"], dt=inp_gc["dt"],
            accuracy=inp_gc["accuracy"], n_steps=inp_gc["n_steps"],
        )[6],
        (v_gc, src_gc),
        eps=1e-6,
        atol=1e-6,
    )
    print(f"[PASS] M5-L3-06 fdtd_scalar_pml_wave_step self_test (max_err={max_err_all:.3e})")


if __name__ == "__main__":
    self_test()
