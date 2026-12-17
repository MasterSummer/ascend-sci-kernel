"""Golden reference for M1-L3-07: wavelet_2d_3d_dwt_wno.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Implements differentiable multi-level separable periodic 2D/3D orthogonal DWT/IDWT
fused with coarsest-level subband channel contraction (Wavelet Neural Operator, WNO).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

# Standard orthonormal Daubechies scaling filters (sum = sqrt(2), norm2 = 1)
_WAVELET_FILTERS: dict[str, list[float]] = {
    "haar": [0.7071067811865476, 0.7071067811865476],
    "db2": [
        -0.12940952255126037,
        0.2241438680420134,
        0.8365163037378079,
        0.48296291314453416,
    ],
    "db3": [
        0.035226291885709536,
        -0.08544127388202666,
        -0.13501102001025458,
        0.45987750211849154,
        0.8068915093110925,
        0.33267055295008263,
    ],
    "db4": [
        -0.010597401785069032,
        0.0328830116668852,
        0.030841381835560764,
        -0.18703481171909309,
        -0.027983769416859854,
        0.6308807679298589,
        0.7148465705529157,
        0.2303778133088965,
    ],
}


def _qmf_pair(h_lo: torch.Tensor) -> torch.Tensor:
    """Build [2, 1, F] analysis filterbank (h_lo, h_hi) from orthonormal scaling filter h_lo."""
    F_len = h_lo.shape[0]
    assert F_len >= 2 and F_len % 2 == 0, f"Filter length must be even >= 2, got {F_len}"
    signs = torch.where(
        (torch.arange(F_len, device=h_lo.device) % 2) == 0,
        torch.ones(F_len, device=h_lo.device, dtype=h_lo.dtype),
        -torch.ones(F_len, device=h_lo.device, dtype=h_lo.dtype),
    )
    h_hi = signs * h_lo.flip(0)
    return torch.stack((h_lo, h_hi), dim=0).unsqueeze(1)


def _dwt1d_periodic(x: torch.Tensor, filt: torch.Tensor, dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Periodic 1D orthogonal DWT along `dim` (even length N) -> (lo, hi) each length N//2."""
    F_len = filt.shape[-1]
    xt = x.transpose(dim, -1).contiguous()
    orig_prefix = xt.shape[:-1]
    N = xt.shape[-1]
    assert N % 2 == 0, f"Spatial dim {dim} has length {N}, must be even"

    idx = torch.arange(N + F_len - 2, device=x.device) % N
    x_ext = xt.reshape(-1, 1, N).index_select(-1, idx)
    y = F.conv1d(x_ext, filt, stride=2)
    lo = y[:, 0, :].reshape(*orig_prefix, N // 2).transpose(dim, -1)
    hi = y[:, 1, :].reshape(*orig_prefix, N // 2).transpose(dim, -1)
    return lo, hi


def _idwt1d_periodic(lo: torch.Tensor, hi: torch.Tensor, filt: torch.Tensor, dim: int) -> torch.Tensor:
    """Exact transpose (inverse) of periodic 1D orthogonal DWT along `dim`."""
    F_len = filt.shape[-1]
    lot = lo.transpose(dim, -1).contiguous()
    hit = hi.transpose(dim, -1).contiguous()
    orig_prefix = lot.shape[:-1]
    half = lot.shape[-1]
    N = half * 2
    pad_left = F_len // 2 - 1

    # Stack [M, 2, half] and circularly extend on the left by pad_left
    yh = torch.stack((lot.reshape(-1, half), hit.reshape(-1, half)), dim=1)
    if pad_left > 0:
        idx = torch.arange(-pad_left, half, device=lo.device) % half
        yh = yh.index_select(-1, idx)
    # conv_transpose1d with [2, 1, F] maps [M, 2, half + pad_left] -> [M, 1, N + 2*(F - 2)]
    rec = F.conv_transpose1d(yh, filt, stride=2)
    start = F_len - 2
    out = rec[:, 0, start : start + N].reshape(*orig_prefix, N).transpose(dim, -1)
    return out


def _dwt_nd_single(x: torch.Tensor, filt: torch.Tensor, spatial_dims: tuple[int, ...]) -> list[torch.Tensor]:
    """One level of separable N-D DWT; returns 2^d subbands (index 0 = all-low approx)."""
    bands = [x]
    for d in spatial_dims:
        nxt: list[torch.Tensor] = []
        for b in bands:
            lo, hi = _dwt1d_periodic(b, filt, d)
            nxt.append(lo)
            nxt.append(hi)
        bands = nxt
    return bands


def _idwt_nd_single(bands: list[torch.Tensor], filt: torch.Tensor, spatial_dims: tuple[int, ...]) -> torch.Tensor:
    """One level of separable N-D IDWT; exact inverse of _dwt_nd_single."""
    cur = bands
    for d in reversed(spatial_dims):
        nxt: list[torch.Tensor] = []
        for i in range(0, len(cur), 2):
            nxt.append(_idwt1d_periodic(cur[i], cur[i + 1], filt, d))
        cur = nxt
    return cur[0]


def _core(
    x: torch.Tensor,
    h_lo: torch.Tensor,
    w: torch.Tensor,
    levels: int,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    assert x.ndim in (4, 5), f"Expected 4D [B,C,H,W] or 5D [B,C,D,H,W] x, got {tuple(x.shape)}"
    assert levels >= 1, f"levels must be >= 1, got {levels}"
    out_dtype = x.dtype
    if compute_dtype is not None:
        xc = x.to(compute_dtype)
        hc = h_lo.to(compute_dtype)
        wc = w.to(compute_dtype)
    else:
        xc = x
        hc = h_lo.to(xc.dtype)
        wc = w.to(xc.dtype)

    ndim = xc.ndim - 2
    spatial_dims = tuple(range(2, xc.ndim))
    filt = _qmf_pair(hc)

    # Multi-level DWT down to coarsest level J
    approx = xc
    coarsest_bands: list[torch.Tensor] = []
    for lvl in range(levels):
        bands = _dwt_nd_single(approx, filt, spatial_dims)
        if lvl == levels - 1:
            coarsest_bands = bands
        else:
            approx = bands[0]

    # Subband channel mixing at coarsest level J
    # coarsest_bands[s]: [B, C_in, *coarse], wc[s]: [C_in, C_out, *coarse]
    eq = "bihw,iohw->bohw" if ndim == 2 else "bidhw,iodhw->bodhw"
    mixed_bands = [torch.einsum(eq, b, wc[s]) for s, b in enumerate(coarsest_bands)]

    # Multi-level IDWT back to full resolution (finer-level details are zero)
    rec = _idwt_nd_single(mixed_bands, filt, spatial_dims)
    for _ in range(levels - 1):
        zeros_like_rec = torch.zeros_like(rec)
        num_sub = 1 << ndim
        rec = _idwt_nd_single([rec] + [zeros_like_rec] * (num_sub - 1), filt, spatial_dims)
    return rec.to(out_dtype).contiguous()


def wavelet_2d_3d_dwt_wno(
    x: torch.Tensor,
    h_lo: torch.Tensor,
    w: torch.Tensor,
    levels: int = 1,
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(x, h_lo, w, levels, None)


def wavelet_2d_3d_dwt_wno_oracle(
    x: torch.Tensor,
    h_lo: torch.Tensor,
    w: torch.Tensor,
    levels: int = 1,
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(x, h_lo, w, levels, None)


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
    C_out = int(case_cfg["C_out"])
    H = int(case_cfg["H"])
    W = int(case_cfg["W"])
    D = int(case_cfg.get("D", 0))
    levels = int(case_cfg.get("levels", 1))
    wname = str(case_cfg.get("wavelet", "db2"))
    vr = case_cfg.get("value_range")

    div = 1 << levels
    if D <= 0:
        assert H % div == 0 and W % div == 0
        x_shape = (B, C_in, H, W)
        w_shape = (4, C_in, C_out, H // div, W // div)
    else:
        assert D % div == 0 and H % div == 0 and W % div == 0
        x_shape = (B, C_in, D, H, W)
        w_shape = (8, C_in, C_out, D // div, H // div, W // div)

    h_lo = torch.tensor(_WAVELET_FILTERS[wname], dtype=torch.float64)
    scale = 1.0 / math.sqrt(C_in)
    if vr is not None:
        lo, hi = float(vr[0]), float(vr[1])
        x = torch.rand(x_shape, generator=g, dtype=torch.float64) * (hi - lo) + lo
        w = torch.rand(w_shape, generator=g, dtype=torch.float64) * ((hi - lo) * scale) + (lo * scale)
    else:
        x = torch.randn(x_shape, generator=g, dtype=torch.float64)
        w = torch.randn(w_shape, generator=g, dtype=torch.float64) * scale

    return {
        "x": x.to(device=device, dtype=dtype).contiguous(),
        "h_lo": h_lo.to(device=device, dtype=dtype).contiguous(),
        "w": w.to(device=device, dtype=dtype).contiguous(),
        "levels": levels,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(
        inputs["x"],
        inputs["h_lo"],
        inputs["w"],
        int(inputs.get("levels", 1)),
        compute_dtype,
    )
    return {"out": out}


def self_test() -> None:
    # 1. Perfect reconstruction for Haar, db2, db3, db4 in 2D and 3D (levels=1, identity w)
    g = torch.Generator().manual_seed(77)
    for wname, vals in _WAVELET_FILTERS.items():
        h_lo = torch.tensor(vals, dtype=torch.float64)
        # 2D PR
        x2 = torch.randn((2, 3, 16, 20), generator=g, dtype=torch.float64)
        w2 = torch.eye(3, dtype=torch.float64).view(1, 3, 3, 1, 1).expand(4, 3, 3, 8, 10).contiguous()
        y2 = wavelet_2d_3d_dwt_wno_oracle(x2, h_lo, w2, levels=1)
        assert (y2 - x2).abs().max().item() < 1e-12, f"2D PR failed for {wname}"

        # 3D PR
        x3 = torch.randn((1, 2, 8, 8, 12), generator=g, dtype=torch.float64)
        w3 = torch.eye(2, dtype=torch.float64).view(1, 2, 2, 1, 1, 1).expand(8, 2, 2, 4, 4, 6).contiguous()
        y3 = wavelet_2d_3d_dwt_wno_oracle(x3, h_lo, w3, levels=1)
        assert (y3 - x3).abs().max().item() < 1e-12, f"3D PR failed for {wname}"

    # 2. Constant field preservation under multi-level projection (levels=2, 3) & energy Parseval
    h_db4 = torch.tensor(_WAVELET_FILTERS["db4"], dtype=torch.float64)
    filt = _qmf_pair(h_db4)
    x_const = torch.full((1, 2, 16, 16), 3.25, dtype=torch.float64)
    w_id2 = torch.eye(2, dtype=torch.float64).view(1, 2, 2, 1, 1).expand(4, 2, 2, 4, 4).contiguous()
    y_const = wavelet_2d_3d_dwt_wno_oracle(x_const, h_db4, w_id2, levels=2)
    assert (y_const - x_const).abs().max().item() < 1e-12, "Constant field not preserved by multi-level WNO"

    x_rand = torch.randn((2, 2, 16, 16), generator=g, dtype=torch.float64)
    bands1 = _dwt_nd_single(x_rand, filt, (2, 3))
    e_in = (x_rand**2).sum(dim=(2, 3))
    e_sub = sum((b**2).sum(dim=(2, 3)) for b in bands1)
    assert (e_in - e_sub).abs().max().item() < 1e-11, "2D DWT Parseval failed"

    # 3. Autograd gradcheck (2D levels=2 & 3D levels=1)
    inp2 = get_inputs({"B": 1, "C_in": 2, "C_out": 2, "H": 8, "W": 8, "levels": 2, "wavelet": "db2", "seed": 5}, dtype=torch.float64)
    x2g = inp2["x"].clone().requires_grad_(True)
    h2g = inp2["h_lo"].clone().requires_grad_(True)
    w2g = inp2["w"].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda a, b, c: wavelet_2d_3d_dwt_wno_oracle(a, b, c, levels=2),
        (x2g, h2g, w2g),
        eps=1e-6,
        atol=1e-6,
    )
    inp3 = get_inputs({"B": 1, "C_in": 2, "C_out": 1, "D": 4, "H": 4, "W": 4, "levels": 1, "wavelet": "haar", "seed": 6}, dtype=torch.float64)
    x3g = inp3["x"].clone().requires_grad_(True)
    h3g = inp3["h_lo"].clone().requires_grad_(True)
    w3g = inp3["w"].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda a, b, c: wavelet_2d_3d_dwt_wno_oracle(a, b, c, levels=1),
        (x3g, h3g, w3g),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M1-L3-07 wavelet_2d_3d_dwt_wno self_test")


if __name__ == "__main__":
    self_test()
