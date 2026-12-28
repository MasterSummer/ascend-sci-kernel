"""Golden reference for M1-L3-05: real_spherical_harmonic_transform.

Source-grounded v1.0 extraction from NVIDIA/torch-harmonics
(`torch_harmonics/sht.py`: `RealSHT`, `InverseRealSHT`;
 `torch_harmonics/legendre.py`: `legpoly`;
 `torch_harmonics/quadrature.py`: `clenshaw_curtiss_weights`, `legendre_gauss_weights`).
Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Uses real-valued Legendre contractions (zero complex bmm/matmul, Ascend CANN 8.3 safe)
and exact upstream `(mmax, lmax, nlat)` / `(mmax, nlat, lmax)` table layouts,
folded Clenshaw-Curtis projection for extended equiangular grids, and Nyquist bin scaling.
"""

from __future__ import annotations

import math
from typing import Any

import torch


def _legendre_gauss_weights(n: int, a: float = -1.0, b: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch Golub-Welsch Gauss-Legendre nodes (ascending) and weights on [a, b] in FP64."""
    if n == 1:
        xlg = torch.tensor([0.0], dtype=torch.float64)
        wlg = torch.tensor([2.0], dtype=torch.float64)
    else:
        k = torch.arange(1, n, dtype=torch.float64)
        beta = k / torch.sqrt(4.0 * k * k - 1.0)
        J = torch.diag(beta, 1) + torch.diag(beta, -1)
        evals, evecs = torch.linalg.eigh(J)
        xlg = evals
        wlg = 2.0 * (evecs[0, :] ** 2)
    xlg = (b - a) * 0.5 * xlg + (b + a) * 0.5
    wlg = wlg * (b - a) * 0.5
    return xlg, wlg


def _clenshaw_curtiss_weights(n: int, a: float = -1.0, b: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Verbatim Waldvogel (2006) FFT Clenshaw-Curtis weights from torch_harmonics/quadrature.py."""
    if n <= 1:
        raise ValueError(f"n must be greater than 1, got {n}")
    tcc = torch.cos(torch.linspace(math.pi, 0.0, n, dtype=torch.float64))
    if n == 2:
        wcc = torch.as_tensor([1.0, 1.0], dtype=torch.float64)
    else:
        n1 = n - 1
        N = torch.arange(1, n1, 2, dtype=torch.float64)
        l = len(N)
        m = n1 - l
        v = torch.cat([2.0 / N / (N - 2.0), 1.0 / N[-1:], torch.zeros(m, dtype=torch.float64)])
        v = 0.0 - v[:-1] - torch.flip(v[1:], dims=(0,))
        g0 = -torch.ones(n1, dtype=torch.float64)
        g0[l] = g0[l] + n1
        g0[m] = g0[m] + n1
        g = g0 / (n1**2 - 1 + (n1 % 2))
        wcc = torch.fft.ifft(v + g).real
        wcc = torch.cat((wcc, wcc[:1]))
    tcc = (b - a) * 0.5 * tcc + (b + a) * 0.5
    wcc = wcc * (b - a) * 0.5
    return tcc, wcc


def _precompute_latitudes(nlat: int, grid: str = "equiangular") -> tuple[torch.Tensor, torch.Tensor]:
    """Colatitudes in [0, pi] (north-to-south) and quadrature weights, matching quadrature.py."""
    if grid == "equiangular":
        xlg, wlg = _clenshaw_curtiss_weights(nlat, a=-1.0, b=1.0)
    elif grid == "legendre-gauss":
        xlg, wlg = _legendre_gauss_weights(nlat, a=-1.0, b=1.0)
    else:
        raise ValueError(f"Unknown grid type {grid!r}")
    colats = torch.flip(torch.arccos(xlg.clamp(-1.0, 1.0)), dims=(0,)).clone()
    weights = torch.flip(wlg, dims=(0,)).clone()
    return colats, weights


def _legpoly(
    mmax: int,
    lmax: int,
    x: torch.Tensor,
    norm: str = "ortho",
    inverse: bool = False,
    csphase: bool = True,
) -> torch.Tensor:
    """Verbatim associated Legendre polynomial table (mmax, lmax, len(x)) from torch_harmonics/legendre.py."""
    if norm not in ("ortho", "schmidt", "four-pi", "unnorm"):
        raise ValueError(f"Unknown norm {norm!r}")
    nk = len(x)
    out = torch.zeros((mmax, lmax, nk), dtype=torch.float64, device=x.device)
    if mmax == 0 or lmax == 0:
        return out

    norm_factor = 1.0 if norm == "ortho" else math.sqrt(4.0 * math.pi)
    norm_factor = 1.0 / norm_factor if inverse else norm_factor

    prev1 = torch.zeros((mmax, nk), dtype=torch.float64, device=x.device)
    prev2 = torch.zeros((mmax, nk), dtype=torch.float64, device=x.device)
    cur = torch.zeros((mmax, nk), dtype=torch.float64, device=x.device)
    diag = torch.empty((nk,), dtype=torch.float64, device=x.device)

    for l in range(lmax):
        cur.zero_()
        if l == 0:
            diag_l = torch.full((nk,), norm_factor / math.sqrt(4.0 * math.pi), dtype=torch.float64, device=x.device)
        else:
            sub_l = math.sqrt(2 * l + 1) * x * diag
            diag_l = torch.sqrt(torch.clamp((2 * l + 1) * (1.0 + x) * (1.0 - x) / (2 * l), min=0.0)) * diag

        if l >= 2:
            m_hi = min(mmax - 1, l - 2)
            if m_hi >= 0:
                m = torch.arange(0, m_hi + 1, dtype=torch.float64, device=x.device)
                a_lm = torch.sqrt((2 * l - 1) / (l - m) * (2 * l + 1) / (l + m))
                b_lm = torch.sqrt((l + m - 1) / (l - m) * (2 * l + 1) / (2 * l - 3) * (l - m - 1) / (l + m))
                nr = m_hi + 1
                cur[:nr] = a_lm.unsqueeze(-1) * x.unsqueeze(0) * prev1[:nr] - b_lm.unsqueeze(-1) * prev2[:nr]

        if l >= 1 and l - 1 < mmax:
            cur[l - 1] = sub_l
        if l < mmax:
            cur[l] = diag_l

        if norm == "schmidt":
            factor = math.sqrt(2 * l + 1)
            out[:, l] = cur * factor if inverse else cur / factor
        else:
            out[:, l] = cur

        prev2, prev1, cur = prev1, cur, prev2
        diag = diag_l

    if csphase:
        out[1::2] *= -1.0
    return out


def _precompute_folded_equiangular_weights(
    nlat: int,
    lmax: int,
    mmax: int,
    colats: torch.Tensor,
    norm: str = "ortho",
    csphase: bool = True,
) -> torch.Tensor:
    """Verbatim folded Clenshaw-Curtis analysis projection from torch_harmonics/sht.py."""
    _, dense_qw = _precompute_latitudes(2 * nlat - 1, grid="equiangular")
    dense_weights = 2.0 * math.pi * dense_qw
    native_weights = dense_weights[::2]
    complement = dense_weights[1::2]

    period = 2 * (nlat - 1)
    complementary_weights = torch.zeros(period, dtype=torch.float64)
    complementary_weights[: complement.numel()] = complement

    angle = math.pi * torch.fft.fftfreq(period, dtype=torch.float64)
    phase = torch.complex(angle.cos(), angle.sin())
    phase[period // 2] = 0.0

    parity = torch.ones(mmax, 1, dtype=torch.float64)
    parity[1::2] = -1.0

    basis = _legpoly(mmax, lmax, torch.cos(colats), norm=norm, inverse=False, csphase=csphase)
    # Transpose to (lmax, mmax, nlat) for meridian folding along -1
    x = basis.transpose(-3, -2)
    mirrored = x[..., 1:-1]
    ext = torch.cat((x, parity * mirrored.flip(-1)), dim=-1)
    shifted = torch.fft.ifft(torch.fft.fft(ext, dim=-1) * phase, dim=-1)
    folded = torch.fft.ifft(torch.fft.fft(shifted * complementary_weights, dim=-1) * phase.conj(), dim=-1)
    interior = folded[..., 1 : nlat - 1] + parity * folded[..., nlat:].flip(-1)
    adj = torch.cat((folded[..., :1], interior, folded[..., nlat - 1 : nlat]), dim=-1)
    res = (native_weights * x + adj).real.transpose(-3, -2)
    return res.contiguous()


def _precompute_sht_weights(
    nlat: int,
    nlon: int,
    lmax: int,
    mmax: int,
    inverse: bool,
    grid: str = "equiangular",
    norm: str = "ortho",
    csphase: bool = True,
) -> torch.Tensor:
    """Build exact torch_harmonics RealSHT.weights (mmax, lmax, nlat) or InverseRealSHT.pct (mmax, nlat, lmax)."""
    colats, qw = _precompute_latitudes(nlat, grid=grid)
    if not inverse:
        # Extended folded Clenshaw-Curtis analysis on equiangular grids (matches sht.py _extended_folded_analysis)
        max_exact_deg = (nlat + 1) // 2
        if grid == "equiangular" and max_exact_deg < lmax <= nlat - 1 and mmax <= (nlon + 1) // 2:
            return _precompute_folded_equiangular_weights(nlat, lmax, mmax, colats, norm=norm, csphase=csphase)
        pct = _legpoly(mmax, lmax, torch.cos(colats), norm=norm, inverse=False, csphase=csphase)
        quad_weights = 2.0 * math.pi * qw
        return torch.einsum("mlk,k->mlk", pct, quad_weights).contiguous()

    pct = _legpoly(mmax, lmax, torch.cos(colats), norm=norm, inverse=True, csphase=csphase)
    return pct.permute(0, 2, 1).contiguous()


def _scale_nyquist_real_packed(x_ri: torch.Tensor, nlon: int, factor: float) -> torch.Tensor:
    """Scale the Nyquist frequency bin along dim -2 of [..., M, 2] (matches sht.py _scale_nyquist)."""
    nyquist = nlon // 2
    m_dim = x_ri.shape[-2]
    if nlon % 2 == 0 and nyquist < m_dim:
        bins = torch.arange(m_dim, device=x_ri.device)
        scale = torch.where(bins == nyquist, factor, 1.0).to(x_ri.dtype)
        return x_ri * scale.view(*([1] * (x_ri.ndim - 2)), m_dim, 1)
    return x_ri


def _core(
    x: torch.Tensor,
    leg_weights: torch.Tensor,
    inverse: bool,
    nlon: int,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    out_dtype = x.dtype
    if compute_dtype is not None:
        xc = x.to(compute_dtype)
        w = leg_weights.to(compute_dtype)
    else:
        xc = x.to(torch.float32) if x.dtype in (torch.float16, torch.bfloat16) else x
        w = leg_weights.to(xc.dtype)

    if not inverse:
        # Forward RealSHT: x [B, C, Lat, Lon], leg_weights [M, L, Lat] -> [B, C, L, M, 2]
        M, _L, _nlat = w.shape
        nlon_in = xc.shape[-1]
        x_ft = torch.fft.rfft(xc, dim=-1, norm="forward")[..., :M]
        x_ft_ri = _scale_nyquist_real_packed(torch.view_as_real(x_ft), nlon_in, 0.5)
        # Transpose (..., Lat, M, 2) -> (..., M, Lat, 2) so Lat is stride-1 (matches RealSHT._analyze)
        x_mk = x_ft_ri.transpose(-3, -2)
        out = torch.einsum("bcmkr,mlk->bclmr", x_mk, w)
        return out.to(out_dtype).contiguous()

    # InverseRealSHT: x [B, C, L, M, 2], leg_weights [M, Lat, L] -> [B, C, Lat, Lon]
    M, nlat, _L = w.shape
    lon_out = nlon if nlon > 0 else max(2 * (M - 1), 2)
    nfreq = lon_out // 2 + 1
    assert M <= nfreq, f"M={M} exceeds nlon//2 + 1 = {nfreq}"

    # Transpose (..., L, M, 2) -> (..., M, L, 2) so L is stride-1 (matches InverseRealSHT._synthesize_parts)
    x_ml = xc.transpose(-3, -2)
    g_ri = torch.einsum("bcmlr,mkl->bckmr", x_ml, w)
    g_ri = _scale_nyquist_real_packed(g_ri, lon_out, 2.0)

    # Zero imaginary part at DC (m=0) and even Nyquist (m=lon_out//2) (matches torch_harmonics.fft.irfft)
    imag_mask = torch.ones((M,), device=xc.device, dtype=xc.dtype)
    imag_mask[0] = 0.0
    if lon_out % 2 == 0 and (lon_out // 2) < M:
        imag_mask[lon_out // 2] = 0.0
    g_ri = torch.stack((g_ri[..., 0], g_ri[..., 1] * imag_mask.view(1, 1, 1, M)), dim=-1)

    if M < nfreq:
        pad = torch.zeros(
            (xc.shape[0], xc.shape[1], nlat, nfreq - M, 2),
            device=xc.device,
            dtype=xc.dtype,
        )
        g_ri = torch.cat((g_ri, pad), dim=-2)
    g_ft = torch.view_as_complex(g_ri.contiguous())
    out = torch.fft.irfft(g_ft, n=lon_out, dim=-1, norm="forward")
    return out.to(out_dtype).contiguous()


def real_spherical_harmonic_transform(
    x: torch.Tensor,
    leg_weights: torch.Tensor,
    inverse: bool = False,
    nlon: int = 0,
) -> torch.Tensor:
    """Plain CANN-Bench golden (real Legendre contraction, Ascend CANN 8.3 safe)."""
    return _core(x, leg_weights, inverse, nlon, None)


def real_spherical_harmonic_transform_oracle(
    x: torch.Tensor,
    leg_weights: torch.Tensor,
    inverse: bool = False,
    nlon: int = 0,
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(x, leg_weights, inverse, nlon, None)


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
    Lat = int(case_cfg["Lat"])
    Lon = int(case_cfg["Lon"])
    L = int(case_cfg.get("L", Lat))
    M = int(case_cfg.get("M", min(L, Lon // 2 + 1)))
    inverse = bool(case_cfg.get("inverse", False))
    grid = str(case_cfg.get("grid", "legendre-gauss"))
    norm = str(case_cfg.get("norm", "ortho"))
    vr = case_cfg.get("value_range")

    leg_weights = _precompute_sht_weights(Lat, Lon, L, M, inverse=inverse, grid=grid, norm=norm, csphase=True)
    if not inverse:
        if vr is not None:
            lo, hi = float(vr[0]), float(vr[1])
            x = torch.rand((B, C, Lat, Lon), generator=g, dtype=torch.float64) * (hi - lo) + lo
        else:
            x = torch.randn((B, C, Lat, Lon), generator=g, dtype=torch.float64)
        nlon = 0
    else:
        if vr is not None:
            lo, hi = float(vr[0]), float(vr[1])
            x = torch.rand((B, C, L, M, 2), generator=g, dtype=torch.float64) * (hi - lo) + lo
        else:
            x = torch.randn((B, C, L, M, 2), generator=g, dtype=torch.float64)
        x[..., 0, 1] = 0.0
        if Lon % 2 == 0 and (Lon // 2) < M:
            x[..., Lon // 2, 1] = 0.0
        tri_mask = torch.arange(L)[:, None] >= torch.arange(M)[None, :]
        x = x * tri_mask.view(1, 1, L, M, 1).to(torch.float64)
        nlon = Lon

    return {
        "x": x.to(device=device, dtype=dtype).contiguous(),
        "leg_weights": leg_weights.to(device=device, dtype=dtype).contiguous(),
        "inverse": inverse,
        "nlon": nlon,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(
        inputs["x"],
        inputs["leg_weights"],
        bool(inputs.get("inverse", False)),
        int(inputs.get("nlon", 0)),
        compute_dtype,
    )
    return {"out": out}


def self_test() -> None:
    # 1. Gauss-Legendre & Equiangular (both exact & folded) roundtrip + Parseval
    for grid, Lat, Lon, L, M in [
        ("legendre-gauss", 16, 32, 12, 12),
        ("equiangular", 32, 64, 16, 16),
        ("equiangular", 24, 48, 20, 20),  # extended folded Clenshaw-Curtis
    ]:
        w_fwd = _precompute_sht_weights(Lat, Lon, L, M, inverse=False, grid=grid, norm="ortho")
        w_inv = _precompute_sht_weights(Lat, Lon, L, M, inverse=True, grid=grid, norm="ortho")

        g = torch.Generator().manual_seed(42)
        a = torch.randn((2, 3, L, M, 2), generator=g, dtype=torch.float64)
        a[..., 0, 1] = 0.0
        tri = (torch.arange(L)[:, None] >= torch.arange(M)[None, :]).view(1, 1, L, M, 1)
        a = a * tri.to(torch.float64)

        f_grid = real_spherical_harmonic_transform_oracle(a, w_inv, inverse=True, nlon=Lon)
        a_rec = real_spherical_harmonic_transform_oracle(f_grid, w_fwd, inverse=False)
        assert (a_rec - a).abs().max().item() < 1e-11, f"SHT(ISHT(a)) failed on {grid} L={L}"
        f_rec = real_spherical_harmonic_transform_oracle(a_rec, w_inv, inverse=True, nlon=Lon)
        assert (f_rec - f_grid).abs().max().item() < 1e-11, f"ISHT(SHT(f)) failed on {grid} L={L}"

    # 2. Spherical Parseval theorem on Gauss-Legendre grid
    Lat, Lon, L, M = 16, 32, 12, 12
    _, qw = _precompute_latitudes(Lat, grid="legendre-gauss")
    w_inv = _precompute_sht_weights(Lat, Lon, L, M, inverse=True, grid="legendre-gauss")
    g = torch.Generator().manual_seed(7)
    a = torch.randn((2, 2, L, M, 2), generator=g, dtype=torch.float64)
    a[..., 0, 1] = 0.0
    a = a * (torch.arange(L)[:, None] >= torch.arange(M)[None, :]).view(1, 1, L, M, 1).to(torch.float64)
    f_grid = real_spherical_harmonic_transform_oracle(a, w_inv, inverse=True, nlon=Lon)
    dphi = 2.0 * math.pi / Lon
    e_space = (f_grid**2 * qw.view(1, 1, Lat, 1) * dphi).sum(dim=(-2, -1))
    m_wt = torch.full((M,), 2.0, dtype=torch.float64)
    m_wt[0] = 1.0
    e_spec = ((a[..., 0] ** 2 + a[..., 1] ** 2) * m_wt.view(1, 1, 1, M)).sum(dim=(-2, -1))
    assert (e_space - e_spec).abs().max().item() < 1e-11, "Spherical Parseval failed"

    # 3. Autograd gradcheck (forward & inverse, including Nyquist bin M == Lon // 2 + 1)
    Lat_g, Lon_g, L_g, M_g = 6, 8, 4, 5
    wf = _precompute_sht_weights(Lat_g, Lon_g, L_g, M_g, inverse=False, grid="legendre-gauss").clone().requires_grad_(True)
    xf = torch.randn((1, 2, Lat_g, Lon_g), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda t, lw: real_spherical_harmonic_transform_oracle(t, lw, inverse=False),
        (xf, wf),
        eps=1e-6,
        atol=1e-6,
    )
    wi = _precompute_sht_weights(Lat_g, Lon_g, L_g, M_g, inverse=True, grid="legendre-gauss").clone().requires_grad_(True)
    xi = torch.randn((1, 2, L_g, M_g, 2), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda t, lw: real_spherical_harmonic_transform_oracle(t, lw, inverse=True, nlon=Lon_g),
        (xi, wi),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M1-L3-05 real_spherical_harmonic_transform self_test")


if __name__ == "__main__":
    self_test()
