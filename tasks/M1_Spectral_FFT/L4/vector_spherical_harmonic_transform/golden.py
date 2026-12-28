"""Golden reference for M1-L4-04: vector_spherical_harmonic_transform.

Source-grounded v1.0 extraction from NVIDIA/torch-harmonics
(`torch_harmonics/sht.py`: `RealVectorSHT`, `InverseRealVectorSHT`;
 `torch_harmonics/legendre.py`: `dlegpoly`, `legpoly`;
 `torch_harmonics/quadrature.py`: `clenshaw_curtiss_weights`, `legendre_gauss_weights`).
Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Matches upstream singularity-free `dlegpoly`, `1/(l*(l+1))` analysis normalization,
negated `weights[1]` sign convention, exact `(2, mmax, lmax, nlat)` / `(2, mmax, nlat, lmax)`
layouts, folded Clenshaw-Curtis analysis, and Nyquist bin scaling (Ascend CANN 8.3 safe).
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


def _dlegpoly(
    mmax: int,
    lmax: int,
    t: torch.Tensor,
    norm: str = "ortho",
    inverse: bool = False,
    csphase: bool = True,
) -> torch.Tensor:
    """Verbatim singularity-free derivative Legendre tables (2, mmax, lmax, len(t)) from torch_harmonics/legendre.py."""
    pct = _legpoly(mmax + 1, lmax + 1, torch.cos(t), norm=norm, inverse=inverse, csphase=False)
    dpct = torch.zeros((2, mmax, lmax, len(t)), dtype=torch.float64, device=t.device)
    if mmax == 0 or lmax == 0:
        return dpct

    m_idx = torch.arange(0, mmax, dtype=torch.float64, device=t.device)
    l_idx = torch.arange(0, lmax, dtype=torch.float64, device=t.device)
    m_g = m_idx.view(mmax, 1)
    l_g = l_idx.view(1, lmax)

    m_minus_1 = (m_idx - 1).clamp(min=0).long()
    m_plus_1 = (m_idx + 1).long()
    mask = ((m_g >= 1) & (m_g <= l_g)).unsqueeze(-1)

    # dpct[0]: d/dtheta P^m_l for 1 <= m <= l
    a0 = torch.sqrt(torch.clamp((l_g + m_g) * (l_g - m_g + 1), min=0.0))
    b0 = torch.sqrt(torch.clamp((l_g - m_g) * (l_g + m_g + 1), min=0.0))
    dpct[0] = mask * 0.5 * (a0.unsqueeze(-1) * pct[m_minus_1, :lmax] - b0.unsqueeze(-1) * pct[m_plus_1, :lmax])

    # m=0 row: -sqrt(l(l+1)) * pct[1, l]
    coef_m0 = -torch.sqrt(l_idx * (l_idx + 1))
    dpct[0, 0, :] = coef_m0.unsqueeze(-1) * pct[1, :lmax]

    # dpct[1]: m P^m_l / sin(theta) (singularity-free via degree l+1)
    c1 = torch.sqrt((2 * l_g + 1) / (2 * l_g + 3))
    a1 = torch.sqrt(torch.clamp((l_g - m_g + 1) * (l_g - m_g + 2), min=0.0))
    b1 = torch.sqrt((l_g + m_g + 1) * (l_g + m_g + 2))
    dpct[1] = mask * 0.5 * c1.unsqueeze(-1) * (
        a1.unsqueeze(-1) * pct[m_minus_1, 1 : lmax + 1] + b1.unsqueeze(-1) * pct[m_plus_1, 1 : lmax + 1]
    )

    if norm == "schmidt":
        correction = torch.sqrt((2 * l_idx + 3) / (2 * l_idx + 1)) if not inverse else torch.sqrt((2 * l_idx + 1) / (2 * l_idx + 3))
        dpct[1] = dpct[1] * correction.view(1, -1, 1)

    if csphase:
        dpct[:, 1::2, :] *= -1.0
    return dpct


def _precompute_folded_equiangular_vector_weights(
    nlat: int,
    lmax: int,
    mmax: int,
    colats: torch.Tensor,
    norm: str = "ortho",
    csphase: bool = True,
) -> torch.Tensor:
    """Verbatim folded Clenshaw-Curtis vector analysis projection from torch_harmonics/sht.py."""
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

    # Tangential vector parity (-1)^(m+1)
    parity = torch.ones(mmax, 1, dtype=torch.float64)
    parity[1::2] = -1.0
    parity = -parity

    basis = _dlegpoly(mmax, lmax, colats, norm=norm, inverse=False, csphase=csphase)
    degrees = torch.arange(lmax, dtype=torch.float64)
    factor = 1.0 / (degrees * (degrees + 1)).clamp(min=1)
    basis = basis * factor[None, None, :, None]
    basis[1].neg_()

    # Mask m <= l
    m_g = torch.arange(mmax)[:, None]
    l_g = torch.arange(lmax)[None, :]
    basis.masked_fill_(~(m_g <= l_g)[None, :, :, None], 0.0)

    x = basis.transpose(-3, -2)  # (2, lmax, mmax, nlat)
    mirrored = x[..., 1:-1]
    ext = torch.cat((x, parity * mirrored.flip(-1)), dim=-1)
    shifted = torch.fft.ifft(torch.fft.fft(ext, dim=-1) * phase, dim=-1)
    folded = torch.fft.ifft(torch.fft.fft(shifted * complementary_weights, dim=-1) * phase.conj(), dim=-1)
    interior = folded[..., 1 : nlat - 1] + parity * folded[..., nlat:].flip(-1)
    adj = torch.cat((folded[..., :1], interior, folded[..., nlat - 1 : nlat]), dim=-1)
    return (native_weights * x + adj).real.transpose(-3, -2).contiguous()


def _precompute_vsht_weights(
    nlat: int,
    nlon: int,
    lmax: int,
    mmax: int,
    inverse: bool,
    grid: str = "equiangular",
    norm: str = "ortho",
    csphase: bool = True,
) -> torch.Tensor:
    """Build exact torch_harmonics RealVectorSHT.weights (2, M, L, Lat) or InverseRealVectorSHT.dpct (2, M, Lat, L)."""
    colats, qw = _precompute_latitudes(nlat, grid=grid)
    if not inverse:
        max_exact_deg = (nlat + 1) // 2
        if grid == "equiangular" and max_exact_deg < lmax <= nlat - 1 and mmax <= (nlon + 1) // 2:
            return _precompute_folded_equiangular_vector_weights(nlat, lmax, mmax, colats, norm=norm, csphase=csphase)
        dpct = _dlegpoly(mmax, lmax, colats, norm=norm, inverse=False, csphase=csphase)
        quad_weights = 2.0 * math.pi * qw
        l = torch.arange(lmax, dtype=torch.float64)
        norm_factor = torch.where(l > 0, 1.0 / l / (l + 1), 1.0)
        weights = torch.einsum("dmlk,k,l->dmlk", dpct, quad_weights, norm_factor).contiguous()
        weights[1] = -1.0 * weights[1]
        return weights

    dpct = _dlegpoly(mmax, lmax, colats, norm=norm, inverse=True, csphase=csphase)
    return dpct.permute(0, 1, 3, 2).contiguous()


def _scale_nyquist_real_packed(x_ri: torch.Tensor, nlon: int, factor: float) -> torch.Tensor:
    nyquist = nlon // 2
    m_dim = x_ri.shape[-2]
    if nlon % 2 == 0 and nyquist < m_dim:
        bins = torch.arange(m_dim, device=x_ri.device)
        scale = torch.where(bins == nyquist, factor, 1.0).to(x_ri.dtype)
        return x_ri * scale.view(*([1] * (x_ri.ndim - 2)), m_dim, 1)
    return x_ri


def _core(
    x: torch.Tensor,
    v_leg_weights: torch.Tensor,
    inverse: bool,
    nlon: int,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    out_dtype = x.dtype
    if compute_dtype is not None:
        xc = x.to(compute_dtype)
        w = v_leg_weights.to(compute_dtype)
    else:
        xc = x.to(torch.float32) if x.dtype in (torch.float16, torch.bfloat16) else x
        w = v_leg_weights.to(xc.dtype)

    if not inverse:
        # Forward RealVectorSHT: x [B, C, 2, Lat, Lon], v_leg_weights [2, M, L, Lat] -> [B, C, 2, L, M, 2]
        M, _L, _nlat = w.shape[1], w.shape[2], w.shape[3]
        nlon_in = xc.shape[-1]
        v_ft = torch.fft.rfft(xc, dim=-1, norm="forward")[..., :M]
        v_ft_ri = _scale_nyquist_real_packed(torch.view_as_real(v_ft), nlon_in, 0.5)
        v_mk = v_ft_ri.transpose(-3, -2)  # [B, C, 2, M, Lat, 2]

        # Real-valued contractions along Lat (exact RealVectorSHT._analyze, Ascend CANN 8.3 safe)
        y0 = torch.einsum("bcpmkr,mlk->bcplmr", v_mk, w[0])
        y1 = torch.einsum("bcpmkr,mlk->bcplmr", v_mk, w[1])

        x0_re, x0_im = y0[:, :, 0, ..., 0], y0[:, :, 0, ..., 1]
        x1_re, x1_im = y0[:, :, 1, ..., 0], y0[:, :, 1, ..., 1]
        z0_re, z0_im = y1[:, :, 0, ..., 0], y1[:, :, 0, ..., 1]
        z1_re, z1_im = y1[:, :, 1, ..., 0], y1[:, :, 1, ..., 1]

        s_re = x0_re - z1_im
        s_im = x0_im + z1_re
        t_re = -z0_im - x1_re
        t_im = z0_re - x1_im

        out_re = torch.stack((s_re, t_re), dim=2)
        out_im = torch.stack((s_im, t_im), dim=2)
        out = torch.stack((out_re, out_im), dim=-1)
        return out.to(out_dtype).contiguous()

    # InverseRealVectorSHT: x [B, C, 2, L, M, 2], v_leg_weights [2, M, Lat, L] -> [B, C, 2, Lat, Lon]
    M, nlat, _L = w.shape[1], w.shape[2], w.shape[3]
    lon_out = nlon if nlon > 0 else max(2 * (M - 1), 2)
    nfreq = lon_out // 2 + 1
    assert M <= nfreq, f"M={M} exceeds nlon//2 + 1 = {nfreq}"

    x_ml = xc.transpose(-3, -2)  # [B, C, 2, M, L, 2]
    y0 = torch.einsum("bcpmlr,mkl->bcpkmr", x_ml, w[0])
    y1 = torch.einsum("bcpmlr,mkl->bcpkmr", x_ml, w[1])

    x0_re, x0_im = y0[:, :, 0, ..., 0], y0[:, :, 0, ..., 1]
    x1_re, x1_im = y0[:, :, 1, ..., 0], y0[:, :, 1, ..., 1]
    z0_re, z0_im = y1[:, :, 0, ..., 0], y1[:, :, 0, ..., 1]
    z1_re, z1_im = y1[:, :, 1, ..., 0], y1[:, :, 1, ..., 1]

    # Exact InverseRealVectorSHT._synthesize_parts coupling
    srl = x0_re - z1_im
    sim = x0_im + z1_re
    trl = -z0_im - x1_re
    tim = z0_re - x1_im

    out_re = torch.stack((srl, trl), dim=2)
    out_im = torch.stack((sim, tim), dim=2)
    v_ri = torch.stack((out_re, out_im), dim=-1)  # [B, C, 2, Lat, M, 2]
    v_ri = _scale_nyquist_real_packed(v_ri, lon_out, 2.0)

    imag_mask = torch.ones((M,), device=xc.device, dtype=xc.dtype)
    imag_mask[0] = 0.0
    if lon_out % 2 == 0 and (lon_out // 2) < M:
        imag_mask[lon_out // 2] = 0.0
    v_ri = torch.stack((v_ri[..., 0], v_ri[..., 1] * imag_mask.view(1, 1, 1, 1, M)), dim=-1)

    if M < nfreq:
        pad = torch.zeros(
            (xc.shape[0], xc.shape[1], 2, nlat, nfreq - M, 2),
            device=xc.device,
            dtype=xc.dtype,
        )
        v_ri = torch.cat((v_ri, pad), dim=-2)
    v_ft = torch.view_as_complex(v_ri.contiguous())
    out = torch.fft.irfft(v_ft, n=lon_out, dim=-1, norm="forward")
    return out.to(out_dtype).contiguous()


def vector_spherical_harmonic_transform(
    x: torch.Tensor,
    v_leg_weights: torch.Tensor,
    inverse: bool = False,
    nlon: int = 0,
) -> torch.Tensor:
    """Plain CANN-Bench golden (real-decomposed coupled Legendre contractions, Ascend CANN 8.3 safe)."""
    return _core(x, v_leg_weights, inverse, nlon, None)


def vector_spherical_harmonic_transform_oracle(
    x: torch.Tensor,
    v_leg_weights: torch.Tensor,
    inverse: bool = False,
    nlon: int = 0,
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(x, v_leg_weights, inverse, nlon, None)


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
    L = int(case_cfg.get("L", max(2, Lat - 1)))
    M = int(case_cfg.get("M", min(L, Lon // 2 + 1)))
    inverse = bool(case_cfg.get("inverse", False))
    grid = str(case_cfg.get("grid", "legendre-gauss"))
    norm = str(case_cfg.get("norm", "ortho"))
    vr = case_cfg.get("value_range")

    v_leg_weights = _precompute_vsht_weights(Lat, Lon, L, M, inverse=inverse, grid=grid, norm=norm, csphase=True)
    if not inverse:
        if vr is not None:
            lo, hi = float(vr[0]), float(vr[1])
            x = torch.rand((B, C, 2, Lat, Lon), generator=g, dtype=torch.float64) * (hi - lo) + lo
        else:
            x = torch.randn((B, C, 2, Lat, Lon), generator=g, dtype=torch.float64)
        nlon = 0
    else:
        if vr is not None:
            lo, hi = float(vr[0]), float(vr[1])
            x = torch.rand((B, C, 2, L, M, 2), generator=g, dtype=torch.float64) * (hi - lo) + lo
        else:
            x = torch.randn((B, C, 2, L, M, 2), generator=g, dtype=torch.float64)
        # Scale spectral coefficients by 1/sqrt(l(l+1)) so synthesized wind field stays O(1)
        l_idx = torch.arange(L, dtype=torch.float64)
        l_scale = torch.where(l_idx > 0, 1.0 / torch.sqrt(l_idx * (l_idx + 1.0)), 0.0)
        x = x * l_scale.view(1, 1, 1, L, 1, 1)
        x[..., 0, 1] = 0.0
        if Lon % 2 == 0 and (Lon // 2) < M:
            x[..., Lon // 2, 1] = 0.0
        tri_mask = torch.arange(L)[:, None] >= torch.arange(M)[None, :]
        x = x * tri_mask.view(1, 1, 1, L, M, 1).to(torch.float64)
        nlon = Lon

    return {
        "x": x.to(device=device, dtype=dtype).contiguous(),
        "v_leg_weights": v_leg_weights.to(device=device, dtype=dtype).contiguous(),
        "inverse": inverse,
        "nlon": nlon,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(
        inputs["x"],
        inputs["v_leg_weights"],
        bool(inputs.get("inverse", False)),
        int(inputs.get("nlon", 0)),
        compute_dtype,
    )
    return {"out": out}


def self_test() -> None:
    # 1. Roundtrip across Gauss-Legendre, exact Equiangular, and folded Equiangular grids
    for grid, Lat, Lon, L, M in [
        ("legendre-gauss", 18, 36, 12, 12),
        ("equiangular", 32, 64, 16, 16),
        ("equiangular", 24, 48, 20, 20),  # extended folded Clenshaw-Curtis
    ]:
        w_fwd = _precompute_vsht_weights(Lat, Lon, L, M, inverse=False, grid=grid, norm="ortho")
        w_inv = _precompute_vsht_weights(Lat, Lon, L, M, inverse=True, grid=grid, norm="ortho")

        g = torch.Generator().manual_seed(99)
        a = torch.randn((2, 2, 2, L, M, 2), generator=g, dtype=torch.float64)
        a[:, :, :, 0, :, :] = 0.0
        a[..., 0, 1] = 0.0
        tri = (torch.arange(L)[:, None] >= torch.arange(M)[None, :]).view(1, 1, 1, L, M, 1)
        a = a * tri.to(torch.float64)

        v_grid = vector_spherical_harmonic_transform_oracle(a, w_inv, inverse=True, nlon=Lon)
        a_rec = vector_spherical_harmonic_transform_oracle(v_grid, w_fwd, inverse=False)
        assert (a_rec - a).abs().max().item() < 1e-11, f"VSHT(IVSHT(a)) failed on {grid} L={L}"
        v_rec = vector_spherical_harmonic_transform_oracle(a_rec, w_inv, inverse=True, nlon=Lon)
        assert (v_rec - v_grid).abs().max().item() < 1e-11, f"IVSHT(VSHT(v)) failed on {grid} L={L}"

    # 2. Vector spherical Parseval theorem with torch-harmonics l*(l+1) norm
    Lat, Lon, L, M = 18, 36, 12, 12
    _, qw = _precompute_latitudes(Lat, grid="legendre-gauss")
    w_inv = _precompute_vsht_weights(Lat, Lon, L, M, inverse=True, grid="legendre-gauss")
    g = torch.Generator().manual_seed(19)
    a = torch.randn((2, 2, 2, L, M, 2), generator=g, dtype=torch.float64)
    a[:, :, :, 0, :, :] = 0.0
    a[..., 0, 1] = 0.0
    a = a * (torch.arange(L)[:, None] >= torch.arange(M)[None, :]).view(1, 1, 1, L, M, 1).to(torch.float64)
    v_grid = vector_spherical_harmonic_transform_oracle(a, w_inv, inverse=True, nlon=Lon)
    dphi = 2.0 * math.pi / Lon
    e_space = (v_grid**2 * qw.view(1, 1, 1, Lat, 1) * dphi).sum(dim=(-3, -2, -1))
    l_wt = (torch.arange(L, dtype=torch.float64) * (torch.arange(L, dtype=torch.float64) + 1.0)).view(1, 1, 1, L, 1)
    m_wt = torch.full((M,), 2.0, dtype=torch.float64)
    m_wt[0] = 1.0
    e_spec = ((a[..., 0] ** 2 + a[..., 1] ** 2) * l_wt * m_wt.view(1, 1, 1, 1, M)).sum(dim=(-3, -2, -1))
    assert (e_space - e_spec).abs().max().item() < 1e-10, "Vector spherical Parseval failed"

    # 3. Autograd gradcheck (forward & inverse, including Nyquist bin)
    Lat_g, Lon_g, L_g, M_g = 6, 8, 4, 5
    wf = _precompute_vsht_weights(Lat_g, Lon_g, L_g, M_g, inverse=False, grid="legendre-gauss").clone().requires_grad_(True)
    xf = torch.randn((1, 2, 2, Lat_g, Lon_g), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda t, lw: vector_spherical_harmonic_transform_oracle(t, lw, inverse=False),
        (xf, wf),
        eps=1e-6,
        atol=1e-6,
    )
    wi = _precompute_vsht_weights(Lat_g, Lon_g, L_g, M_g, inverse=True, grid="legendre-gauss").clone().requires_grad_(True)
    xi = torch.randn((1, 2, 2, L_g, M_g, 2), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda t, lw: vector_spherical_harmonic_transform_oracle(t, lw, inverse=True, nlon=Lon_g),
        (xi, wi),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M1-L4-04 vector_spherical_harmonic_transform self_test")


if __name__ == "__main__":
    self_test()
