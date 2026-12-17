"""Golden reference for M1-L3-05: real_spherical_harmonic_transform.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Implements orthonormal Real Scalar SHT / Inverse Real SHT (matching NVIDIA torch-harmonics / SFNO)
using real-valued Legendre contractions (zero complex bmm, Ascend CANN 8.3 safe) and
pure-PyTorch Golub-Welsch Gauss-Legendre quadrature.
"""

from __future__ import annotations

import math
from typing import Any

import torch


def _gauss_legendre_quadrature(nlat: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Gauss-Legendre nodes u in (-1, 1) (descending, north-to-south) and weights in FP64."""
    if nlat == 1:
        return torch.tensor([0.0], dtype=torch.float64), torch.tensor([2.0], dtype=torch.float64)
    k = torch.arange(1, nlat, dtype=torch.float64)
    beta = k / torch.sqrt(4.0 * k * k - 1.0)
    J = torch.diag(beta, 1) + torch.diag(beta, -1)
    evals, evecs = torch.linalg.eigh(J)
    u = evals.flip(0)
    w = (2.0 * (evecs[0, :] ** 2)).flip(0)
    return u, w


def _orthonormal_legendre_table(L: int, M: int, u: torch.Tensor) -> torch.Tensor:
    """Compute tilde_P_l^m(u) of shape [L, M, Lat] with int_{-1}^1 (tilde_P_l^m)^2 du = 1/(2*pi)."""
    nlat = u.shape[0]
    P = torch.zeros((L, M, nlat), dtype=torch.float64)
    sin_t = torch.sqrt(torch.clamp(1.0 - u * u, min=0.0))
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)

    # Diagonal l = m
    p_mm = torch.full((nlat,), 1.0 / math.sqrt(2.0), dtype=torch.float64)
    for m in range(min(L, M)):
        if m > 0:
            p_mm = -math.sqrt((2.0 * m + 1.0) / (2.0 * m)) * sin_t * p_mm
        P[m, m] = p_mm * inv_sqrt_2pi
        if m + 1 < L:
            p_m1m = math.sqrt(2.0 * m + 3.0) * u * p_mm
            P[m + 1, m] = p_m1m * inv_sqrt_2pi
            p_prev2 = p_mm
            p_prev1 = p_m1m
            for l in range(m + 2, L):
                a = math.sqrt(((2.0 * l - 1.0) * (2.0 * l + 1.0)) / ((l - m) * (l + m)))
                b = math.sqrt(((2.0 * l + 1.0) * (l - m - 1.0) * (l + m - 1.0)) / ((2.0 * l - 3.0) * (l - m) * (l + m)))
                p_cur = a * u * p_prev1 - b * p_prev2
                P[l, m] = p_cur * inv_sqrt_2pi
                p_prev2, p_prev1 = p_prev1, p_cur
    return P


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

    L, M, nlat = w.shape
    if not inverse:
        # Forward SHT: x [B, C, Lat, Lon] -> [B, C, L, M, 2]
        x_ft = torch.fft.rfft(xc, dim=-1, norm="forward")[..., :M]
        x_ft_real = torch.view_as_real(x_ft) * (2.0 * math.pi)
        # Pure real Legendre contraction along Lat (real & imag share real leg_weights)
        out = torch.einsum("bcjmr,lmj->bclmr", x_ft_real, w)
        return out.to(out_dtype).contiguous()

    # Inverse ISHT: x [B, C, L, M, 2] -> [B, C, Lat, Lon]
    lon_out = nlon if nlon > 0 else max(2 * (M - 1), 2)
    nfreq = lon_out // 2 + 1
    assert M <= nfreq, f"M={M} exceeds nlon//2 + 1 = {nfreq}"
    g_ft_real = torch.einsum("bclmr,lmj->bcjmr", xc, w)
    if M < nfreq:
        pad = torch.zeros(
            (xc.shape[0], xc.shape[1], nlat, nfreq - M, 2),
            device=xc.device,
            dtype=xc.dtype,
        )
        g_ft_real = torch.cat((g_ft_real, pad), dim=-2)
    g_ft = torch.view_as_complex(g_ft_real.contiguous())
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
    vr = case_cfg.get("value_range")

    u, qw = _gauss_legendre_quadrature(Lat)
    P = _orthonormal_legendre_table(L, M, u)
    if not inverse:
        leg_weights = P * qw.view(1, 1, Lat)
        if vr is not None:
            lo, hi = float(vr[0]), float(vr[1])
            x = torch.rand((B, C, Lat, Lon), generator=g, dtype=torch.float64) * (hi - lo) + lo
        else:
            x = torch.randn((B, C, Lat, Lon), generator=g, dtype=torch.float64)
        nlon = 0
    else:
        leg_weights = P
        if vr is not None:
            lo, hi = float(vr[0]), float(vr[1])
            x = torch.rand((B, C, L, M, 2), generator=g, dtype=torch.float64) * (hi - lo) + lo
        else:
            x = torch.randn((B, C, L, M, 2), generator=g, dtype=torch.float64)
        # Enforce real m=0 imaginary zero and upper-triangle l < m zero
        x[..., 0, 1] = 0.0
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
    Lat, Lon, L, M = 16, 32, 12, 12
    u, qw = _gauss_legendre_quadrature(Lat)
    P = _orthonormal_legendre_table(L, M, u)
    w_fwd = P * qw.view(1, 1, Lat)
    w_inv = P
    phi = (2.0 * math.pi / Lon) * torch.arange(Lon, dtype=torch.float64)

    # 1. Pure spherical harmonic mode orthonormality: f = 2 * Re(Y_{l0}^{m0}) -> a_{l0,m0} = 1
    l0, m0 = 5, 3
    f_mode = (2.0 * P[l0, m0, :, None] * torch.cos(m0 * phi)[None, :]).view(1, 1, Lat, Lon)
    coeff = real_spherical_harmonic_transform_oracle(f_mode, w_fwd, inverse=False)
    assert abs(coeff[0, 0, l0, m0, 0].item() - 1.0) < 1e-12
    assert abs(coeff[0, 0, l0, m0, 1].item()) < 1e-12
    coeff_other = coeff.clone()
    coeff_other[0, 0, l0, m0, 0] = 0.0
    assert coeff_other.abs().max().item() < 1e-12

    # 2. Bandlimited ISHT -> SHT -> ISHT exact roundtrip & Parseval theorem on S^2
    g = torch.Generator().manual_seed(42)
    a = torch.randn((2, 3, L, M, 2), generator=g, dtype=torch.float64)
    a[..., 0, 1] = 0.0
    tri = (torch.arange(L)[:, None] >= torch.arange(M)[None, :]).view(1, 1, L, M, 1)
    a = a * tri.to(torch.float64)

    f_grid = real_spherical_harmonic_transform_oracle(a, w_inv, inverse=True, nlon=Lon)
    a_rec = real_spherical_harmonic_transform_oracle(f_grid, w_fwd, inverse=False)
    assert (a_rec - a).abs().max().item() < 1e-12, "SHT(ISHT(a)) roundtrip failed"
    f_rec = real_spherical_harmonic_transform_oracle(a_rec, w_inv, inverse=True, nlon=Lon)
    assert (f_rec - f_grid).abs().max().item() < 1e-12, "ISHT(SHT(f)) roundtrip failed"

    # Spherical Parseval: int_{S^2} f^2 dOmega = sum_{l} (|a_{l,0}|^2 + 2 * sum_{m>0} |a_{l,m}|^2)
    dphi = 2.0 * math.pi / Lon
    e_space = (f_grid**2 * qw.view(1, 1, Lat, 1) * dphi).sum(dim=(-2, -1))
    m_wt = torch.full((M,), 2.0, dtype=torch.float64)
    m_wt[0] = 1.0
    e_spec = ((a[..., 0] ** 2 + a[..., 1] ** 2) * m_wt.view(1, 1, 1, M)).sum(dim=(-2, -1))
    assert (e_space - e_spec).abs().max().item() < 1e-11, "Spherical Parseval failed"

    # 3. Autograd gradcheck (forward & inverse)
    Lat_g, Lon_g, L_g, M_g = 6, 10, 4, 4
    ug, qwg = _gauss_legendre_quadrature(Lat_g)
    Pg = _orthonormal_legendre_table(L_g, M_g, ug)
    xf = torch.randn((1, 2, Lat_g, Lon_g), dtype=torch.float64, requires_grad=True)
    wf = (Pg * qwg.view(1, 1, Lat_g)).clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda t, lw: real_spherical_harmonic_transform_oracle(t, lw, inverse=False),
        (xf, wf),
        eps=1e-6,
        atol=1e-6,
    )
    xi = torch.randn((1, 2, L_g, M_g, 2), dtype=torch.float64, requires_grad=True)
    wi = Pg.clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda t, lw: real_spherical_harmonic_transform_oracle(t, lw, inverse=True, nlon=Lon_g),
        (xi, wi),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M1-L3-05 real_spherical_harmonic_transform self_test")


if __name__ == "__main__":
    self_test()
