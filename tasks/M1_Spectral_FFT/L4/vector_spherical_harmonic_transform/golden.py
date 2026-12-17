"""Golden reference for M1-L4-04: vector_spherical_harmonic_transform.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Implements orthonormal Vector Spherical Harmonic Transform (RealVectorSHT /
InverseRealVectorSHT, matching NVIDIA torch-harmonics / SFNO) with coupled
spheroidal/toroidal real-valued Legendre contractions (Ascend CANN 8.3 safe).
"""

from __future__ import annotations

import math
from typing import Any

import torch


def _gauss_legendre_quadrature(nlat: int) -> tuple[torch.Tensor, torch.Tensor]:
    if nlat == 1:
        return torch.tensor([0.0], dtype=torch.float64), torch.tensor([2.0], dtype=torch.float64)
    k = torch.arange(1, nlat, dtype=torch.float64)
    beta = k / torch.sqrt(4.0 * k * k - 1.0)
    J = torch.diag(beta, 1) + torch.diag(beta, -1)
    evals, evecs = torch.linalg.eigh(J)
    return evals.flip(0), (2.0 * (evecs[0, :] ** 2)).flip(0)


def _vector_legendre_tables(L: int, M: int, u: torch.Tensor) -> torch.Tensor:
    """Compute [2, L, M, Lat] orthonormal vector spherical harmonic latitude tables [D_lm, C_lm].

    D_lm(theta) = (1 / sqrt(l*(l+1))) * d(tilde_P_l^m(cos theta))/dtheta
    C_lm(theta) = (1 / sqrt(l*(l+1))) * (m / sin theta) * tilde_P_l^m(cos theta)
    """
    nlat = u.shape[0]
    P = torch.zeros((L, M, nlat), dtype=torch.float64)
    sin_t = torch.sqrt(torch.clamp(1.0 - u * u, min=1e-30))
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)

    p_mm = torch.full((nlat,), 1.0 / math.sqrt(2.0), dtype=torch.float64)
    for m in range(min(L, M)):
        if m > 0:
            p_mm = -math.sqrt((2.0 * m + 1.0) / (2.0 * m)) * sin_t * p_mm
        P[m, m] = p_mm * inv_sqrt_2pi
        if m + 1 < L:
            p_m1m = math.sqrt(2.0 * m + 3.0) * u * p_mm
            P[m + 1, m] = p_m1m * inv_sqrt_2pi
            p_prev2, p_prev1 = p_mm, p_m1m
            for l in range(m + 2, L):
                a = math.sqrt(((2.0 * l - 1.0) * (2.0 * l + 1.0)) / ((l - m) * (l + m)))
                b = math.sqrt(((2.0 * l + 1.0) * (l - m - 1.0) * (l + m - 1.0)) / ((2.0 * l - 3.0) * (l - m) * (l + m)))
                p_cur = a * u * p_prev1 - b * p_prev2
                P[l, m] = p_cur * inv_sqrt_2pi
                p_prev2, p_prev1 = p_prev1, p_cur

    D = torch.zeros((L, M, nlat), dtype=torch.float64)
    C = torch.zeros((L, M, nlat), dtype=torch.float64)
    for l in range(1, L):
        norm_l = 1.0 / math.sqrt(float(l * (l + 1)))
        for m in range(min(l + 1, M)):
            # d(tilde_P_l^m)/dtheta = (1/sin_t) * (l * u * P[l, m] - sqrt((2l+1)(l^2-m^2)/(2l-1)) * P[l-1, m])
            if l > m:
                coef = math.sqrt(((2.0 * l + 1.0) * (l * l - m * m)) / (2.0 * l - 1.0))
                dP = (l * u * P[l, m] - coef * P[l - 1, m]) / sin_t
            else:
                dP = (l * u * P[l, m]) / sin_t
            D[l, m] = norm_l * dP
            C[l, m] = norm_l * (m / sin_t) * P[l, m]

    return torch.stack((D, C), dim=0)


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

    D, C = w[0], w[1]  # each [L, M, Lat]
    L, M, nlat = D.shape

    if not inverse:
        # Forward VSHT: x [B, C_ch, 2, Lat, Lon] -> [B, C_ch, 2, L, M, 2]
        v_ft = torch.fft.rfft(xc, dim=-1, norm="forward")[..., :M]
        v_ft_real = torch.view_as_real(v_ft) * (2.0 * math.pi)  # [B, C_ch, 2, Lat, M, 2]
        vt_r, vt_i = v_ft_real[:, :, 0, ..., 0], v_ft_real[:, :, 0, ..., 1]
        vp_r, vp_i = v_ft_real[:, :, 1, ..., 0], v_ft_real[:, :, 1, ..., 1]

        # S = sum_j (D * V_theta - i * C * V_phi)
        # T = sum_j (i * C * V_theta + D * V_phi)
        S_r = torch.einsum("bcjm,lmj->bclm", vt_r, D) + torch.einsum("bcjm,lmj->bclm", vp_i, C)
        S_i = torch.einsum("bcjm,lmj->bclm", vt_i, D) - torch.einsum("bcjm,lmj->bclm", vp_r, C)
        T_r = -torch.einsum("bcjm,lmj->bclm", vt_i, C) + torch.einsum("bcjm,lmj->bclm", vp_r, D)
        T_i = torch.einsum("bcjm,lmj->bclm", vt_r, C) + torch.einsum("bcjm,lmj->bclm", vp_i, D)

        S = torch.stack((S_r, S_i), dim=-1)
        T = torch.stack((T_r, T_i), dim=-1)
        out = torch.stack((S, T), dim=2)
        return out.to(out_dtype).contiguous()

    # Inverse IVSHT: x [B, C_ch, 2, L, M, 2] -> [B, C_ch, 2, Lat, Lon]
    lon_out = nlon if nlon > 0 else max(2 * (M - 1), 2)
    nfreq = lon_out // 2 + 1
    assert M <= nfreq, f"M={M} exceeds nlon//2 + 1 = {nfreq}"

    S_r, S_i = xc[:, :, 0, ..., 0], xc[:, :, 0, ..., 1]
    T_r, T_i = xc[:, :, 1, ..., 0], xc[:, :, 1, ..., 1]

    # V_theta = sum_l (D * S - i * C * T)
    # V_phi   = sum_l (i * C * S + D * T)
    vt_r = torch.einsum("bclm,lmj->bcjm", S_r, D) + torch.einsum("bclm,lmj->bcjm", T_i, C)
    vt_i = torch.einsum("bclm,lmj->bcjm", S_i, D) - torch.einsum("bclm,lmj->bcjm", T_r, C)
    vp_r = -torch.einsum("bclm,lmj->bcjm", S_i, C) + torch.einsum("bclm,lmj->bcjm", T_r, D)
    vp_i = torch.einsum("bclm,lmj->bcjm", S_r, C) + torch.einsum("bclm,lmj->bcjm", T_i, D)

    vt = torch.stack((vt_r, vt_i), dim=-1)
    vp = torch.stack((vp_r, vp_i), dim=-1)
    v_ft_real = torch.stack((vt, vp), dim=2)  # [B, C_ch, 2, Lat, M, 2]

    if M < nfreq:
        pad = torch.zeros(
            (xc.shape[0], xc.shape[1], 2, nlat, nfreq - M, 2),
            device=xc.device,
            dtype=xc.dtype,
        )
        v_ft_real = torch.cat((v_ft_real, pad), dim=-2)
    v_ft = torch.view_as_complex(v_ft_real.contiguous())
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
    vr = case_cfg.get("value_range")

    u, qw = _gauss_legendre_quadrature(Lat)
    DC = _vector_legendre_tables(L, M, u)
    if not inverse:
        v_leg_weights = DC * qw.view(1, 1, 1, Lat)
        if vr is not None:
            lo, hi = float(vr[0]), float(vr[1])
            x = torch.rand((B, C, 2, Lat, Lon), generator=g, dtype=torch.float64) * (hi - lo) + lo
        else:
            x = torch.randn((B, C, 2, Lat, Lon), generator=g, dtype=torch.float64)
        nlon = 0
    else:
        v_leg_weights = DC
        if vr is not None:
            lo, hi = float(vr[0]), float(vr[1])
            x = torch.rand((B, C, 2, L, M, 2), generator=g, dtype=torch.float64) * (hi - lo) + lo
        else:
            x = torch.randn((B, C, 2, L, M, 2), generator=g, dtype=torch.float64)
        # Enforce l=0 zero, m=0 real, and upper triangle l < m zero
        x[:, :, :, 0, :, :] = 0.0
        x[..., 0, 1] = 0.0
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
    Lat, Lon, L, M = 18, 36, 12, 12
    u, qw = _gauss_legendre_quadrature(Lat)
    DC = _vector_legendre_tables(L, M, u)
    w_fwd = DC * qw.view(1, 1, 1, Lat)
    w_inv = DC

    # 1. Pure spheroidal and toroidal basis orthonormality
    a_sph = torch.zeros((1, 1, 2, L, M, 2), dtype=torch.float64)
    a_sph[0, 0, 0, 5, 3, 0] = 1.0  # pure S_{5,3}
    v_sph = vector_spherical_harmonic_transform_oracle(a_sph, w_inv, inverse=True, nlon=Lon)
    rec_sph = vector_spherical_harmonic_transform_oracle(v_sph, w_fwd, inverse=False)
    assert (rec_sph - a_sph).abs().max().item() < 1e-12, "Spheroidal orthonormality failed"

    a_tor = torch.zeros((1, 1, 2, L, M, 2), dtype=torch.float64)
    a_tor[0, 0, 1, 6, 4, 1] = 1.0  # pure i * T_{6,4}
    v_tor = vector_spherical_harmonic_transform_oracle(a_tor, w_inv, inverse=True, nlon=Lon)
    rec_tor = vector_spherical_harmonic_transform_oracle(v_tor, w_fwd, inverse=False)
    assert (rec_tor - a_tor).abs().max().item() < 1e-12, "Toroidal orthonormality failed"

    # 2. General bandlimited roundtrip & spherical vector Parseval theorem
    g = torch.Generator().manual_seed(99)
    a = torch.randn((2, 2, 2, L, M, 2), generator=g, dtype=torch.float64)
    a[:, :, :, 0, :, :] = 0.0
    a[..., 0, 1] = 0.0
    tri = (torch.arange(L)[:, None] >= torch.arange(M)[None, :]).view(1, 1, 1, L, M, 1)
    a = a * tri.to(torch.float64)

    v_grid = vector_spherical_harmonic_transform_oracle(a, w_inv, inverse=True, nlon=Lon)
    a_rec = vector_spherical_harmonic_transform_oracle(v_grid, w_fwd, inverse=False)
    assert (a_rec - a).abs().max().item() < 1e-12, "VSHT(IVSHT(a)) roundtrip failed"
    v_rec = vector_spherical_harmonic_transform_oracle(a_rec, w_inv, inverse=True, nlon=Lon)
    assert (v_rec - v_grid).abs().max().item() < 1e-12, "IVSHT(VSHT(v)) roundtrip failed"

    dphi = 2.0 * math.pi / Lon
    e_space = (v_grid**2 * qw.view(1, 1, 1, Lat, 1) * dphi).sum(dim=(-3, -2, -1))
    m_wt = torch.full((M,), 2.0, dtype=torch.float64)
    m_wt[0] = 1.0
    e_spec = ((a[..., 0] ** 2 + a[..., 1] ** 2) * m_wt.view(1, 1, 1, 1, M)).sum(dim=(-3, -2, -1))
    assert (e_space - e_spec).abs().max().item() < 1e-11, "Vector spherical Parseval failed"

    # 3. Autograd gradcheck (forward & inverse)
    Lat_g, Lon_g, L_g, M_g = 6, 10, 4, 4
    ug, qwg = _gauss_legendre_quadrature(Lat_g)
    DCg = _vector_legendre_tables(L_g, M_g, ug)
    xf = torch.randn((1, 2, 2, Lat_g, Lon_g), dtype=torch.float64, requires_grad=True)
    wf = (DCg * qwg.view(1, 1, 1, Lat_g)).clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda t, lw: vector_spherical_harmonic_transform_oracle(t, lw, inverse=False),
        (xf, wf),
        eps=1e-6,
        atol=1e-6,
    )
    xi = torch.randn((1, 2, 2, L_g, M_g, 2), dtype=torch.float64, requires_grad=True)
    wi = DCg.clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda t, lw: vector_spherical_harmonic_transform_oracle(t, lw, inverse=True, nlon=Lon_g),
        (xi, wi),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M1-L4-04 vector_spherical_harmonic_transform self_test")


if __name__ == "__main__":
    self_test()
