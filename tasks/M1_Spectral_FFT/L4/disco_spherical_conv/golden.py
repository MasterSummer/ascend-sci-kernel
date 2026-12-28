"""Golden reference for M1-L4-05: disco_spherical_conv.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Implements Discrete-Continuous Localized Spherical Convolution (DISCO, Ocampo et al. ICLR 2023 /
NVIDIA torch-harmonics) using chunked vectorized CSR spherical contraction + real GEMM channel mixing.
"""

from __future__ import annotations

import math
from typing import Any

import torch


def _build_spherical_disco_csr(
    lat_in: int,
    lon_in: int,
    lat_out: int,
    K: int,
    cutoff_rad: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build physically realistic geodesic compact-support CSR basis kernels on S^2."""
    # Equiangular interior colatitudes in (0, pi)
    theta_in = torch.linspace(math.pi / (2.0 * lat_in), math.pi * (1.0 - 1.0 / (2.0 * lat_in)), lat_in, dtype=torch.float64)
    theta_out = torch.linspace(math.pi / (2.0 * lat_out), math.pi * (1.0 - 1.0 / (2.0 * lat_out)), lat_out, dtype=torch.float64)
    dphi_in = 2.0 * math.pi / lon_in
    dtheta_in = math.pi / lat_in
    phi_in = torch.arange(lon_in, dtype=torch.float64) * dphi_in
    # Spherical area element sin(theta) dtheta dphi
    area_in = torch.sin(theta_in) * dtheta_in * dphi_in

    # Precompute per-latitude sparse support without materializing [Lat_out, Lat_in, Lon_in]
    # Since geodesic distance gamma >= |theta_out[p] - theta_in[q]|, filter candidate q bands first.
    cos_tq_all = torch.cos(theta_in)
    sin_tq_all = torch.sin(theta_in)
    cos_phi = torch.cos(phi_in)[None, :]  # [1, Lon_in]
    sin_phi = torch.sin(phi_in)[None, :]  # [1, Lon_in]

    per_p_data: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for p in range(lat_out):
        tp = theta_out[p]
        cos_tp = torch.cos(tp)
        sin_tp = torch.sin(tp)
        cand_q = torch.nonzero(torch.abs(theta_in - tp) < cutoff_rad, as_tuple=False).squeeze(-1)
        if cand_q.numel() == 0:
            cand_q = torch.argmin(torch.abs(theta_in - tp)).unsqueeze(0)

        cos_tq = cos_tq_all[cand_q][:, None]  # [M, 1]
        sin_tq = sin_tq_all[cand_q][:, None]  # [M, 1]
        cos_g = torch.clamp(cos_tp * cos_tq + sin_tp * sin_tq * cos_phi, -1.0, 1.0)
        gamma_p = torch.acos(cos_g)  # [M, Lon_in]

        sup_p = gamma_p < cutoff_rad
        if not sup_p.any():
            min_idx = int(torch.argmin(gamma_p).item())
            sup_p[min_idx // lon_in, min_idx % lon_in] = True

        nz = torch.nonzero(sup_p, as_tuple=False)
        loc_q = nz[:, 0]
        d_idx = nz[:, 1]
        q_idx = cand_q[loc_q]
        g_loc = gamma_p[loc_q, d_idx]

        # Local azimuth beta around kernel center at sparse support points only
        s_tq = sin_tq_all[q_idx]
        c_tq = cos_tq_all[q_idx]
        s_ph = sin_phi[0, d_idx]
        c_ph = cos_phi[0, d_idx]
        b_loc = torch.atan2(s_tq * s_ph, sin_tp * c_tq - cos_tp * s_tq * c_ph)
        per_p_data.append((q_idx, d_idx, g_loc, b_loc))

    row_ptr = [0]
    col_lat_list: list[torch.Tensor] = []
    col_dlon_list: list[torch.Tensor] = []
    vals_list: list[torch.Tensor] = []

    # Basis functions: k=0 isotropic hat; k>=1 radial/angular harmonic-modulated localized hats
    for k in range(K):
        for p in range(lat_out):
            q_idx, d_idx, g_loc, b_loc = per_p_data[p]
            env = torch.clamp(1.0 - g_loc / max(cutoff_rad, 1e-6), min=0.0)
            if k == 0:
                raw = env * area_in[q_idx]
                s = raw.sum()
                v = raw / s if s > 0 else torch.full_like(raw, 1.0 / raw.numel())
            else:
                freq_r = (k + 1) // 2
                if k % 2 == 1:
                    mod = torch.cos(freq_r * b_loc)
                else:
                    mod = torch.sin(freq_r * b_loc)
                raw = env * mod * area_in[q_idx]
                denom = (env * area_in[q_idx]).sum().clamp(min=1e-12)
                v = raw / denom
            col_lat_list.append(q_idx)
            col_dlon_list.append(d_idx)
            vals_list.append(v)
            row_ptr.append(row_ptr[-1] + int(q_idx.numel()))

    return (
        torch.tensor(row_ptr, dtype=torch.int64),
        torch.cat(col_lat_list, dim=0).to(torch.int64),
        torch.cat(col_dlon_list, dim=0).to(torch.int64),
        torch.cat(vals_list, dim=0).to(torch.float64),
    )


def _core(
    x: torch.Tensor,
    weight: torch.Tensor,
    psi_row_ptr: torch.Tensor,
    psi_col_lat: torch.Tensor,
    psi_col_dlon: torch.Tensor,
    psi_vals: torch.Tensor,
    lat_out: int,
    lon_out: int,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    out_dtype = x.dtype
    if compute_dtype is not None:
        xc = x.to(compute_dtype)
        wc = weight.to(compute_dtype)
        vc = psi_vals.to(compute_dtype)
    else:
        xc = x
        wc = weight.to(xc.dtype)
        vc = psi_vals.to(xc.dtype)

    B, C_in, Lat_in, Lon_in = xc.shape
    C_out, C_in_w, K = wc.shape
    assert C_in == C_in_w, f"C_in mismatch: {C_in} vs {C_in_w}"

    num_rows = int(psi_row_ptr.shape[0]) - 1
    assert num_rows % K == 0, f"CSR rows {num_rows} not divisible by K={K}"
    nlat_out = lat_out if lat_out > 0 else (num_rows // K)
    nlon_out = lon_out if lon_out > 0 else Lon_in
    assert nlat_out * K == num_rows, f"lat_out*K={nlat_out * K} != CSR rows {num_rows}"
    assert Lon_in % nlon_out == 0, f"Lon_in={Lon_in} must be divisible by lon_out={nlon_out}"
    lon_stride = Lon_in // nlon_out

    # Map each CSR nonzero to its row r = k * nlat_out + p
    row_counts = psi_row_ptr[1:] - psi_row_ptr[:-1]
    row_ids = torch.repeat_interleave(
        torch.arange(num_rows, device=xc.device, dtype=torch.int64),
        row_counts.to(xc.device),
    )
    nnz = int(psi_vals.shape[0])
    m_base = (torch.arange(nlon_out, device=xc.device, dtype=torch.int64) * lon_stride).unsqueeze(0)  # [1, Lon_out]

    # Chunked vectorized CSR contraction -> y_flat [B, C_in, num_rows, Lon_out]
    y_flat = torch.zeros((B, C_in, num_rows, nlon_out), device=xc.device, dtype=xc.dtype)
    # Choose chunk size so [B, C_in, chunk, Lon_out] stays memory-light (~16M elems max)
    denom = max(1, B * C_in * nlon_out)
    chunk_sz = max(1, min(nnz, 4_000_000 // denom))

    col_lat_dev = psi_col_lat.to(xc.device)
    col_dlon_dev = psi_col_dlon.to(xc.device)

    for start in range(0, nnz, chunk_sz):
        end = min(nnz, start + chunk_sz)
        q_c = col_lat_dev[start:end]  # [E]
        d_c = col_dlon_dev[start:end]  # [E]
        r_c = row_ids[start:end]  # [E]
        v_c = vc[start:end]  # [E]

        lon_idx = (m_base + d_c.unsqueeze(1)) % Lon_in  # [E, Lon_out]
        # Gather x[:, :, q_c, lon_idx] via flattened spatial index q * Lon_in + lon_idx
        flat_idx = (q_c.unsqueeze(1) * Lon_in + lon_idx).reshape(-1)  # [E * Lon_out]
        gathered = xc.reshape(B, C_in, Lat_in * Lon_in).index_select(-1, flat_idx)
        gathered = gathered.view(B, C_in, end - start, nlon_out) * v_c.view(1, 1, -1, 1)
        y_flat.index_add_(2, r_c, gathered)

    y = y_flat.view(B, C_in, K, nlat_out, nlon_out)
    # Channel-basis linear mixing (pure real GEMM)
    out = torch.einsum("bikpm,oik->bopm", y, wc)
    return out.to(out_dtype).contiguous()


def disco_spherical_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    psi_row_ptr: torch.Tensor,
    psi_col_lat: torch.Tensor,
    psi_col_dlon: torch.Tensor,
    psi_vals: torch.Tensor,
    lat_out: int = 0,
    lon_out: int = 0,
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(x, weight, psi_row_ptr, psi_col_lat, psi_col_dlon, psi_vals, lat_out, lon_out, None)


def disco_spherical_conv_oracle(
    x: torch.Tensor,
    weight: torch.Tensor,
    psi_row_ptr: torch.Tensor,
    psi_col_lat: torch.Tensor,
    psi_col_dlon: torch.Tensor,
    psi_vals: torch.Tensor,
    lat_out: int = 0,
    lon_out: int = 0,
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(x, weight, psi_row_ptr, psi_col_lat, psi_col_dlon, psi_vals, lat_out, lon_out, None)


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
    Lat_in = int(case_cfg["Lat_in"])
    Lon_in = int(case_cfg["Lon_in"])
    lat_out = int(case_cfg.get("lat_out", Lat_in))
    lon_out = int(case_cfg.get("lon_out", Lon_in))
    K = int(case_cfg.get("K", 5))
    cutoff_deg = float(case_cfg.get("cutoff_deg", max(180.0 / Lat_in * 1.8, 3.0)))
    vr = case_cfg.get("value_range")

    row_ptr, col_lat, col_dlon, vals = _build_spherical_disco_csr(
        Lat_in, Lon_in, lat_out, K, math.radians(cutoff_deg)
    )
    scale = 1.0 / math.sqrt(C_in * K)
    if vr is not None:
        lo, hi = float(vr[0]), float(vr[1])
        x = torch.rand((B, C_in, Lat_in, Lon_in), generator=g, dtype=torch.float64) * (hi - lo) + lo
        w = torch.rand((C_out, C_in, K), generator=g, dtype=torch.float64) * ((hi - lo) * scale) + (lo * scale)
    else:
        x = torch.randn((B, C_in, Lat_in, Lon_in), generator=g, dtype=torch.float64)
        w = torch.randn((C_out, C_in, K), generator=g, dtype=torch.float64) * scale

    return {
        "x": x.to(device=device, dtype=dtype).contiguous(),
        "weight": w.to(device=device, dtype=dtype).contiguous(),
        "psi_row_ptr": row_ptr.to(device=device).contiguous(),
        "psi_col_lat": col_lat.to(device=device).contiguous(),
        "psi_col_dlon": col_dlon.to(device=device).contiguous(),
        "psi_vals": vals.to(device=device, dtype=dtype).contiguous(),
        "lat_out": lat_out,
        "lon_out": lon_out,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(
        inputs["x"],
        inputs["weight"],
        inputs["psi_row_ptr"],
        inputs["psi_col_lat"],
        inputs["psi_col_dlon"],
        inputs["psi_vals"],
        int(inputs.get("lat_out", 0)),
        int(inputs.get("lon_out", 0)),
        compute_dtype,
    )
    return {"out": out}


def self_test() -> None:
    cfg = {
        "B": 2,
        "C_in": 3,
        "C_out": 4,
        "Lat_in": 10,
        "Lon_in": 20,
        "lat_out": 10,
        "lon_out": 20,
        "K": 5,
        "cutoff_deg": 35.0,
        "seed": 31,
    }
    inp = get_inputs(cfg, dtype=torch.float64)
    out = disco_spherical_conv_oracle(
        inp["x"], inp["weight"], inp["psi_row_ptr"], inp["psi_col_lat"], inp["psi_col_dlon"], inp["psi_vals"],
        lat_out=inp["lat_out"], lon_out=inp["lon_out"],
    )

    # 1. Exact SO(2) longitudinal rotation equivariance
    for shift in (1, 5, -7):
        x_rot = torch.roll(inp["x"], shifts=shift, dims=-1)
        out_rot = disco_spherical_conv_oracle(
            x_rot, inp["weight"], inp["psi_row_ptr"], inp["psi_col_lat"], inp["psi_col_dlon"], inp["psi_vals"],
            lat_out=inp["lat_out"], lon_out=inp["lon_out"],
        )
        expected_rot = torch.roll(out, shifts=shift, dims=-1)
        assert (out_rot - expected_rot).abs().max().item() < 1e-13, f"SO(2) equivariance failed for shift={shift}"

    # 2. Constant-field preservation via partition-of-unity k=0 isotropic basis
    w_id = torch.zeros((3, 3, 5), dtype=torch.float64)
    w_id[:, :, 0] = torch.eye(3, dtype=torch.float64)
    x_const = torch.full((2, 3, 10, 20), 2.75, dtype=torch.float64)
    out_const = disco_spherical_conv_oracle(
        x_const, w_id, inp["psi_row_ptr"], inp["psi_col_lat"], inp["psi_col_dlon"], inp["psi_vals"],
        lat_out=10, lon_out=20,
    )
    assert (out_const - x_const).abs().max().item() < 1e-12, "Constant field preservation failed"

    # 3. Cross-check against explicit naive scalar-loop reference (with lon downsampling stride=2)
    cfg_ds = {
        "B": 1, "C_in": 2, "C_out": 2, "Lat_in": 6, "Lon_in": 8, "lat_out": 4, "lon_out": 4,
        "K": 3, "cutoff_deg": 50.0, "seed": 7,
    }
    inp_ds = get_inputs(cfg_ds, dtype=torch.float64)
    out_ds = disco_spherical_conv_oracle(
        inp_ds["x"], inp_ds["weight"], inp_ds["psi_row_ptr"], inp_ds["psi_col_lat"],
        inp_ds["psi_col_dlon"], inp_ds["psi_vals"], lat_out=4, lon_out=4,
    )
    ref_ds = torch.zeros_like(out_ds)
    rp = inp_ds["psi_row_ptr"].tolist()
    cl = inp_ds["psi_col_lat"].tolist()
    cd = inp_ds["psi_col_dlon"].tolist()
    pv = inp_ds["psi_vals"]
    for k in range(3):
        for p in range(4):
            r = k * 4 + p
            for e in range(rp[r], rp[r + 1]):
                for m in range(4):
                    lon_in_idx = (2 * m + cd[e]) % 8
                    for o in range(2):
                        for i in range(2):
                            ref_ds[0, o, p, m] += inp_ds["weight"][o, i, k] * pv[e] * inp_ds["x"][0, i, cl[e], lon_in_idx]
    assert (out_ds - ref_ds).abs().max().item() < 1e-13, "Naive reference mismatch"

    # 4. Autograd gradcheck
    xg = inp_ds["x"].clone().requires_grad_(True)
    wg = inp_ds["weight"].clone().requires_grad_(True)
    vg = inp_ds["psi_vals"].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda a, b, c: disco_spherical_conv_oracle(
            a, b, inp_ds["psi_row_ptr"], inp_ds["psi_col_lat"], inp_ds["psi_col_dlon"], c, lat_out=4, lon_out=4
        ),
        (xg, wg, vg),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M1-L4-05 disco_spherical_conv self_test")


if __name__ == "__main__":
    self_test()
