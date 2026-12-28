"""Golden reference for M4-L4-07: spherical_neighborhood_attention_s2.

Source-grounded v1.1 extraction from NVIDIA/torch-harmonics
(`torch_harmonics/attention/neighborhood_attention.py` :: `NeighborhoodAttentionS2`,
`torch_harmonics/attention/kernels_torch/attention_regular_torch.py` ::
`_neighborhood_s2_attention_regular_fwd_torch`,
`torch_harmonics/neighborhood.py` :: `precompute_neighborhood_arcs_s2`,
`torch_harmonics/quadrature.py` :: `clenshaw_curtiss_weights`).
Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
"""

from __future__ import annotations

import math
from typing import Any

import torch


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


def _clenshaw_curtiss_colats_weights(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Waldvogel (2006) FFT Clenshaw-Curtis colatitudes and weights (torch_harmonics/quadrature.py)."""
    assert n >= 2, f"nlat must be >= 2, got {n}"
    tcc = torch.cos(torch.linspace(math.pi, 0.0, n, dtype=torch.float64))
    if n == 2:
        wcc = torch.tensor([1.0, 1.0], dtype=torch.float64)
    else:
        n1 = n - 1
        n_odd = torch.arange(1, n1, 2, dtype=torch.float64)
        l_len = n_odd.numel()
        m_len = n1 - l_len
        v = torch.cat(
            (2.0 / n_odd / (n_odd - 2.0), 1.0 / n_odd[-1:], torch.zeros(m_len, dtype=torch.float64))
        )
        v = 0.0 - v[:-1] - torch.flip(v[1:], dims=(0,))
        g0 = -torch.ones(n1, dtype=torch.float64)
        g0[l_len] = g0[l_len] + n1
        g0[m_len] = g0[m_len] + n1
        g = g0 / (n1 * n1 - 1 + (n1 % 2))
        wcc = torch.fft.ifft(v + g).real
        wcc = torch.cat((wcc, wcc[:1]))
    colats = torch.flip(torch.arccos(tcc), dims=(0,)).clone()
    weights = torch.flip(wcc, dims=(0,)).clone()
    return colats, weights


def _precompute_geodesic_csr_s2(
    nlat_in: int,
    nlon_in: int,
    nlat_out: int,
    theta_cutoff: float,
    theta_eps: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact folded-longitude geodesic disk CSR stencil (torch_harmonics/neighborhood.py)."""
    colats_in, w_colat_in = _clenshaw_curtiss_colats_weights(nlat_in)
    colats_out, _ = _clenshaw_curtiss_colats_weights(nlat_out)
    ring_weights = w_colat_in * (2.0 * math.pi / nlon_in)

    radius = min((1.0 + theta_eps) * theta_cutoff, math.pi)
    cos_radius = math.cos(radius)
    sin_in, cos_in = torch.sin(colats_in), torch.cos(colats_in)
    sin_out, cos_out = torch.sin(colats_out), torch.cos(colats_out)

    cols_list: list[torch.Tensor] = []
    row_off_list: list[int] = [0]
    scale_lon = nlon_in / (2.0 * math.pi)

    for ho in range(nlat_out):
        th_o = float(colats_out[ho].item())
        s_o = float(sin_out[ho].item())
        c_o = float(cos_out[ho].item())
        first_ring = int(torch.searchsorted(colats_in, torch.tensor(th_o - radius, dtype=torch.float64), right=False).item())
        last_ring = int(torch.searchsorted(colats_in, torch.tensor(th_o + radius, dtype=torch.float64), right=True).item())

        ho_cols: list[torch.Tensor] = []
        for hi in range(first_ring, last_ring):
            denom = s_o * float(sin_in[hi].item())
            if abs(denom) < 1e-14:
                cos_hw = -1.0
            else:
                cos_hw = (cos_radius - c_o * float(cos_in[hi].item())) / denom
            if cos_hw <= -1.0 + 1e-12:
                start, length = 0, nlon_in
            else:
                hw = math.acos(max(-1.0, min(1.0, cos_hw)))
                j_lo = math.ceil(scale_lon * (-hw))
                j_hi = math.floor(scale_lon * hw)
                length = min(max(j_hi - j_lo + 1, 0), nlon_in)
                start = j_lo % nlon_in
            if length > 0:
                offs = (start + torch.arange(length, dtype=torch.int64)) % nlon_in
                ho_cols.append(hi * nlon_in + offs)
        if ho_cols:
            c_ho = torch.cat(ho_cols).sort().values
            cols_list.append(c_ho)
            row_off_list.append(row_off_list[-1] + c_ho.numel())
        else:
            row_off_list.append(row_off_list[-1])

    col_idx = torch.cat(cols_list) if cols_list else torch.empty(0, dtype=torch.int64)
    row_off = torch.tensor(row_off_list, dtype=torch.int64)
    return ring_weights, col_idx, row_off


def _core(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    ring_weights: torch.Tensor,
    col_idx: torch.Tensor,
    row_off: torch.Tensor,
    scale: float,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    out_dtype = q.dtype
    if compute_dtype is not None:
        acc_dtype = compute_dtype
    elif q.dtype in (torch.float16, torch.bfloat16):
        acc_dtype = torch.float32
    else:
        acc_dtype = q.dtype

    qc = q.to(acc_dtype)
    kc = k.to(acc_dtype)
    vc = v.to(acc_dtype)
    rw = ring_weights.to(acc_dtype)
    c_idx = col_idx.to(torch.long)
    r_off = row_off.to(torch.long)

    B, H, Lat_out, Lon_out, D_k = qc.shape
    B_k, H_k, Lat_in, Lon_in, D_k2 = kc.shape
    B_v, H_v, Lat_v, Lon_v, D_v = vc.shape
    assert (B, H, D_k) == (B_k, H_k, D_k2), "q/k shape mismatch"
    assert (B, H, Lat_in, Lon_in) == (B_v, H_v, Lat_v, Lon_v), "k/v shape mismatch"
    assert Lon_in % Lon_out == 0, f"Lon_in ({Lon_in}) must be an integer multiple of Lon_out ({Lon_out})"
    assert rw.shape == (Lat_in,) and r_off.shape == (Lat_out + 1,)

    pscale = Lon_in // Lon_out
    eff_scale = (D_k ** -0.5) if float(scale) <= 0.0 else float(scale)
    q_scaled = qc * eff_scale

    device = qc.device
    k_flat = kc.reshape(B, H, Lat_in * Lon_in, D_k)
    v_flat = vc.reshape(B, H, Lat_in * Lon_in, D_v)
    wo_idx = torch.arange(Lon_out, device=device, dtype=torch.long)
    r_off_cpu = r_off.tolist()

    rings_out: list[torch.Tensor] = []
    for ho in range(Lat_out):
        z0 = r_off_cpu[ho]
        z1 = r_off_cpu[ho + 1]
        if z1 <= z0:
            rings_out.append(torch.zeros((B, H, Lon_out, D_v), device=device, dtype=acc_dtype))
            continue

        cols = c_idx[z0:z1]  # [K_ho]
        hi = torch.div(cols, Lon_in, rounding_mode="floor")
        wi_ref = torch.remainder(cols, Lon_in)
        K_ho = cols.numel()

        # Circular longitude wrap for all output longitudes wo in parallel
        wip = torch.remainder(wi_ref[:, None] + pscale * wo_idx[None, :], Lon_in)  # [K_ho, Lon_out]
        flat_idx = (hi[:, None] * Lon_in + wip).reshape(-1)  # [K_ho * Lon_out]

        k_nb = k_flat[:, :, flat_idx, :].reshape(B, H, K_ho, Lon_out, D_k)
        v_nb = v_flat[:, :, flat_idx, :].reshape(B, H, K_ho, Lon_out, D_v)

        scores = torch.einsum("bhwd,bhkwd->bhwk", q_scaled[:, :, ho, :, :], k_nb)  # [B, H, Lon_out, K_ho]
        s_max = scores.max(dim=-1, keepdim=True).values
        alpha = torch.exp(scores - s_max) * rw[hi].view(1, 1, 1, K_ho)
        alpha_sum = alpha.sum(dim=-1, keepdim=True)
        inv_sum = torch.where(alpha_sum != 0.0, 1.0 / alpha_sum, torch.zeros_like(alpha_sum))
        weights = alpha * inv_sum

        ring_y = torch.einsum("bhwk,bhkwd->bhwd", weights, v_nb)  # [B, H, Lon_out, D_v]
        rings_out.append(ring_y)

    out = torch.stack(rings_out, dim=2)  # [B, H, Lat_out, Lon_out, D_v]
    return out.to(out_dtype).contiguous()


def spherical_neighborhood_attention_s2(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    ring_weights: torch.Tensor,
    col_idx: torch.Tensor,
    row_off: torch.Tensor,
    scale: float = 0.0,
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(q, k, v, ring_weights, col_idx, row_off, float(scale), None)


def spherical_neighborhood_attention_s2_oracle(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    ring_weights: torch.Tensor,
    col_idx: torch.Tensor,
    row_off: torch.Tensor,
    scale: float = 0.0,
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(q, k, v, ring_weights, col_idx, row_off, float(scale), None)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))

    B = int(case_cfg["B"])
    H = int(case_cfg["H"])
    Lat_in = int(case_cfg["Lat_in"])
    Lon_in = int(case_cfg["Lon_in"])
    Lat_out = int(case_cfg.get("Lat_out", Lat_in))
    Lon_out = int(case_cfg.get("Lon_out", Lon_in))
    D_k = int(case_cfg["D_k"])
    D_v = int(case_cfg.get("D_v", D_k))
    cutoff_scale = float(case_cfg.get("cutoff_scale", 1.5))
    scale = float(case_cfg.get("scale", 0.0))

    coarser_lat = min(Lat_in, Lat_out)
    theta_cutoff = cutoff_scale * math.pi / max(coarser_lat - 1, 1)
    ring_weights, col_idx, row_off = _precompute_geodesic_csr_s2(Lat_in, Lon_in, Lat_out, theta_cutoff)

    vr = case_cfg.get("value_range")
    q = _sample_tensor((B, H, Lat_out, Lon_out, D_k), g, vr, device, dtype, scale=1.0)
    k = _sample_tensor((B, H, Lat_in, Lon_in, D_k), g, vr, device, dtype, scale=1.0)
    v = _sample_tensor((B, H, Lat_in, Lon_in, D_v), g, vr, device, dtype, scale=1.0)

    return {
        "q": q,
        "k": k,
        "v": v,
        "ring_weights": ring_weights.to(device=device, dtype=dtype),
        "col_idx": col_idx.to(device=device, dtype=torch.int64),
        "row_off": row_off.to(device=device, dtype=torch.int64),
        "scale": scale,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(
        inputs["q"],
        inputs["k"],
        inputs["v"],
        inputs["ring_weights"],
        inputs["col_idx"],
        inputs["row_off"],
        float(inputs.get("scale", 0.0)),
        compute_dtype,
    )
    return {"out": out}


def self_test() -> None:
    # 1. Longitudinal rotation (circular shift) equivariance on S^2
    cfg = {
        "B": 2, "H": 2, "Lat_in": 10, "Lon_in": 20, "Lat_out": 10, "Lon_out": 20,
        "D_k": 6, "D_v": 8, "cutoff_scale": 1.6, "seed": 41,
    }
    inp = get_inputs(cfg, dtype=torch.float64)
    out = spherical_neighborhood_attention_s2_oracle(
        inp["q"], inp["k"], inp["v"], inp["ring_weights"], inp["col_idx"], inp["row_off"], 0.0
    )
    shift = 7
    out_rot = spherical_neighborhood_attention_s2_oracle(
        torch.roll(inp["q"], shifts=shift, dims=3),
        torch.roll(inp["k"], shifts=shift, dims=3),
        torch.roll(inp["v"], shifts=shift, dims=3),
        inp["ring_weights"], inp["col_idx"], inp["row_off"], 0.0,
    )
    rot_err = (torch.roll(out, shifts=shift, dims=3) - out_rot).abs().max().item()
    assert rot_err < 1e-13, f"Longitudinal rotation equivariance failed: err={rot_err}"

    # 2. Constant spherical value field preservation (quadrature weights sum to 1 after normalization)
    c_val = torch.linspace(-1.0, 2.0, 8, dtype=torch.float64).view(1, 1, 1, 1, 8)
    v_const = c_val.expand_as(inp["v"]).clone()
    out_const = spherical_neighborhood_attention_s2_oracle(
        inp["q"], inp["k"], v_const, inp["ring_weights"], inp["col_idx"], inp["row_off"], 0.0
    )
    assert (out_const - v_const).abs().max().item() < 1e-13, "Constant field not preserved"

    # 3. Autograd gradcheck on q, k, v, ring_weights (including downsampling Lon_in = 2*Lon_out)
    cfg_ds = {
        "B": 1, "H": 1, "Lat_in": 6, "Lon_in": 12, "Lat_out": 4, "Lon_out": 6,
        "D_k": 4, "D_v": 4, "cutoff_scale": 1.5, "seed": 53,
    }
    inp_ds = get_inputs(cfg_ds, dtype=torch.float64)
    qg = inp_ds["q"].clone().requires_grad_(True)
    kg = inp_ds["k"].clone().requires_grad_(True)
    vg = inp_ds["v"].clone().requires_grad_(True)
    rwg = inp_ds["ring_weights"].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda q_, k_, v_, rw_: spherical_neighborhood_attention_s2_oracle(
            q_, k_, v_, rw_, inp_ds["col_idx"], inp_ds["row_off"], 0.0
        ),
        (qg, kg, vg, rwg),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M4-L4-07 spherical_neighborhood_attention_s2 self_test")


if __name__ == "__main__":
    self_test()
