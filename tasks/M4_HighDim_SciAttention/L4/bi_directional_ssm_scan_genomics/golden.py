"""Golden reference for M4-L4-06: bi_directional_ssm_scan_genomics.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`bi_directional_ssm_scan_genomics` /
`bi_directional_ssm_scan_genomics_oracle`) and ASK standalone runner
(`get_inputs` / `golden_forward` / `self_test`).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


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


def _parallel_associative_scan(a: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Hillis-Steele O(log L) parallel prefix scan for h_t = a_t * h_{t-1} + u_t.

    a, u: [B, L, D, N]. Fully differentiable and exact for arbitrary sequence length L.
    """
    L = a.shape[1]
    a_cur = a
    u_cur = u
    step = 1
    while step < L:
        a_prev = a_cur[:, :-step]
        u_prev = u_cur[:, :-step]
        a_next = a_cur[:, step:]
        u_next = u_cur[:, step:]
        new_u = a_next * u_prev + u_next
        new_a = a_next * a_prev
        a_cur = torch.cat((a_cur[:, :step], new_a), dim=1)
        u_cur = torch.cat((u_cur[:, :step], new_u), dim=1)
        step *= 2
    return u_cur


def _unidirectional_ssm(
    x: torch.Tensor,
    dt_raw: torch.Tensor,
    a_log: torch.Tensor,
    b_ssm: torch.Tensor,
    c_ssm: torch.Tensor,
    d_skip: torch.Tensor,
) -> torch.Tensor:
    # x, dt_raw: [B, L, D]; a_log: [D, N]; b_ssm, c_ssm: [B, L, N]; d_skip: [D]
    _, _, D = x.shape
    N = a_log.shape[1]
    dt = F.softplus(dt_raw)  # > 0
    A = -torch.exp(a_log)  # < 0
    a_bar = torch.exp(dt.unsqueeze(-1) * A.view(1, 1, D, N))  # [B, L, D, N] in (0, 1]
    u_bar = (dt * x).unsqueeze(-1) * b_ssm.unsqueeze(2)  # [B, L, D, N]
    h = _parallel_associative_scan(a_bar, u_bar)  # [B, L, D, N]
    y = (h * c_ssm.unsqueeze(2)).sum(dim=-1) + d_skip.view(1, 1, D) * x
    return y


def _core(
    x: torch.Tensor,
    dt_raw: torch.Tensor,
    a_log: torch.Tensor,
    b_ssm: torch.Tensor,
    c_ssm: torch.Tensor,
    d_skip: torch.Tensor,
    z: torch.Tensor,
    rc_equivariant: bool,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    out_dtype = x.dtype
    if compute_dtype is not None:
        acc_dtype = compute_dtype
    elif x.dtype in (torch.float16, torch.bfloat16):
        acc_dtype = torch.float32
    else:
        acc_dtype = x.dtype

    xc = x.to(acc_dtype)
    dtc = dt_raw.to(acc_dtype)
    ac = a_log.to(acc_dtype)
    bc = b_ssm.to(acc_dtype)
    cc = c_ssm.to(acc_dtype)
    dc = d_skip.to(acc_dtype)
    zc = z.to(acc_dtype)

    # Forward strand scan
    y_fwd = _unidirectional_ssm(xc, dtc, ac, bc, cc, dc)

    # Reverse (or Reverse-Complement) strand scan with shared parameters
    if rc_equivariant:
        y_bwd_rc = _unidirectional_ssm(
            xc.flip(1, 2),
            dtc.flip(1, 2),
            ac,
            bc.flip(1),
            cc.flip(1),
            dc,
        )
        y_bwd = y_bwd_rc.flip(1, 2)
    else:
        y_bwd_rev = _unidirectional_ssm(
            xc.flip(1),
            dtc.flip(1),
            ac,
            bc.flip(1),
            cc.flip(1),
            dc,
        )
        y_bwd = y_bwd_rev.flip(1)

    out = F.silu(zc) * (0.5 * (y_fwd + y_bwd))
    return out.to(out_dtype).contiguous()


def bi_directional_ssm_scan_genomics(
    x: torch.Tensor,
    dt_raw: torch.Tensor,
    a_log: torch.Tensor,
    b_ssm: torch.Tensor,
    c_ssm: torch.Tensor,
    d_skip: torch.Tensor,
    z: torch.Tensor,
    rc_equivariant: bool = True,
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(x, dt_raw, a_log, b_ssm, c_ssm, d_skip, z, bool(rc_equivariant), None)


def bi_directional_ssm_scan_genomics_oracle(
    x: torch.Tensor,
    dt_raw: torch.Tensor,
    a_log: torch.Tensor,
    b_ssm: torch.Tensor,
    c_ssm: torch.Tensor,
    d_skip: torch.Tensor,
    z: torch.Tensor,
    rc_equivariant: bool = True,
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(x, dt_raw, a_log, b_ssm, c_ssm, d_skip, z, bool(rc_equivariant), None)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))

    B = int(case_cfg["B"])
    L = int(case_cfg["L"])
    D = int(case_cfg["D"])
    N = int(case_cfg["N"])
    rc_equivariant = bool(case_cfg.get("rc_equivariant", True))
    vr = case_cfg.get("value_range")

    x = _sample_tensor((B, L, D), g, vr, device, dtype)
    # Keep dt_raw and a_log in numerically realistic SSM ranges (avoid exp(+50) overflow on wide vr)
    if vr is not None and vr[0] == 0.0 and vr[1] == 0.0:
        dt_vr = [0.0, 0.0]
        a_vr = [0.0, 0.0]
    else:
        dt_vr = [-2.5, -0.2]
        a_vr = [-1.5, 0.5]
    dt_raw = _sample_tensor((B, L, D), g, dt_vr, device, dtype)
    a_log = _sample_tensor((D, N), g, a_vr, device, dtype)

    bc_scale = 1.0 / math.sqrt(N)
    bc_vr = [vr[0] * bc_scale, vr[1] * bc_scale] if vr is not None else None
    b_ssm = _sample_tensor((B, L, N), g, bc_vr, device, dtype, scale=bc_scale)
    c_ssm = _sample_tensor((B, L, N), g, bc_vr, device, dtype, scale=bc_scale)
    d_skip = _sample_tensor((D,), g, vr, device, dtype, scale=0.5)
    z = _sample_tensor((B, L, D), g, vr, device, dtype)

    return {
        "x": x,
        "dt_raw": dt_raw,
        "a_log": a_log,
        "b_ssm": b_ssm,
        "c_ssm": c_ssm,
        "d_skip": d_skip,
        "z": z,
        "rc_equivariant": rc_equivariant,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(
        inputs["x"],
        inputs["dt_raw"],
        inputs["a_log"],
        inputs["b_ssm"],
        inputs["c_ssm"],
        inputs["d_skip"],
        inputs["z"],
        bool(inputs.get("rc_equivariant", True)),
        compute_dtype,
    )
    return {"out": out}


def self_test() -> None:
    # Odd/prime L=13 tests arbitrary non-power-of-2 parallel scan + RC equivariance
    cfg = {"B": 2, "L": 13, "D": 6, "N": 4, "rc_equivariant": True, "seed": 131}
    inp = get_inputs(cfg, device="cpu", dtype=torch.float64)

    out = bi_directional_ssm_scan_genomics_oracle(
        inp["x"], inp["dt_raw"], inp["a_log"], inp["b_ssm"], inp["c_ssm"], inp["d_skip"], inp["z"], True
    )

    # 1. Exact DNA Reverse-Complement (RC) Equivariance check (Caduceus core symmetry)
    out_rc = bi_directional_ssm_scan_genomics_oracle(
        inp["x"].flip(1, 2),
        inp["dt_raw"].flip(1, 2),
        inp["a_log"],
        inp["b_ssm"].flip(1),
        inp["c_ssm"].flip(1),
        inp["d_skip"],
        inp["z"].flip(1, 2),
        True,
    )
    rc_err = (out_rc - out.flip(1, 2)).abs().max().item()
    assert rc_err < 1e-13, f"RC-equivariance violated: max_err={rc_err}"

    # 2. Exact sequential recurrence cross-check for parallel associative scan
    def _seq_scan(x_, dt_r_, al_, b_, c_, ds_):
        B_, L_, D_ = x_.shape
        N_ = al_.shape[1]
        dt_ = F.softplus(dt_r_)
        A_ = -torch.exp(al_)
        h = torch.zeros((B_, D_, N_), dtype=torch.float64)
        ys = []
        for t in range(L_):
            a_t = torch.exp(dt_[:, t, :, None] * A_[None, :, :])
            u_t = (dt_[:, t, :] * x_[:, t, :])[:, :, None] * b_[:, t, None, :]
            h = a_t * h + u_t
            y_t = (h * c_[:, t, None, :]).sum(dim=-1) + ds_[None, :] * x_[:, t, :]
            ys.append(y_t)
        return torch.stack(ys, dim=1)

    yf_ref = _seq_scan(inp["x"], inp["dt_raw"], inp["a_log"], inp["b_ssm"], inp["c_ssm"], inp["d_skip"])
    yb_ref = _seq_scan(
        inp["x"].flip(1, 2),
        inp["dt_raw"].flip(1, 2),
        inp["a_log"],
        inp["b_ssm"].flip(1),
        inp["c_ssm"].flip(1),
        inp["d_skip"],
    ).flip(1, 2)
    ref = F.silu(inp["z"]) * (0.5 * (yf_ref + yb_ref))
    seq_err = (out - ref).abs().max().item()
    assert seq_err < 1e-13, f"Parallel scan vs sequential mismatch: err={seq_err}"

    # 3. Non-RC bidirectional mode sequence-flip equivariance check
    out_norc = bi_directional_ssm_scan_genomics_oracle(
        inp["x"], inp["dt_raw"], inp["a_log"], inp["b_ssm"], inp["c_ssm"], inp["d_skip"], inp["z"], False
    )
    out_norc_flip = bi_directional_ssm_scan_genomics_oracle(
        inp["x"].flip(1),
        inp["dt_raw"].flip(1),
        inp["a_log"],
        inp["b_ssm"].flip(1),
        inp["c_ssm"].flip(1),
        inp["d_skip"],
        inp["z"].flip(1),
        False,
    )
    assert (out_norc_flip - out_norc.flip(1)).abs().max().item() < 1e-13

    # 4. Gradcheck on compact slice
    xg = inp["x"][:1, :5, :3].clone().requires_grad_(True)
    dtg = inp["dt_raw"][:1, :5, :3].clone().requires_grad_(True)
    ag = inp["a_log"][:3, :2].clone().requires_grad_(True)
    bg = inp["b_ssm"][:1, :5, :2].clone().requires_grad_(True)
    cg = inp["c_ssm"][:1, :5, :2].clone().requires_grad_(True)
    dg = inp["d_skip"][:3].clone().requires_grad_(True)
    zg = inp["z"][:1, :5, :3].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda x_, dt_, a_, b_, c_, d_, z_: bi_directional_ssm_scan_genomics_oracle(
            x_, dt_, a_, b_, c_, d_, z_, True
        ),
        (xg, dtg, ag, bg, cg, dg, zg),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M4-L4-06 bi_directional_ssm_scan_genomics self_test")


if __name__ == "__main__":
    self_test()
