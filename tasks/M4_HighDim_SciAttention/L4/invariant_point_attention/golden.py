"""Golden reference for M4-L4-03: invariant_point_attention.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`invariant_point_attention` /
`invariant_point_attention_oracle`) and ASK standalone runner
(`get_inputs` / `golden_forward` / `self_test`).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


def _sample_so3(shape: tuple[int, ...], g: torch.Generator) -> torch.Tensor:
    A = torch.randn(shape + (3, 3), generator=g, dtype=torch.float64)
    Q, R = torch.linalg.qr(A)
    diag = torch.diagonal(R, dim1=-2, dim2=-1)
    signs = torch.where(diag >= 0, torch.ones_like(diag), -torch.ones_like(diag))
    Q = Q * signs.unsqueeze(-2)
    det = torch.det(Q)
    flip = det < 0
    if flip.any():
        Q = Q.clone()
        Q[flip, :, 0] = -Q[flip, :, 0]
    return Q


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


def _core(
    q_scalar: torch.Tensor,
    k_scalar: torch.Tensor,
    v_scalar: torch.Tensor,
    q_pts: torch.Tensor,
    k_pts: torch.Tensor,
    v_pts: torch.Tensor,
    pair_bias: torch.Tensor,
    pair_repr: torch.Tensor,
    rot: torch.Tensor,
    trans: torch.Tensor,
    head_weights: torch.Tensor,
    mask: torch.Tensor,
    eps: float,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    out_dtype = q_scalar.dtype
    if compute_dtype is not None:
        acc_dtype = compute_dtype
    elif q_scalar.dtype in (torch.float16, torch.bfloat16):
        acc_dtype = torch.float32
    else:
        acc_dtype = q_scalar.dtype

    qs = q_scalar.to(acc_dtype)
    ks = k_scalar.to(acc_dtype)
    vs = v_scalar.to(acc_dtype)
    qp = q_pts.to(acc_dtype)
    kp = k_pts.to(acc_dtype)
    vp = v_pts.to(acc_dtype)
    pb = pair_bias.to(acc_dtype)
    pr = pair_repr.to(acc_dtype)
    R = rot.to(acc_dtype)
    t = trans.to(acc_dtype)
    hw = head_weights.to(acc_dtype)
    mc = mask.to(acc_dtype)

    B, N, H, D_s = qs.shape
    P_q = qp.shape[3]
    P_v = vp.shape[3]
    C_z = pr.shape[-1]

    w_L = math.sqrt(1.0 / 3.0)
    w_C = math.sqrt(2.0 / (9.0 * P_q))
    gamma = F.softplus(hw)  # [H]

    # 1. Transform local 3D points to global frame: R_i @ p + t_i
    t_exp = t.view(B, N, 1, 1, 3)
    q_glob = torch.einsum("biuv,bihpv->bihpu", R, qp) + t_exp  # [B, N, H, P_q, 3]
    k_glob = torch.einsum("bjuv,bjhpv->bjhpu", R, kp) + t_exp  # [B, N, H, P_q, 3]
    v_glob = torch.einsum("bjuv,bjhpv->bjhpu", R, vp) + t_exp  # [B, N, H, P_v, 3]

    # 2. Three-branch attention logits: [B, H, N, N]
    a_scalar = torch.matmul(qs.permute(0, 2, 1, 3), ks.permute(0, 2, 3, 1)) * (1.0 / math.sqrt(D_s))
    a_pair = pb.permute(0, 3, 1, 2)  # [B, H, N, N]

    # Direct subtraction q_glob - k_glob preserves exact translation invariance under large global shifts
    # Chunk over i to bound peak memory on larger N
    chunk = max(1, min(N, 64))
    pt_dist_chunks = []
    for i0 in range(0, N, chunk):
        i1 = min(N, i0 + chunk)
        diff = q_glob[:, i0:i1].unsqueeze(2) - k_glob.unsqueeze(1)  # [B, ci, N, H, P_q, 3]
        sq = (diff * diff).sum(dim=(-1, -2)).permute(0, 3, 1, 2)  # [B, H, ci, N]
        pt_dist_chunks.append(sq)
    pt_dist_sq = torch.cat(pt_dist_chunks, dim=2)  # [B, H, N, N]

    a_point = -0.5 * w_C * gamma.view(1, H, 1, 1) * pt_dist_sq
    logits = w_L * (a_scalar + a_pair + a_point)

    # 3. Safe masked softmax
    key_valid = (mc >= 0.5).view(B, 1, 1, N)
    has_valid = key_valid.any(dim=-1, keepdim=True)  # [B, 1, 1, 1]
    zeros = torch.zeros_like(logits)
    neg_inf = torch.full_like(logits, float("-inf"))
    safe_logits = torch.where(key_valid, logits, torch.where(has_valid, neg_inf, zeros))
    attn = torch.softmax(safe_logits, dim=-1)
    attn = torch.where(has_valid & key_valid, attn, zeros)  # [B, H, N, N]

    # 4. Three-branch aggregation
    # Pair branch: [B, N, H, C_z]
    o_pair = torch.einsum("bhij,bijc->bihc", attn, pr).reshape(B, N, H * C_z)

    # Scalar branch: [B, N, H, D_s]
    o_scalar = torch.matmul(attn, vs.permute(0, 2, 1, 3)).permute(0, 2, 1, 3).reshape(B, N, H * D_s)

    # Point branch: aggregate in global frame, then inverse-transform into residue i local frame
    v_glob_flat = v_glob.permute(0, 2, 1, 3, 4).reshape(B, H, N, P_v * 3)
    o_pts_glob = torch.matmul(attn, v_glob_flat).view(B, H, N, P_v, 3).permute(0, 2, 1, 3, 4)
    o_pts_shifted = o_pts_glob - t_exp
    o_pts_local = torch.einsum("biuv,bihpu->bihpv", R, o_pts_shifted)  # [B, N, H, P_v, 3]
    o_pts_norm = torch.sqrt((o_pts_local * o_pts_local).sum(dim=-1) + float(eps))  # [B, N, H, P_v]

    out = torch.cat(
        (o_pair, o_scalar, o_pts_local.reshape(B, N, H * P_v * 3), o_pts_norm.reshape(B, N, H * P_v)),
        dim=-1,
    )
    valid_q = ((mc >= 0.5) & has_valid.view(B, 1)).to(acc_dtype).unsqueeze(-1)
    out = out * valid_q
    return out.to(out_dtype).contiguous()


def invariant_point_attention(
    q_scalar: torch.Tensor,
    k_scalar: torch.Tensor,
    v_scalar: torch.Tensor,
    q_pts: torch.Tensor,
    k_pts: torch.Tensor,
    v_pts: torch.Tensor,
    pair_bias: torch.Tensor,
    pair_repr: torch.Tensor,
    rot: torch.Tensor,
    trans: torch.Tensor,
    head_weights: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(
        q_scalar,
        k_scalar,
        v_scalar,
        q_pts,
        k_pts,
        v_pts,
        pair_bias,
        pair_repr,
        rot,
        trans,
        head_weights,
        mask,
        float(eps),
        None,
    )


def invariant_point_attention_oracle(
    q_scalar: torch.Tensor,
    k_scalar: torch.Tensor,
    v_scalar: torch.Tensor,
    q_pts: torch.Tensor,
    k_pts: torch.Tensor,
    v_pts: torch.Tensor,
    pair_bias: torch.Tensor,
    pair_repr: torch.Tensor,
    rot: torch.Tensor,
    trans: torch.Tensor,
    head_weights: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(
        q_scalar,
        k_scalar,
        v_scalar,
        q_pts,
        k_pts,
        v_pts,
        pair_bias,
        pair_repr,
        rot,
        trans,
        head_weights,
        mask,
        float(eps),
        None,
    )


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))

    B = int(case_cfg["B"])
    N = int(case_cfg["N"])
    H = int(case_cfg["H"])
    D_s = int(case_cfg["D_s"])
    P_q = int(case_cfg["P_q"])
    P_v = int(case_cfg.get("P_v", P_q))
    C_z = int(case_cfg["C_z"])
    eps = float(case_cfg.get("eps", 1e-8))
    vr = case_cfg.get("value_range")

    q_scalar = _sample_tensor((B, N, H, D_s), g, vr, device, dtype)
    k_scalar = _sample_tensor((B, N, H, D_s), g, vr, device, dtype)
    v_scalar = _sample_tensor((B, N, H, D_s), g, vr, device, dtype)
    q_pts = _sample_tensor((B, N, H, P_q, 3), g, vr, device, dtype, scale=1.0)
    k_pts = _sample_tensor((B, N, H, P_q, 3), g, vr, device, dtype, scale=1.0)
    v_pts = _sample_tensor((B, N, H, P_v, 3), g, vr, device, dtype, scale=1.0)
    pair_bias = _sample_tensor((B, N, N, H), g, vr, device, dtype, scale=0.5)
    pair_repr = _sample_tensor((B, N, N, C_z), g, vr, device, dtype, scale=0.5)

    rot = _sample_so3((B, N), g).to(device=device, dtype=dtype)
    # Keep translations moderate so point distances are well-conditioned across dtypes
    t_vr = vr if (vr is not None and max(abs(vr[0]), abs(vr[1])) <= 10.0) else [-5.0, 5.0]
    trans = _sample_tensor((B, N, 3), g, t_vr, device, dtype, scale=2.0)
    head_weights = _sample_tensor((H,), g, [-1.0, 1.0], device, dtype, scale=0.5)

    valid_frac = float(case_cfg.get("valid_frac", 0.9))
    mask = torch.ones((B, N), dtype=torch.float64)
    if valid_frac <= 0.0:
        mask.zero_()
    elif valid_frac < 1.0 and N > 1:
        mask[:, max(1, int(round(N * valid_frac))):] = 0.0

    return {
        "q_scalar": q_scalar,
        "k_scalar": k_scalar,
        "v_scalar": v_scalar,
        "q_pts": q_pts,
        "k_pts": k_pts,
        "v_pts": v_pts,
        "pair_bias": pair_bias,
        "pair_repr": pair_repr,
        "rot": rot,
        "trans": trans,
        "head_weights": head_weights,
        "mask": mask.to(device=device, dtype=dtype),
        "eps": eps,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(
        inputs["q_scalar"],
        inputs["k_scalar"],
        inputs["v_scalar"],
        inputs["q_pts"],
        inputs["k_pts"],
        inputs["v_pts"],
        inputs["pair_bias"],
        inputs["pair_repr"],
        inputs["rot"],
        inputs["trans"],
        inputs["head_weights"],
        inputs["mask"],
        float(inputs.get("eps", 1e-8)),
        compute_dtype,
    )
    return {"out": out}


def self_test() -> None:
    cfg = {"B": 2, "N": 8, "H": 3, "D_s": 4, "P_q": 2, "P_v": 3, "C_z": 4, "eps": 1e-8, "seed": 101}
    inp = get_inputs(cfg, device="cpu", dtype=torch.float64)

    out1 = invariant_point_attention_oracle(
        inp["q_scalar"],
        inp["k_scalar"],
        inp["v_scalar"],
        inp["q_pts"],
        inp["k_pts"],
        inp["v_pts"],
        inp["pair_bias"],
        inp["pair_repr"],
        inp["rot"],
        inp["trans"],
        inp["head_weights"],
        inp["mask"],
        inp["eps"],
    )
    assert out1.shape == (2, 8, 3 * (4 + 4 + 4 * 3))

    # 1. Exact SE(3) invariance under large arbitrary global rotation & translation
    g = torch.Generator(device="cpu").manual_seed(555)
    Rg = _sample_so3((), g)
    tg = torch.randn((3,), generator=g, dtype=torch.float64) * 50.0
    rot_t = torch.einsum("uv,bivw->biuw", Rg, inp["rot"])
    trans_t = torch.einsum("uv,biv->biu", Rg, inp["trans"]) + tg

    out2 = invariant_point_attention_oracle(
        inp["q_scalar"],
        inp["k_scalar"],
        inp["v_scalar"],
        inp["q_pts"],
        inp["k_pts"],
        inp["v_pts"],
        inp["pair_bias"],
        inp["pair_repr"],
        rot_t,
        trans_t,
        inp["head_weights"],
        inp["mask"],
        inp["eps"],
    )
    se3_err = (out1 - out2).abs().max().item()
    assert se3_err < 1e-11, f"IPA SE(3) invariance failed: max_err={se3_err}"

    # 2. All-masked batch safety
    out_zero = invariant_point_attention_oracle(
        inp["q_scalar"],
        inp["k_scalar"],
        inp["v_scalar"],
        inp["q_pts"],
        inp["k_pts"],
        inp["v_pts"],
        inp["pair_bias"],
        inp["pair_repr"],
        inp["rot"],
        inp["trans"],
        inp["head_weights"],
        torch.zeros_like(inp["mask"]),
        inp["eps"],
    )
    assert torch.isfinite(out_zero).all() and out_zero.abs().max().item() == 0.0

    # 3. Gradcheck on compact slice
    sl = {
        k: (v[:1, :4].clone().requires_grad_(True) if isinstance(v, torch.Tensor) and v.ndim >= 2 and k != "mask" else v)
        for k, v in inp.items()
    }
    sl["pair_bias"] = inp["pair_bias"][:1, :4, :4].clone().requires_grad_(True)
    sl["pair_repr"] = inp["pair_repr"][:1, :4, :4].clone().requires_grad_(True)
    sl["head_weights"] = inp["head_weights"].clone().requires_grad_(True)
    sl_mask = inp["mask"][:1, :4]

    assert torch.autograd.gradcheck(
        lambda qs, ks, vs, qp, kp, vp, pb, pr, r, t, hw: invariant_point_attention_oracle(
            qs, ks, vs, qp, kp, vp, pb, pr, r, t, hw, sl_mask, 1e-6
        ),
        (
            sl["q_scalar"],
            sl["k_scalar"],
            sl["v_scalar"],
            sl["q_pts"],
            sl["k_pts"],
            sl["v_pts"],
            sl["pair_bias"],
            sl["pair_repr"],
            sl["rot"],
            sl["trans"],
            sl["head_weights"],
        ),
        eps=1e-6,
        atol=1e-5,
    )
    print("[PASS] M4-L4-03 invariant_point_attention self_test")


if __name__ == "__main__":
    self_test()
