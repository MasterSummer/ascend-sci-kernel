"""Golden reference for M4-L3-04: fape_rigid_frame_loss.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`fape_rigid_frame_loss` /
`fape_rigid_frame_loss_oracle`) and ASK standalone runner
(`get_inputs` / `golden_forward` / `self_test`).
"""

from __future__ import annotations

from typing import Any

import torch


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


def _core(
    pred_rot: torch.Tensor,
    pred_trans: torch.Tensor,
    pred_pos: torch.Tensor,
    true_rot: torch.Tensor,
    true_trans: torch.Tensor,
    true_pos: torch.Tensor,
    frame_mask: torch.Tensor,
    pos_mask: torch.Tensor,
    clamp_distance: float,
    length_scale: float,
    eps: float,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    out_dtype = pred_pos.dtype
    if compute_dtype is not None:
        acc_dtype = compute_dtype
    elif pred_pos.dtype in (torch.float16, torch.bfloat16):
        acc_dtype = torch.float32
    else:
        acc_dtype = pred_pos.dtype

    pr = pred_rot.to(acc_dtype)
    pt = pred_trans.to(acc_dtype)
    px = pred_pos.to(acc_dtype)
    tr = true_rot.to(acc_dtype)
    tt = true_trans.to(acc_dtype)
    tx = true_pos.to(acc_dtype)
    fm = (frame_mask.to(acc_dtype) >= 0.5).to(acc_dtype)
    pm = (pos_mask.to(acc_dtype) >= 0.5).to(acc_dtype)

    # Local coordinates: R_i^T @ (x_j - t_i), shape [B, N_f, N_p, 3]
    p_diff = px.unsqueeze(1) - pt.unsqueeze(2)
    t_diff = tx.unsqueeze(1) - tt.unsqueeze(2)
    x_pred_local = torch.einsum("biuv,biju->bijv", pr, p_diff)
    x_true_local = torch.einsum("biuv,biju->bijv", tr, t_diff)

    delta = x_pred_local - x_true_local
    dist = torch.sqrt((delta * delta).sum(dim=-1) + float(eps))  # [B, N_f, N_p]
    err = torch.clamp(dist, max=float(clamp_distance)) / float(length_scale)

    pair_mask = fm.unsqueeze(2) * pm.unsqueeze(1)  # [B, N_f, N_p]
    num = (err * pair_mask).sum(dim=(1, 2))
    denom = pair_mask.sum(dim=(1, 2)) + 1e-8
    loss = num / denom
    return loss.to(out_dtype).contiguous()


def fape_rigid_frame_loss(
    pred_rot: torch.Tensor,
    pred_trans: torch.Tensor,
    pred_pos: torch.Tensor,
    true_rot: torch.Tensor,
    true_trans: torch.Tensor,
    true_pos: torch.Tensor,
    frame_mask: torch.Tensor,
    pos_mask: torch.Tensor,
    clamp_distance: float = 10.0,
    length_scale: float = 10.0,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(
        pred_rot,
        pred_trans,
        pred_pos,
        true_rot,
        true_trans,
        true_pos,
        frame_mask,
        pos_mask,
        float(clamp_distance),
        float(length_scale),
        float(eps),
        None,
    )


def fape_rigid_frame_loss_oracle(
    pred_rot: torch.Tensor,
    pred_trans: torch.Tensor,
    pred_pos: torch.Tensor,
    true_rot: torch.Tensor,
    true_trans: torch.Tensor,
    true_pos: torch.Tensor,
    frame_mask: torch.Tensor,
    pos_mask: torch.Tensor,
    clamp_distance: float = 10.0,
    length_scale: float = 10.0,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(
        pred_rot,
        pred_trans,
        pred_pos,
        true_rot,
        true_trans,
        true_pos,
        frame_mask,
        pos_mask,
        float(clamp_distance),
        float(length_scale),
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
    N_f = int(case_cfg["N_f"])
    N_p = int(case_cfg["N_p"])
    clamp_distance = float(case_cfg.get("clamp_distance", 10.0))
    length_scale = float(case_cfg.get("length_scale", 10.0))
    eps = float(case_cfg.get("eps", 1e-4))
    vr = case_cfg.get("value_range", [-15.0, 15.0])
    lo, hi = float(vr[0]), float(vr[1])
    span = hi - lo

    true_rot = _sample_so3((B, N_f), g)
    # Perturb true_rot slightly so pred_rot is realistic & not saturated everywhere
    pert_axis = torch.randn((B, N_f, 3), generator=g, dtype=torch.float64) * 0.15
    pred_rot = _sample_so3((B, N_f), g) if bool(case_cfg.get("independent_rot", False)) else (
        torch.linalg.matrix_exp(
            torch.stack(
                (
                    torch.stack((torch.zeros_like(pert_axis[..., 0]), -pert_axis[..., 2], pert_axis[..., 1]), dim=-1),
                    torch.stack((pert_axis[..., 2], torch.zeros_like(pert_axis[..., 0]), -pert_axis[..., 0]), dim=-1),
                    torch.stack((-pert_axis[..., 1], pert_axis[..., 0], torch.zeros_like(pert_axis[..., 0])), dim=-1),
                ),
                dim=-2,
            )
        )
        @ true_rot
    )

    true_trans = torch.rand((B, N_f, 3), generator=g, dtype=torch.float64) * span + lo
    true_pos = torch.rand((B, N_p, 3), generator=g, dtype=torch.float64) * span + lo
    noise_scale = max(0.5, min(4.0, abs(span) * 0.2)) if span > 0 else 0.0
    pred_trans = true_trans + torch.randn((B, N_f, 3), generator=g, dtype=torch.float64) * noise_scale
    pred_pos = true_pos + torch.randn((B, N_p, 3), generator=g, dtype=torch.float64) * noise_scale

    valid_frac = float(case_cfg.get("valid_frac", 0.9))
    frame_mask = torch.ones((B, N_f), dtype=torch.float64)
    pos_mask = torch.ones((B, N_p), dtype=torch.float64)
    if valid_frac <= 0.0:
        frame_mask.zero_()
        pos_mask.zero_()
    elif valid_frac < 1.0:
        if N_f > 1:
            frame_mask[:, max(1, int(round(N_f * valid_frac))):] = 0.0
        if N_p > 1:
            pos_mask[:, max(1, int(round(N_p * valid_frac))):] = 0.0

    return {
        "pred_rot": pred_rot.to(device=device, dtype=dtype),
        "pred_trans": pred_trans.to(device=device, dtype=dtype),
        "pred_pos": pred_pos.to(device=device, dtype=dtype),
        "true_rot": true_rot.to(device=device, dtype=dtype),
        "true_trans": true_trans.to(device=device, dtype=dtype),
        "true_pos": true_pos.to(device=device, dtype=dtype),
        "frame_mask": frame_mask.to(device=device, dtype=dtype),
        "pos_mask": pos_mask.to(device=device, dtype=dtype),
        "clamp_distance": clamp_distance,
        "length_scale": length_scale,
        "eps": eps,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    loss = _core(
        inputs["pred_rot"],
        inputs["pred_trans"],
        inputs["pred_pos"],
        inputs["true_rot"],
        inputs["true_trans"],
        inputs["true_pos"],
        inputs["frame_mask"],
        inputs["pos_mask"],
        float(inputs.get("clamp_distance", 10.0)),
        float(inputs.get("length_scale", 10.0)),
        float(inputs.get("eps", 1e-4)),
        compute_dtype,
    )
    return {"loss": loss}


def self_test() -> None:
    cfg = {"B": 2, "N_f": 10, "N_p": 14, "clamp_distance": 12.0, "length_scale": 10.0, "eps": 1e-4, "seed": 51}
    inp = get_inputs(cfg, device="cpu", dtype=torch.float64)
    loss1 = fape_rigid_frame_loss_oracle(
        inp["pred_rot"],
        inp["pred_trans"],
        inp["pred_pos"],
        inp["true_rot"],
        inp["true_trans"],
        inp["true_pos"],
        inp["frame_mask"],
        inp["pos_mask"],
        inp["clamp_distance"],
        inp["length_scale"],
        inp["eps"],
    )

    # 1. Independent SE(3) invariance on predicted and true structures
    g = torch.Generator(device="cpu").manual_seed(777)
    R_pred_g = _sample_so3((), g)
    t_pred_g = torch.randn((3,), generator=g, dtype=torch.float64) * 40.0
    R_true_g = _sample_so3((), g)
    t_true_g = torch.randn((3,), generator=g, dtype=torch.float64) * 35.0

    pred_rot_t = torch.einsum("uv,bivw->biuw", R_pred_g, inp["pred_rot"])
    pred_trans_t = torch.einsum("uv,biv->biu", R_pred_g, inp["pred_trans"]) + t_pred_g
    pred_pos_t = torch.einsum("uv,bjv->bju", R_pred_g, inp["pred_pos"]) + t_pred_g

    true_rot_t = torch.einsum("uv,bivw->biuw", R_true_g, inp["true_rot"])
    true_trans_t = torch.einsum("uv,biv->biu", R_true_g, inp["true_trans"]) + t_true_g
    true_pos_t = torch.einsum("uv,bjv->bju", R_true_g, inp["true_pos"]) + t_true_g

    loss2 = fape_rigid_frame_loss_oracle(
        pred_rot_t,
        pred_trans_t,
        pred_pos_t,
        true_rot_t,
        true_trans_t,
        true_pos_t,
        inp["frame_mask"],
        inp["pos_mask"],
        inp["clamp_distance"],
        inp["length_scale"],
        inp["eps"],
    )
    se3_err = (loss1 - loss2).abs().max().item()
    assert se3_err < 1e-12, f"SE(3) invariance failed: err={se3_err}"

    # 2. Zero-error identity -> equals sqrt(eps) / length_scale
    loss_id = fape_rigid_frame_loss_oracle(
        inp["true_rot"],
        inp["true_trans"],
        inp["true_pos"],
        inp["true_rot"],
        inp["true_trans"],
        inp["true_pos"],
        inp["frame_mask"],
        inp["pos_mask"],
        inp["clamp_distance"],
        inp["length_scale"],
        inp["eps"],
    )
    expected_id = (inp["eps"] ** 0.5) / inp["length_scale"]
    assert (loss_id - expected_id).abs().max().item() < 1e-10

    # 3. Reflection sensitivity (chiral check): mirroring pred_pos breaks zero loss
    reflect = torch.diag(torch.tensor([-1.0, 1.0, 1.0], dtype=torch.float64))
    loss_mirror = fape_rigid_frame_loss_oracle(
        inp["true_rot"],
        inp["true_trans"],
        inp["true_pos"] @ reflect,
        inp["true_rot"],
        inp["true_trans"],
        inp["true_pos"],
        inp["frame_mask"],
        inp["pos_mask"],
        inp["clamp_distance"],
        inp["length_scale"],
        inp["eps"],
    )
    assert (loss_mirror > expected_id + 0.1).all(), "FAPE must detect chiral mirror reflection"

    # 4. Gradcheck (use large clamp_distance so gradients are smooth away from clamp kink)
    pr_g = inp["pred_rot"][:1, :3].clone().requires_grad_(True)
    pt_g = inp["pred_trans"][:1, :3].clone().requires_grad_(True)
    px_g = inp["pred_pos"][:1, :4].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda r_, t_, x_: fape_rigid_frame_loss_oracle(
            r_,
            t_,
            x_,
            inp["true_rot"][:1, :3],
            inp["true_trans"][:1, :3],
            inp["true_pos"][:1, :4],
            inp["frame_mask"][:1, :3],
            inp["pos_mask"][:1, :4],
            100.0,
            10.0,
            1e-4,
        ),
        (pr_g, pt_g, px_g),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M4-L3-04 fape_rigid_frame_loss self_test")


if __name__ == "__main__":
    self_test()
