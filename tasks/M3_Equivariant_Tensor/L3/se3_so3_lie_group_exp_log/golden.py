"""Golden reference for M3-L3-05: se3_so3_lie_group_exp_log.

Source-grounded v1.1 golden extracted directly from `pypose/pypose`:
  `pypose/lietensor/operation.py` (`so3_Exp`, `SO3_Log`, `se3_Exp`, `SE3_Log`,
    `so3_Jl`, `so3_Jl_inv`, `SO3_Adj`/`SO3_Matrix`, `SO3_Matrix4x4`, `SE3_Matrix`)
  `pypose/lietensor/basics.py` (`vec2skew`)
  commit 00c174f01cb316d0a29ac47e13310d51eb117112.

Implements Taylor-stabilized Lie group Exponential and Logarithm maps for SO(3) and SE(3)
using PyPose conventions:
  - so(3) tangent vector: phi = [wx, wy, wz] (last dim = 3)
  - SO(3) unit quaternion: q = [qx, qy, qz, qw] (xyzw, last dim = 4)
  - se(3) twist vector: xi = [tau_x, tau_y, tau_z, wx, wy, wz] (last dim = 6)
  - SE(3) pose: X = [tx, ty, tz, qx, qy, qz, qw] (last dim = 7)
Together with the 4x4 homogeneous rotation/rigid transform matrix (`SE3_Matrix` / `SO3_Matrix4x4`).

Pure PyTorch + stdlib only, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`se3_so3_lie_group_exp_log` /
`se3_so3_lie_group_exp_log_oracle`) and ASK standalone runner
(`get_inputs` / `golden_forward` / `self_test`).
"""

from __future__ import annotations

import math
from typing import Any

import torch


def _vec2skew(v: torch.Tensor) -> torch.Tensor:
    zeros = torch.zeros(v.shape[:-1], device=v.device, dtype=v.dtype)
    return torch.stack(
        [
            torch.stack([zeros, -v[..., 2], v[..., 1]], dim=-1),
            torch.stack([v[..., 2], zeros, -v[..., 0]], dim=-1),
            torch.stack([-v[..., 1], v[..., 0], zeros], dim=-1),
        ],
        dim=-2,
    )


def _pm(x: torch.Tensor) -> torch.Tensor:
    # Matches pypose.basics.pm: +1 for x >= 0, -1 for x < 0
    return torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))


def _so3_Jl(phi: torch.Tensor) -> torch.Tensor:
    K = _vec2skew(phi)
    theta = torch.linalg.norm(phi, dim=-1, keepdim=True).unsqueeze(-1)
    theta2 = theta * theta
    theta4 = theta2 * theta2
    I = torch.eye(3, device=phi.device, dtype=phi.dtype).expand(phi.shape[:-1] + (3, 3))

    eps = torch.finfo(theta.dtype).eps
    tol = eps ** 0.25
    large = theta > tol
    th_safe = torch.where(large, theta, torch.ones_like(theta))
    th2_safe = th_safe * th_safe

    coef1_large = (1.0 - torch.cos(th_safe)) / th2_safe
    coef1_small = 0.5 - (1.0 / 24.0) * theta2 + (1.0 / 720.0) * theta4
    coef1 = torch.where(large, coef1_large, coef1_small)

    coef2_large = (th_safe - torch.sin(th_safe)) / (th_safe * th2_safe)
    coef2_small = (1.0 / 6.0) - (1.0 / 120.0) * theta2 + (1.0 / 5040.0) * theta4
    coef2 = torch.where(large, coef2_large, coef2_small)

    return I + coef1 * K + coef2 * (K @ K)


def _so3_Jl_inv(phi: torch.Tensor) -> torch.Tensor:
    K = _vec2skew(phi)
    theta = torch.linalg.norm(phi, dim=-1, keepdim=True).unsqueeze(-1)
    theta2 = theta * theta
    theta4 = theta2 * theta2
    I = torch.eye(3, device=phi.device, dtype=phi.dtype).expand(phi.shape[:-1] + (3, 3))

    eps = torch.finfo(theta.dtype).eps
    tol = eps ** 0.25
    large = theta > tol
    th_safe = torch.where(large, theta, torch.ones_like(theta))
    th2_safe = th_safe * th_safe

    half_th = 0.5 * th_safe
    coef2_large = (1.0 - th_safe * torch.cos(half_th) / (2.0 * torch.sin(half_th))) / th2_safe
    coef2_small = (1.0 / 12.0) + (1.0 / 720.0) * theta2 + (1.0 / 30240.0) * theta4
    coef2 = torch.where(large, coef2_large, coef2_small)

    return I - 0.5 * K + coef2 * (K @ K)


def _so3_exp(phi: torch.Tensor) -> torch.Tensor:
    theta = torch.linalg.norm(phi, dim=-1, keepdim=True)
    theta_half = 0.5 * theta
    theta2 = theta * theta
    theta4 = theta2 * theta2

    eps = torch.finfo(theta.dtype).eps
    tol = eps ** 0.25
    large = theta > tol
    th_safe = torch.where(large, theta, torch.ones_like(theta))

    imag_large = torch.sin(0.5 * th_safe) / th_safe
    real_large = torch.cos(0.5 * th_safe)
    imag_small = 0.5 - (1.0 / 48.0) * theta2 + (1.0 / 3840.0) * theta4
    real_small = 1.0 - (1.0 / 8.0) * theta2 + (1.0 / 384.0) * theta4

    imag_factor = torch.where(large, imag_large, imag_small)
    real_factor = torch.where(large, real_large, real_small)
    return torch.cat([phi * imag_factor, real_factor], dim=-1)


def _so3_log(q: torch.Tensor) -> torch.Tensor:
    eps = torch.finfo(q.dtype).eps
    tol = eps ** 0.25
    v, w = q[..., :3], q[..., 3:]
    v_norm = torch.linalg.norm(v, dim=-1, keepdim=True)
    w_abs = torch.abs(w)

    v_large = v_norm > tol
    w_large = w_abs > eps
    idx1 = v_large & w_large
    idx2 = v_large & (~w_large)

    v_safe = torch.where(v_large, v_norm, torch.ones_like(v_norm))
    w_safe = torch.where(w_large, w, torch.ones_like(w))

    f1 = 2.0 * torch.atan(v_safe / w_safe) / v_safe
    f2 = _pm(w) * math.pi / v_safe
    v2 = v_norm * v_norm
    f3 = 2.0 * (1.0 / w_safe - v2 / (3.0 * w_safe * w_safe * w_safe))

    factor = torch.where(idx1, f1, torch.where(idx2, f2, f3))
    return factor * v


def _so3_matrix(q: torch.Tensor) -> torch.Tensor:
    I3 = torch.eye(3, device=q.device, dtype=q.dtype).expand(q.shape[:-1] + (3, 3))
    qv, qw = q[..., :3], q[..., 3:]
    qw_3x3 = qw.unsqueeze(-1) * I3
    return (
        2.0 * qw.unsqueeze(-1) * (qw_3x3 + _vec2skew(qv))
        - I3
        + 2.0 * qv.unsqueeze(-1) * qv.unsqueeze(-2)
    )


def _so3_matrix4x4(q: torch.Tensor) -> torch.Tensor:
    R = _so3_matrix(q)
    zero31 = torch.zeros(q.shape[:-1] + (3, 1), device=q.device, dtype=q.dtype)
    top = torch.cat([R, zero31], dim=-1)
    bottom = torch.tensor([0.0, 0.0, 0.0, 1.0], device=q.device, dtype=q.dtype).expand(
        q.shape[:-1] + (1, 4)
    )
    return torch.cat([top, bottom], dim=-2)


def _se3_matrix4x4(X: torch.Tensor) -> torch.Tensor:
    R = _so3_matrix(X[..., 3:])
    t = X[..., :3].unsqueeze(-1)
    top = torch.cat([R, t], dim=-1)
    bottom = torch.tensor([0.0, 0.0, 0.0, 1.0], device=X.device, dtype=X.dtype).expand(
        X.shape[:-1] + (1, 4)
    )
    return torch.cat([top, bottom], dim=-2)


def _core(
    x: torch.Tensor,
    mode: str,
    compute_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if mode not in ("se3_exp", "se3_log", "so3_exp", "so3_log"):
        raise ValueError(f"Unsupported mode: {mode!r}")

    out_dtype = x.dtype
    work_dtype = (
        compute_dtype
        if compute_dtype is not None
        else (torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype)
    )
    xc = x.to(work_dtype)

    if mode == "se3_exp":
        if xc.shape[-1] != 6:
            raise ValueError(f"se3_exp expects last dim 6, got {xc.shape[-1]}")
        tau, phi = xc[..., :3], xc[..., 3:]
        t = (_so3_Jl(phi) @ tau.unsqueeze(-1)).squeeze(-1)
        q = _so3_exp(phi)
        out = torch.cat([t, q], dim=-1)
        mat = _se3_matrix4x4(out)
    elif mode == "se3_log":
        if xc.shape[-1] != 7:
            raise ValueError(f"se3_log expects last dim 7, got {xc.shape[-1]}")
        t, q = xc[..., :3], xc[..., 3:]
        phi = _so3_log(q)
        tau = (_so3_Jl_inv(phi) @ t.unsqueeze(-1)).squeeze(-1)
        out = torch.cat([tau, phi], dim=-1)
        mat = _se3_matrix4x4(xc)
    elif mode == "so3_exp":
        if xc.shape[-1] != 3:
            raise ValueError(f"so3_exp expects last dim 3, got {xc.shape[-1]}")
        out = _so3_exp(xc)
        mat = _so3_matrix4x4(out)
    else:  # so3_log
        if xc.shape[-1] != 4:
            raise ValueError(f"so3_log expects last dim 4, got {xc.shape[-1]}")
        out = _so3_log(xc)
        mat = _so3_matrix4x4(xc)

    return out.to(out_dtype).contiguous(), mat.to(out_dtype).contiguous()


def se3_so3_lie_group_exp_log(
    x: torch.Tensor,
    mode: str = "se3_exp",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Plain CANN-Bench golden."""
    return _core(x, mode, None)


def se3_so3_lie_group_exp_log_oracle(
    x: torch.Tensor,
    mode: str = "se3_exp",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(x, mode, None)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))

    B = int(case_cfg["B"])
    T = int(case_cfg.get("T", 1))
    mode = str(case_cfg.get("mode", "se3_exp"))
    vr = case_cfg.get("value_range", [-1.5, 1.5])
    lo, hi = float(vr[0]), float(vr[1])
    batch_shape = (B,) if T == 1 else (B, T)

    if mode == "se3_exp":
        x = torch.rand(batch_shape + (6,), generator=g, dtype=torch.float64) * (hi - lo) + lo
    elif mode == "so3_exp":
        x = torch.rand(batch_shape + (3,), generator=g, dtype=torch.float64) * (hi - lo) + lo
    elif mode == "se3_log":
        t = torch.rand(batch_shape + (3,), generator=g, dtype=torch.float64) * (hi - lo) + lo
        # Generate valid unit quaternions from axis-angle bounded strictly inside principal branch ||phi|| < pi
        phi = torch.rand(batch_shape + (3,), generator=g, dtype=torch.float64) * (hi - lo) + lo
        pnorm = torch.linalg.norm(phi, dim=-1, keepdim=True)
        max_angle = 2.95
        phi = torch.where(pnorm > max_angle, phi * (max_angle / pnorm.clamp(min=1e-12)), phi)
        q = _so3_exp(phi)
        x = torch.cat([t, q], dim=-1)
    elif mode == "so3_log":
        phi = torch.rand(batch_shape + (3,), generator=g, dtype=torch.float64) * (hi - lo) + lo
        pnorm = torch.linalg.norm(phi, dim=-1, keepdim=True)
        max_angle = 2.95
        phi = torch.where(pnorm > max_angle, phi * (max_angle / pnorm.clamp(min=1e-12)), phi)
        x = _so3_exp(phi)
    else:
        raise ValueError(f"Unsupported mode: {mode!r}")

    return {
        "x": x.to(device=device, dtype=dtype),
        "mode": mode,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out, mat = _core(inputs["x"], str(inputs.get("mode", "se3_exp")), compute_dtype)
    return {"out": out, "matrix": mat}


def self_test() -> None:
    g = torch.Generator().manual_seed(2026)

    # 1. Compare SE(3) Exp matrix against exact 4x4 matrix exponential torch.linalg.matrix_exp
    xis = [
        torch.zeros((4, 6), dtype=torch.float64),  # exact zero
        torch.randn((4, 6), generator=g, dtype=torch.float64) * 1e-8,  # tiny Taylor
        torch.randn((4, 6), generator=g, dtype=torch.float64) * 1e-4,  # boundary Taylor
        torch.randn((8, 6), generator=g, dtype=torch.float64) * 0.8,   # general rotations
    ]
    for xi in xis:
        pose, T_mat = se3_so3_lie_group_exp_log_oracle(xi, mode="se3_exp")
        hat = torch.zeros((xi.shape[0], 4, 4), dtype=torch.float64)
        hat[:, :3, :3] = _vec2skew(xi[:, 3:])
        hat[:, :3, 3] = xi[:, :3]
        T_expm = torch.linalg.matrix_exp(hat)
        err_expm = (T_mat - T_expm).abs().max().item()
        assert err_expm < 1e-13, f"SE(3) matrix_exp mismatch: {err_expm}"

        # Unit quaternion & SO(3) orthogonality checks
        q_norm_err = (torch.linalg.norm(pose[:, 3:], dim=-1) - 1.0).abs().max().item()
        assert q_norm_err < 1e-14, f"Unit quaternion norm failed: {q_norm_err}"
        R = T_mat[:, :3, :3]
        eye = torch.eye(3, dtype=torch.float64).expand_as(R)
        assert (R.transpose(-1, -2) @ R - eye).abs().max().item() < 1e-13
        assert (torch.linalg.det(R) - 1.0).abs().max().item() < 1e-13

        # Exact round-trip SE3_Log(se3_Exp(xi)) == xi when ||phi|| < pi
        if torch.linalg.norm(xi[:, 3:], dim=-1).max().item() < math.pi - 0.05:
            xi_rec, T_rec = se3_so3_lie_group_exp_log_oracle(pose, mode="se3_log")
            assert (xi_rec - xi).abs().max().item() < 1e-13, "SE(3) Exp->Log round-trip failed"
            assert (T_rec - T_mat).abs().max().item() < 1e-14

    # 2. SO(3) Exp <-> Log round-trip and exact pi-rotation boundary (w == 0)
    phi = torch.randn((8, 3), generator=g, dtype=torch.float64) * 0.7
    q, M_exp = se3_so3_lie_group_exp_log_oracle(phi, mode="so3_exp")
    phi_rec, M_log = se3_so3_lie_group_exp_log_oracle(q, mode="so3_log")
    assert (phi_rec - phi).abs().max().item() < 1e-13
    assert (M_exp - M_log).abs().max().item() < 1e-14

    q_pi = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, -0.0]], dtype=torch.float64)
    phi_pi, _ = se3_so3_lie_group_exp_log_oracle(q_pi, mode="so3_log")
    assert (torch.linalg.norm(phi_pi, dim=-1) - math.pi).abs().max().item() < 1e-14

    # 3. Autograd gradcheck across modes
    xi_g = (torch.randn((3, 6), generator=g, dtype=torch.float64) * 0.5).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda a: se3_so3_lie_group_exp_log_oracle(a, mode="se3_exp"),
        (xi_g,),
        eps=1e-6,
        atol=1e-6,
    )
    pose_g = se3_so3_lie_group_exp_log_oracle(xi_g.detach(), mode="se3_exp")[0].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda a: se3_so3_lie_group_exp_log_oracle(a, mode="se3_log"),
        (pose_g,),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M3-L3-05 se3_so3_lie_group_exp_log self_test")


if __name__ == "__main__":
    self_test()
