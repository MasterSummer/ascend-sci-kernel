"""Golden reference for M3-L4-04: so2_equivariant_conv.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`so2_equivariant_conv` / `so2_equivariant_conv_oracle`)
and ASK standalone runner (`get_inputs` / `golden_forward` / `self_test`).
"""

from __future__ import annotations

import functools
import math
from typing import Any

import torch
import torch.nn.functional as F


def so2_weight_count(lmax: int) -> int:
    """Total packed SO(2) weights per edge per channel: (L+1)^2 + 2 * sum_{m=1..L} (L-m+1)^2."""
    total = (lmax + 1) * (lmax + 1)
    for m in range(1, lmax + 1):
        nm = lmax - m + 1
        total += 2 * nm * nm
    return total


def _eval_real_sh_fp64(vec: torch.Tensor, lmax: int) -> torch.Tensor:
    u = vec / torch.linalg.vector_norm(vec, dim=-1, keepdim=True).clamp_min(1e-12)
    x, y, z = u[..., 0], u[..., 1], u[..., 2]
    C = [torch.ones_like(x)]
    S = [torch.zeros_like(x)]
    for _ in range(1, lmax + 1):
        cp, sp = C[-1], S[-1]
        C.append(x * cp - y * sp)
        S.append(y * cp + x * sp)
    P: dict[tuple[int, int], torch.Tensor] = {}
    for m in range(lmax + 1):
        df = 1.0
        for k in range(1, 2 * m, 2):
            df *= float(k)
        P[(m, m)] = torch.full_like(z, df)
        if m + 1 <= lmax:
            P[(m + 1, m)] = float(2 * m + 1) * z * P[(m, m)]
        for l in range(m + 2, lmax + 1):
            P[(l, m)] = (float(2 * l - 1) * z * P[(l - 1, m)] - float(l + m - 1) * P[(l - 2, m)]) / float(l - m)
    cols = []
    for l in range(lmax + 1):
        for m in range(-l, l + 1):
            am = abs(m)
            n_lm = math.sqrt((2 * l + 1) / (4.0 * math.pi) * math.factorial(l - am) / math.factorial(l + am))
            if m == 0:
                cols.append(n_lm * P[(l, 0)])
            elif m > 0:
                cols.append(math.sqrt(2.0) * n_lm * P[(l, am)] * C[am])
            else:
                cols.append(math.sqrt(2.0) * n_lm * P[(l, am)] * S[am])
    return torch.stack(cols, dim=-1)


@functools.lru_cache(maxsize=16)
def _s2_grid_transforms_fp64(lmax: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Gauss-Legendre x uniform-phi S^2 transform matrices for l=1..lmax components.

    Returns (T_to_grid [G, D_high], T_from_grid [D_high, G]) where T_from_grid @ T_to_grid = I.
    """
    n_theta = lmax + 1
    n_phi = 2 * lmax + 1
    i = torch.arange(1, n_theta, dtype=torch.float64)
    beta = i / torch.sqrt(4.0 * i * i - 1.0)
    J = torch.diag(beta, 1) + torch.diag(beta, -1)
    mu, eigvecs = torch.linalg.eigh(J)
    w_mu = 2.0 * (eigvecs[0, :] ** 2)
    sin_t = torch.sqrt((1.0 - mu * mu).clamp_min(0.0))

    phi = torch.arange(n_phi, dtype=torch.float64) * (2.0 * math.pi / n_phi)
    w_phi = 2.0 * math.pi / n_phi
    gx = (sin_t.unsqueeze(1) * torch.cos(phi).unsqueeze(0)).reshape(-1)
    gy = (sin_t.unsqueeze(1) * torch.sin(phi).unsqueeze(0)).reshape(-1)
    gz = mu.unsqueeze(1).expand(n_theta, n_phi).reshape(-1)
    gw = (w_mu.unsqueeze(1).expand(n_theta, n_phi) * w_phi).reshape(-1)

    sh_all = _eval_real_sh_fp64(torch.stack((gx, gy, gz), dim=-1), lmax)  # [G, (L+1)^2]
    T_to = sh_all[:, 1:].contiguous()                                      # [G, D_high]
    T_from = (T_to * gw.unsqueeze(-1)).T.contiguous()                      # [D_high, G]
    return T_to, T_from


def _core(
    x_rot: torch.Tensor,
    so2_weights: torch.Tensor,
    gate_bias: torch.Tensor,
    lmax: int,
    activation: str,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    if lmax < 1 or lmax > 6:
        raise ValueError(f"lmax must be in [1, 6], got {lmax}")
    if activation not in ("gated_silu", "s2_silu", "none"):
        raise ValueError(f"Unsupported activation: {activation}")

    D = (lmax + 1) * (lmax + 1)
    K_so2 = so2_weight_count(lmax)
    if x_rot.shape[1] != D:
        raise ValueError(f"x_rot.shape[1]={x_rot.shape[1]} != (lmax+1)^2={D}")
    if so2_weights.shape[1] != K_so2:
        raise ValueError(f"so2_weights.shape[1]={so2_weights.shape[1]} != K_so2={K_so2}")

    out_dtype = x_rot.dtype
    work_dtype = compute_dtype if compute_dtype is not None else (torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype)
    xc = x_rot.to(work_dtype)
    wc = so2_weights.to(work_dtype)
    bc = gate_bias.to(work_dtype)

    E, _, C = xc.shape
    out_slots: list[torch.Tensor | None] = [None] * D

    # m = 0 block
    n0 = lmax + 1
    idx_m0 = [l * l + l for l in range(lmax + 1)]
    x_m0 = xc[:, idx_m0, :]                                # [E, L+1, C]
    w_m0 = wc[:, : n0 * n0, :].reshape(E, n0, n0, C)
    y_m0 = torch.einsum("eoic,eic->eoc", w_m0, x_m0) / math.sqrt(float(n0))
    for i_l, slot in enumerate(idx_m0):
        out_slots[slot] = y_m0[:, i_l, :]

    # m >= 1 blocks (2x2 SO(2)-equivariant complex-structure linear mixing)
    offset = n0 * n0
    for m in range(1, lmax + 1):
        nm = lmax - m + 1
        span = nm * nm
        w_re = wc[:, offset : offset + span, :].reshape(E, nm, nm, C)
        offset += span
        w_im = wc[:, offset : offset + span, :].reshape(E, nm, nm, C)
        offset += span

        idx_pos = [l * l + l + m for l in range(m, lmax + 1)]
        idx_neg = [l * l + l - m for l in range(m, lmax + 1)]
        x_pos = xc[:, idx_pos, :]
        x_neg = xc[:, idx_neg, :]

        scale = 1.0 / math.sqrt(2.0 * float(nm))
        y_pos = (torch.einsum("eoic,eic->eoc", w_re, x_pos) - torch.einsum("eoic,eic->eoc", w_im, x_neg)) * scale
        y_neg = (torch.einsum("eoic,eic->eoc", w_im, x_pos) + torch.einsum("eoic,eic->eoc", w_re, x_neg)) * scale
        for i_l in range(nm):
            out_slots[idx_pos[i_l]] = y_pos[:, i_l, :]
            out_slots[idx_neg[i_l]] = y_neg[:, i_l, :]

    y = torch.stack(out_slots, dim=1)  # type: ignore[arg-type]  # [E, D, C]

    if activation == "none":
        y0 = (y[:, 0:1, :] + bc[0:1, :].unsqueeze(0))
        y = torch.cat((y0, y[:, 1:, :]), dim=1)
    elif activation == "gated_silu":
        blocks = [F.silu(y[:, 0:1, :] + bc[0:1, :].unsqueeze(0))]
        eps = 1e-6
        for l in range(1, lmax + 1):
            sl = slice(l * l, (l + 1) * (l + 1))
            yl = y[:, sl, :]
            r_l = torch.sqrt((yl * yl).sum(dim=1, keepdim=True) + eps)
            gate = torch.sigmoid(r_l + bc[l : l + 1, :].unsqueeze(0))
            blocks.append(yl * gate)
        y = torch.cat(blocks, dim=1)
    else:  # s2_silu
        y0 = F.silu(y[:, 0:1, :] + bc[0:1, :].unsqueeze(0))
        T_to, T_from = _s2_grid_transforms_fp64(lmax)
        T_to = T_to.to(device=y.device, dtype=y.dtype)
        T_from = T_from.to(device=y.device, dtype=y.dtype)
        y_high = y[:, 1:, :]                                # [E, D-1, C]
        grid_vals = torch.einsum("gd,edc->egc", T_to, y_high)
        grid_act = F.silu(grid_vals)
        y_high_out = torch.einsum("dg,egc->edc", T_from, grid_act)
        y = torch.cat((y0, y_high_out), dim=1)

    return y.to(out_dtype).contiguous()


def so2_equivariant_conv(
    x_rot: torch.Tensor,
    so2_weights: torch.Tensor,
    gate_bias: torch.Tensor,
    lmax: int = 4,
    activation: str = "gated_silu",
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(x_rot, so2_weights, gate_bias, lmax, activation, None)


def so2_equivariant_conv_oracle(
    x_rot: torch.Tensor,
    so2_weights: torch.Tensor,
    gate_bias: torch.Tensor,
    lmax: int = 4,
    activation: str = "gated_silu",
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(x_rot, so2_weights, gate_bias, lmax, activation, None)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))
    E = int(case_cfg["E"])
    C = int(case_cfg["C"])
    lmax = int(case_cfg.get("lmax", 4))
    activation = str(case_cfg.get("activation", "gated_silu"))
    D = (lmax + 1) * (lmax + 1)
    K_so2 = so2_weight_count(lmax)

    vr = case_cfg.get("value_range")
    if vr is not None:
        lo, hi = float(vr[0]), float(vr[1])
        x_rot = torch.rand((E, D, C), generator=g, dtype=torch.float64) * (hi - lo) + lo
        so2_weights = torch.rand((E, K_so2, C), generator=g, dtype=torch.float64) * (hi - lo) + lo
        gate_bias = (torch.rand((lmax + 1, C), generator=g, dtype=torch.float64) * (hi - lo) + lo) * 0.25
    else:
        x_rot = torch.randn((E, D, C), generator=g, dtype=torch.float64)
        so2_weights = torch.randn((E, K_so2, C), generator=g, dtype=torch.float64)
        gate_bias = torch.randn((lmax + 1, C), generator=g, dtype=torch.float64) * 0.25

    return {
        "x_rot": x_rot.to(device=device, dtype=dtype),
        "so2_weights": so2_weights.to(device=device, dtype=dtype),
        "gate_bias": gate_bias.to(device=device, dtype=dtype),
        "lmax": lmax,
        "activation": activation,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(
        inputs["x_rot"],
        inputs["so2_weights"],
        inputs["gate_bias"],
        int(inputs.get("lmax", 4)),
        str(inputs.get("activation", "gated_silu")),
        compute_dtype,
    )
    return {"out": out}


def _apply_Dz_full(x: torch.Tensor, phi: float, lmax: int) -> torch.Tensor:
    out = x.clone()
    for l in range(1, lmax + 1):
        for m in range(1, l + 1):
            c = math.cos(m * phi)
            s = math.sin(m * phi)
            im = l * l + l - m
            ip = l * l + l + m
            xm = x[:, im, :]
            xp = x[:, ip, :]
            out[:, im, :] = c * xm + s * xp
            out[:, ip, :] = -s * xm + c * xp
    return out


def _wigner_d_matrix(R: torch.Tensor, lmax: int) -> torch.Tensor:
    """Compute exact block-diagonal real Wigner-D(R) for a single 3x3 SO(3) matrix R."""
    cb = float(R[2, 2].clamp(-1.0, 1.0))
    sb = float(torch.hypot(R[0, 2], R[1, 2]))
    beta = math.atan2(sb, cb)
    if sb > 1e-10:
        alpha = math.atan2(float(R[1, 2]), float(R[0, 2]))
        gamma = math.atan2(float(R[2, 1]), -float(R[2, 0]))
    else:
        gamma = 0.0
        alpha = math.atan2(float(R[1, 0]), float(R[0, 0])) if cb >= 0 else math.atan2(-float(R[1, 0]), -float(R[0, 0]))

    D_tot = (lmax + 1) * (lmax + 1)
    mat = torch.zeros((D_tot, D_tot), dtype=torch.float64)
    for l in range(lmax + 1):
        dim = 2 * l + 1
        U = torch.zeros((dim, dim), dtype=torch.complex128)
        s2 = 1.0 / math.sqrt(2.0)
        U[l, l] = 1.0
        for m in range(1, l + 1):
            sign = (-1.0) ** m
            U[l + m, l - m] = s2
            U[l + m, l + m] = s2 * sign
            U[l - m, l - m] = 1j * s2
            U[l - m, l + m] = -1j * s2 * sign
        Jz = torch.zeros((dim, dim), dtype=torch.complex128)
        Jp = torch.zeros((dim, dim), dtype=torch.complex128)
        Jm = torch.zeros((dim, dim), dtype=torch.complex128)
        for idx, m in enumerate(range(-l, l + 1)):
            Jz[idx, idx] = m
            if m < l:
                Jp[idx + 1, idx] = math.sqrt(l * (l + 1) - m * (m + 1))
            if m > -l:
                Jm[idx - 1, idx] = math.sqrt(l * (l + 1) - m * (m - 1))
        Jy = -0.5j * (Jp - Jm)
        Xy = (U @ (1j * Jy.T) @ U.conj().T).real
        Xz = (U @ (1j * Jz.T) @ U.conj().T).real
        sl = slice(l * l, (l + 1) * (l + 1))
        mat[sl, sl] = torch.linalg.matrix_exp(alpha * Xz) @ torch.linalg.matrix_exp(beta * Xy) @ torch.linalg.matrix_exp(gamma * Xz)
    return mat


def _align_to_z(vec: torch.Tensor) -> torch.Tensor:
    """Build a proper SO(3) matrix R such that R @ (vec / ||vec||) = [0, 0, 1]."""
    z_axis = vec / torch.linalg.vector_norm(vec)
    ref = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    if abs(float(torch.dot(z_axis, ref))) > 0.9:
        ref = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
    x_axis = torch.linalg.cross(ref, z_axis)
    x_axis = x_axis / torch.linalg.vector_norm(x_axis)
    y_axis = torch.linalg.cross(z_axis, x_axis)
    return torch.stack((x_axis, y_axis, z_axis), dim=0)


def self_test() -> None:
    lmax = 5
    # 1. Exact continuous SO(2) equivariance for 'none' and 'gated_silu'
    phi = 1.23456
    for act in ("none", "gated_silu"):
        inp = get_inputs({"E": 5, "C": 4, "lmax": lmax, "activation": act, "seed": 17}, dtype=torch.float64)
        y = so2_equivariant_conv_oracle(inp["x_rot"], inp["so2_weights"], inp["gate_bias"], lmax, act)
        x_rot_phi = _apply_Dz_full(inp["x_rot"], phi, lmax)
        y_from_rot = so2_equivariant_conv_oracle(x_rot_phi, inp["so2_weights"], inp["gate_bias"], lmax, act)
        y_rot_phi = _apply_Dz_full(y, phi, lmax)
        err = (y_from_rot - y_rot_phi).abs().max().item()
        assert err < 1e-12, f"SO(2) equivariance failed for {act}: err={err}"

    # 2. Exact discrete C_{2L+1} rotational equivariance + quadrature identity for 's2_silu'
    T_to, T_from = _s2_grid_transforms_fp64(lmax)
    quad_err = (T_from @ T_to - torch.eye((lmax + 1) ** 2 - 1, dtype=torch.float64)).abs().max().item()
    assert quad_err < 1e-13, f"S^2 quadrature identity failed: err={quad_err}"
    phi_grid = 2.0 * math.pi * 3.0 / (2 * lmax + 1)
    inp_s2 = get_inputs({"E": 4, "C": 3, "lmax": lmax, "activation": "s2_silu", "seed": 23}, dtype=torch.float64)
    y_s2 = so2_equivariant_conv_oracle(inp_s2["x_rot"], inp_s2["so2_weights"], inp_s2["gate_bias"], lmax, "s2_silu")
    y_s2_from_rot = so2_equivariant_conv_oracle(
        _apply_Dz_full(inp_s2["x_rot"], phi_grid, lmax), inp_s2["so2_weights"], inp_s2["gate_bias"], lmax, "s2_silu"
    )
    assert (y_s2_from_rot - _apply_Dz_full(y_s2, phi_grid, lmax)).abs().max().item() < 1e-12, "S^2 discrete SO(2) failed"

    # 3. Full 3D SO(3) equivariance theorem (eSCN): D(R_edge)^T @ SO2Conv(D(R_edge) x) is SO(3)-equivariant!
    g = torch.Generator(device="cpu").manual_seed(99)
    l_e = 3
    edge_v = torch.randn((3,), generator=g, dtype=torch.float64)
    # Random global rotation Q in SO(3)
    A_rand = torch.randn((3, 3), generator=g, dtype=torch.float64)
    Q, _ = torch.linalg.qr(A_rand)
    if torch.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    R_edge = _align_to_z(edge_v)
    R_edge_rot = _align_to_z(Q @ edge_v)
    D_Q = _wigner_d_matrix(Q, l_e)
    D_e = _wigner_d_matrix(R_edge, l_e)
    D_er = _wigner_d_matrix(R_edge_rot, l_e)

    inp_3d = get_inputs({"E": 1, "C": 4, "lmax": l_e, "activation": "gated_silu", "seed": 41}, dtype=torch.float64)
    x_glob = inp_3d["x_rot"]
    # Path A: align -> SO(2) conv -> unalign -> global rotate by Q
    y_loc = so2_equivariant_conv_oracle(torch.einsum("ij,ejc->eic", D_e, x_glob), inp_3d["so2_weights"], inp_3d["gate_bias"], l_e, "gated_silu")
    y_glob = torch.einsum("ji,ejc->eic", D_e, y_loc)
    y_glob_Q = torch.einsum("ij,ejc->eic", D_Q, y_glob)
    # Path B: global rotate x and edge_v by Q -> align to Q*edge_v -> SO(2) conv -> unalign
    x_glob_Q = torch.einsum("ij,ejc->eic", D_Q, x_glob)
    y_loc_Q = so2_equivariant_conv_oracle(torch.einsum("ij,ejc->eic", D_er, x_glob_Q), inp_3d["so2_weights"], inp_3d["gate_bias"], l_e, "gated_silu")
    y_from_Q = torch.einsum("ji,ejc->eic", D_er, y_loc_Q)
    err_so3 = (y_from_Q - y_glob_Q).abs().max().item()
    assert err_so3 < 1e-11, f"Full SO(3) equivariance via eSCN alignment failed: err={err_so3}"

    # 4. Gradcheck across all 3 activation modes
    for act in ("none", "gated_silu", "s2_silu"):
        inp_g = get_inputs({"E": 2, "C": 2, "lmax": 2, "activation": act, "seed": 7}, dtype=torch.float64)
        xg = inp_g["x_rot"].clone().requires_grad_(True)
        wg = inp_g["so2_weights"].clone().requires_grad_(True)
        bg = inp_g["gate_bias"].clone().requires_grad_(True)
        assert torch.autograd.gradcheck(
            lambda a, w, b: so2_equivariant_conv_oracle(a, w, b, 2, act),
            (xg, wg, bg),
            eps=1e-6,
            atol=1e-6,
        )
    print("[PASS] M3-L4-04 so2_equivariant_conv self_test")


if __name__ == "__main__":
    self_test()
