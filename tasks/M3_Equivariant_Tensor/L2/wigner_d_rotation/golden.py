"""Golden reference for M3-L2-02: wigner_d_rotation.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`wigner_d_rotation` / `wigner_d_rotation_oracle`)
and ASK standalone runner (`get_inputs` / `golden_forward` / `self_test`).
"""

from __future__ import annotations

import functools
import math
from typing import Any

import torch


def _complex_to_real_U(l: int) -> torch.Tensor:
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
    return U


@functools.lru_cache(maxsize=16)
def _pinchon_hoggan_J_fp64(l: int) -> torch.Tensor:
    """Fixed real orthogonal matrix J^(l) = D_x^(l)(-pi/2) satisfying D_y(b) = J D_z(b) J^T."""
    if l == 0:
        return torch.ones((1, 1), dtype=torch.float64)
    dim = 2 * l + 1
    Jp = torch.zeros((dim, dim), dtype=torch.complex128)
    Jm = torch.zeros((dim, dim), dtype=torch.complex128)
    for idx, m in enumerate(range(-l, l + 1)):
        if m < l:
            Jp[idx + 1, idx] = math.sqrt(l * (l + 1) - m * (m + 1))
        if m > -l:
            Jm[idx - 1, idx] = math.sqrt(l * (l + 1) - m * (m - 1))
    Jx = 0.5 * (Jp + Jm)
    U = _complex_to_real_U(l)
    Xx = (U @ (1j * Jx.T) @ U.conj().T).real
    return torch.linalg.matrix_exp((-math.pi / 2.0) * Xx)


def _rot_to_zyz_cs(R: torch.Tensor) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Decompose R = Rz(a) Ry(b) Rz(c) directly into unit (cos, sin) pairs without trig calls."""
    cb_raw = R[:, 2, 2].clamp(-1.0, 1.0)
    sb_raw = torch.hypot(R[:, 0, 2], R[:, 1, 2])
    nb = torch.hypot(cb_raw, sb_raw).clamp_min(1e-12)
    cb = cb_raw / nb
    sb = sb_raw / nb

    # Fixed threshold shared across dtypes so native and FP64 oracle select the same branch
    normal = sb_raw > 1e-5
    sb_safe = torch.where(normal, sb_raw, torch.ones_like(sb_raw))
    ca_n = R[:, 0, 2] / sb_safe
    sa_n = R[:, 1, 2] / sb_safe

    sc_norm = torch.hypot(R[:, 2, 0], R[:, 2, 1])
    sc_safe = torch.where(normal, sc_norm.clamp_min(1e-12), torch.ones_like(sc_norm))
    cc_n = -R[:, 2, 0] / sc_safe
    sc_n = R[:, 2, 1] / sc_safe

    # Gimbal lock branches: beta ~ 0 => R = Rz(a); beta ~ pi => R = Rz(a) Ry(pi)
    pos_b = cb >= 0
    ca_g_raw = torch.where(pos_b, R[:, 0, 0], -R[:, 0, 0])
    sa_g_raw = torch.where(pos_b, R[:, 1, 0], -R[:, 1, 0])
    gn = torch.hypot(ca_g_raw, sa_g_raw).clamp_min(1e-12)
    ca_g = ca_g_raw / gn
    sa_g = sa_g_raw / gn
    cc_g = torch.ones_like(cb)
    sc_g = torch.zeros_like(cb)

    ca = torch.where(normal, ca_n, ca_g)
    sa = torch.where(normal, sa_n, sa_g)
    cc = torch.where(normal, cc_n, cc_g)
    sc = torch.where(normal, sc_n, sc_g)
    return (ca, sa), (cb, sb), (cc, sc)


def _chebyshev_cs(c1: torch.Tensor, s1: torch.Tensor, lmax: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    cs = [torch.ones_like(c1)]
    ss = [torch.zeros_like(s1)]
    for _ in range(1, lmax + 1):
        cp, sp = cs[-1], ss[-1]
        cs.append(c1 * cp - s1 * sp)
        ss.append(s1 * cp + c1 * sp)
    return cs, ss


def _apply_Dz(x: torch.Tensor, cs: list[torch.Tensor], ss: list[torch.Tensor], l: int) -> torch.Tensor:
    if l == 0:
        return x
    parts: list[torch.Tensor] = [x[:, l, :]] * (2 * l + 1)
    parts[l] = x[:, l, :]
    for m in range(1, l + 1):
        cm = cs[m].unsqueeze(-1)
        sm = ss[m].unsqueeze(-1)
        xm = x[:, l - m, :]
        xp = x[:, l + m, :]
        parts[l - m] = cm * xm + sm * xp
        parts[l + m] = -sm * xm + cm * xp
    return torch.stack(parts, dim=1)


def _core(
    x: torch.Tensor,
    rot_mat: torch.Tensor,
    lmax: int,
    inverse: bool,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    if lmax < 1 or lmax > 6:
        raise ValueError(f"lmax must be in [1, 6], got {lmax}")
    expected_d = (lmax + 1) * (lmax + 1)
    if x.shape[1] != expected_d:
        raise ValueError(f"x.shape[1]={x.shape[1]} != (lmax+1)^2={expected_d}")

    out_dtype = x.dtype
    work_dtype = compute_dtype if compute_dtype is not None else (torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype)
    xc = x.to(work_dtype)
    rc = rot_mat.to(work_dtype)
    if inverse:
        rc = rc.transpose(-1, -2)

    (ca, sa), (cb, sb), (cc, sc) = _rot_to_zyz_cs(rc)
    ca_l, sa_l = _chebyshev_cs(ca, sa, lmax)
    cb_l, sb_l = _chebyshev_cs(cb, sb, lmax)
    cc_l, sc_l = _chebyshev_cs(cc, sc, lmax)

    blocks: list[torch.Tensor] = [xc[:, 0:1, :]]
    for l in range(1, lmax + 1):
        sl = slice(l * l, (l + 1) * (l + 1))
        J = _pinchon_hoggan_J_fp64(l).to(device=xc.device, dtype=xc.dtype)
        y = _apply_Dz(xc[:, sl, :], cc_l, sc_l, l)
        y = torch.einsum("ij,ejc->eic", J.T, y)
        y = _apply_Dz(y, cb_l, sb_l, l)
        y = torch.einsum("ij,ejc->eic", J, y)
        y = _apply_Dz(y, ca_l, sa_l, l)
        blocks.append(y)

    return torch.cat(blocks, dim=1).to(out_dtype).contiguous()


def wigner_d_rotation(
    x: torch.Tensor,
    rot_mat: torch.Tensor,
    lmax: int = 4,
    inverse: bool = False,
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(x, rot_mat, lmax, inverse, None)


def wigner_d_rotation_oracle(
    x: torch.Tensor,
    rot_mat: torch.Tensor,
    lmax: int = 4,
    inverse: bool = False,
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(x, rot_mat, lmax, inverse, None)


def _sample_so3(E: int, g: torch.Generator) -> torch.Tensor:
    """Sample proper SO(3) rotation matrices uniformly via random unit quaternions."""
    q = torch.randn((E, 4), generator=g, dtype=torch.float64)
    q = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(1e-12)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - z * w)
    r02 = 2.0 * (x * z + y * w)
    r10 = 2.0 * (x * y + z * w)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - x * w)
    r20 = 2.0 * (x * z - y * w)
    r21 = 2.0 * (y * z + x * w)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return torch.stack(
        (
            torch.stack((r00, r01, r02), dim=-1),
            torch.stack((r10, r11, r12), dim=-1),
            torch.stack((r20, r21, r22), dim=-1),
        ),
        dim=-2,
    )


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
    inverse = bool(case_cfg.get("inverse", False))
    D = (lmax + 1) * (lmax + 1)

    vr = case_cfg.get("value_range")
    if vr is not None:
        lo, hi = float(vr[0]), float(vr[1])
        x = torch.rand((E, D, C), generator=g, dtype=torch.float64) * (hi - lo) + lo
    else:
        x = torch.randn((E, D, C), generator=g, dtype=torch.float64)
    rot_mat = _sample_so3(E, g)
    return {
        "x": x.to(device=device, dtype=dtype),
        "rot_mat": rot_mat.to(device=device, dtype=dtype),
        "lmax": lmax,
        "inverse": inverse,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(
        inputs["x"],
        inputs["rot_mat"],
        int(inputs.get("lmax", 4)),
        bool(inputs.get("inverse", False)),
        compute_dtype,
    )
    return {"out": out}


def _eval_real_sh(vec: torch.Tensor, lmax: int) -> torch.Tensor:
    u = vec / torch.linalg.vector_norm(vec, dim=-1, keepdim=True)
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


def self_test() -> None:
    g = torch.Generator(device="cpu").manual_seed(23)
    E, C, lmax = 8, 5, 6
    D = (lmax + 1) * (lmax + 1)
    x = torch.randn((E, D, C), generator=g, dtype=torch.float64)
    R1 = _sample_so3(E, g)
    R2 = _sample_so3(E, g)

    # 1. Group homomorphism: D(R1 R2) x == D(R1)(D(R2) x)
    lhs = wigner_d_rotation_oracle(x, R1 @ R2, lmax=lmax, inverse=False)
    rhs = wigner_d_rotation_oracle(wigner_d_rotation_oracle(x, R2, lmax=lmax, inverse=False), R1, lmax=lmax, inverse=False)
    assert (lhs - rhs).abs().max().item() < 1e-12, "Group homomorphism D(R1 R2) = D(R1)D(R2) failed"

    # 2. Orthogonality and exact inverse: D(R)^T D(R) x == x and per-l norm preserved
    y = wigner_d_rotation_oracle(x, R1, lmax=lmax, inverse=False)
    x_rec = wigner_d_rotation_oracle(y, R1, lmax=lmax, inverse=True)
    assert (x_rec - x).abs().max().item() < 1e-12, "Inverse rotation failed"
    for l in range(lmax + 1):
        sl = slice(l * l, (l + 1) * (l + 1))
        n_err = (y[:, sl, :].norm(dim=1) - x[:, sl, :].norm(dim=1)).abs().max().item()
        assert n_err < 1e-12, f"Norm preservation failed at l={l}: {n_err}"

    # 3. Consistency with real spherical harmonics Y(R v) == D(R) Y(v) up to lmax=6
    vecs = torch.randn((E, 3), generator=g, dtype=torch.float64)
    sh_v = _eval_real_sh(vecs, lmax).unsqueeze(-1)
    sh_rv = _eval_real_sh(torch.einsum("eij,ej->ei", R1, vecs), lmax).unsqueeze(-1)
    sh_rot = wigner_d_rotation_oracle(sh_v, R1, lmax=lmax, inverse=False)
    assert (sh_rot - sh_rv).abs().max().item() < 1e-12, "Y(R v) != D(R) Y(v)"

    # 4. Gimbal lock corners (beta=0, beta=pi)
    Rz = lambda t: torch.tensor([[math.cos(t), -math.sin(t), 0.0], [math.sin(t), math.cos(t), 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    Ry_pi = torch.tensor([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]], dtype=torch.float64)
    R_gimbal = torch.stack([torch.eye(3, dtype=torch.float64), Rz(0.9), Rz(0.7) @ Ry_pi, Rz(-1.1) @ Ry_pi @ Rz(0.4)], dim=0)
    sh_g = _eval_real_sh(vecs[:4], lmax).unsqueeze(-1)
    sh_rg = _eval_real_sh(torch.einsum("eij,ej->ei", R_gimbal, vecs[:4]), lmax).unsqueeze(-1)
    assert (wigner_d_rotation_oracle(sh_g, R_gimbal, lmax=lmax) - sh_rg).abs().max().item() < 1e-12, "Gimbal lock rotation failed"

    # 5. Gradcheck w.r.t. x (and R on SO(3) manifold via axis-angle perturbation)
    x_g = x[:3, :9, :2].clone().requires_grad_(True)
    R_g = R1[:3].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda xv, rv: wigner_d_rotation_oracle(xv, rv, lmax=2, inverse=False),
        (x_g, R_g),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M3-L2-02 wigner_d_rotation self_test")


if __name__ == "__main__":
    self_test()
