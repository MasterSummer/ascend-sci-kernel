"""Golden reference for M3-L2-02: wigner_d_rotation.

Source-grounded v1.0 golden extracted directly from:
  - `e3nn/e3nn`: `e3nn/o3/_wigner.py` (`wigner_D`, `so3_generators`, `su2_generators`,
    `change_basis_real_to_complex`), commit 2aa7f58440a06b15352a2cbce01fa4c26f824969
  - `facebookresearch/fairchem`: `quaternion_wigner_utils.py`,
    commit 881a9a24c3c295fbe066d081055a9e3b43d88cc4

Uses exact e3nn YXY Euler convention `R = R_y(alpha) R_x(beta) R_y(gamma)` so that
`D^(1)(R) == R` identically and `Y_e3nn^(l)(R v) == D^(l)(R) Y_e3nn^(l)(v)` for all l=0..6.
Computes D^(l)(R) via trig-free YXY Pinchon-Hoggan factorization:
  `D^(l)(R) = D_y^(l)(alpha) @ J^(l) @ D_y^(l)(beta) @ (J^(l))^T @ D_y^(l)(gamma)`
where `J^(l) = exp((-pi/2) * X_e3nn[2])` from `e3nn.o3.so3_generators(l)`.

Pure PyTorch + stdlib only, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`wigner_d_rotation` / `wigner_d_rotation_oracle`)
and ASK standalone runner (`get_inputs` / `golden_forward` / `self_test`).
"""

from __future__ import annotations

import functools
import math
from typing import Any

import torch


def _e3nn_su2_generators(j: int) -> torch.Tensor:
    """Exact `su2_generators` from e3nn/o3/_wigner.py in float64/complex128."""
    m = torch.arange(-j, j, dtype=torch.float64)
    raising = torch.diag(-torch.sqrt(j * (j + 1) - m * (m + 1)), diagonal=-1)

    m = torch.arange(-j + 1, j + 1, dtype=torch.float64)
    lowering = torch.diag(torch.sqrt(j * (j + 1) - m * (m - 1)), diagonal=1)

    m = torch.arange(-j, j + 1, dtype=torch.float64)
    return torch.stack(
        [
            (0.5 * (raising + lowering)).to(torch.complex128),  # X axis
            torch.diag(1j * m),  # Y axis in e3nn convention
            -0.5j * (raising - lowering),  # Z axis
        ],
        dim=0,
    )


def _e3nn_change_basis_real_to_complex(l: int) -> torch.Tensor:
    """Exact `change_basis_real_to_complex` from e3nn/o3/_wigner.py in complex128."""
    q = torch.zeros((2 * l + 1, 2 * l + 1), dtype=torch.complex128)
    s2 = 1.0 / math.sqrt(2.0)
    for m in range(-l, 0):
        q[l + m, l + abs(m)] = s2
        q[l + m, l - abs(m)] = -1j * s2
    q[l, l] = 1.0
    for m in range(1, l + 1):
        sign = (-1.0) ** m
        q[l + m, l + abs(m)] = sign * s2
        q[l + m, l - abs(m)] = 1j * sign * s2
    return ((-1j) ** l) * q


@functools.lru_cache(maxsize=16)
def _e3nn_so3_generators_fp64(l: int) -> torch.Tensor:
    """Exact `so3_generators` from e3nn/o3/_wigner.py in float64."""
    X = _e3nn_su2_generators(l)
    Q = _e3nn_change_basis_real_to_complex(l)
    X = torch.conj(Q.T) @ X @ Q
    return torch.real(X).contiguous()


@functools.lru_cache(maxsize=16)
def _pinchon_hoggan_J_fp64(l: int) -> torch.Tensor:
    """Fixed real orthogonal matrix J^(l) = exp((-pi/2) * X_e3nn[2]) satisfying D_x(b) = J D_y(b) J^T."""
    if l == 0:
        return torch.ones((1, 1), dtype=torch.float64)
    X = _e3nn_so3_generators_fp64(l)
    return torch.linalg.matrix_exp((-math.pi / 2.0) * X[2]).contiguous()


def _rot_to_yxy_cs(
    R: torch.Tensor,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Decompose R = R_y(a) R_x(b) R_y(c) directly into unit (cos, sin) pairs without trig calls."""
    cb_raw = R[:, 1, 1].clamp(-1.0, 1.0)
    sb_raw = torch.hypot(R[:, 0, 1], R[:, 2, 1])
    nb = torch.hypot(cb_raw, sb_raw).clamp_min(1e-12)
    cb = cb_raw / nb
    sb = sb_raw / nb

    # Fixed threshold shared across dtypes so native and FP64 oracle select the same branch
    normal = sb_raw > 1e-5
    sb_safe = torch.where(normal, sb_raw, torch.ones_like(sb_raw))
    sa_n = R[:, 0, 1] / sb_safe
    ca_n = R[:, 2, 1] / sb_safe

    sc_norm = torch.hypot(R[:, 1, 0], R[:, 1, 2])
    sc_safe = torch.where(normal, sc_norm.clamp_min(1e-12), torch.ones_like(sc_norm))
    sg_n = R[:, 1, 0] / sc_safe
    cg_n = -R[:, 1, 2] / sc_safe

    # Gimbal lock branches: beta ~ 0 => R = R_y(a); beta ~ pi => R = R_y(a) R_x(pi)
    pos_b = cb >= 0
    ca_g_raw = R[:, 0, 0]
    sa_g_raw = torch.where(pos_b, R[:, 0, 2], -R[:, 0, 2])
    gn = torch.hypot(ca_g_raw, sa_g_raw).clamp_min(1e-12)
    ca_g = ca_g_raw / gn
    sa_g = sa_g_raw / gn
    cg_g = torch.ones_like(cb)
    sg_g = torch.zeros_like(cb)

    ca = torch.where(normal, ca_n, ca_g)
    sa = torch.where(normal, sa_n, sa_g)
    cg = torch.where(normal, cg_n, cg_g)
    sg = torch.where(normal, sg_n, sg_g)
    return (ca, sa), (cb, sb), (cg, sg)


def _chebyshev_cs(c1: torch.Tensor, s1: torch.Tensor, lmax: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    cs = [torch.ones_like(c1)]
    ss = [torch.zeros_like(s1)]
    for _ in range(1, lmax + 1):
        cp, sp = cs[-1], ss[-1]
        cs.append(c1 * cp - s1 * sp)
        ss.append(s1 * cp + c1 * sp)
    return cs, ss


def _apply_Dy(x: torch.Tensor, cs: list[torch.Tensor], ss: list[torch.Tensor], l: int) -> torch.Tensor:
    """Apply exact e3nn D_y^(l)(theta) = exp(theta * X_e3nn[1]) in O(l) planar rotations."""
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
    work_dtype = (
        compute_dtype
        if compute_dtype is not None
        else (torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype)
    )
    xc = x.to(work_dtype)
    rc = rot_mat.to(work_dtype)
    if inverse:
        rc = rc.transpose(-1, -2)

    (ca, sa), (cb, sb), (cg, sg) = _rot_to_yxy_cs(rc)
    ca_l, sa_l = _chebyshev_cs(ca, sa, lmax)
    cb_l, sb_l = _chebyshev_cs(cb, sb, lmax)
    cg_l, sg_l = _chebyshev_cs(cg, sg, lmax)

    blocks: list[torch.Tensor] = [xc[:, 0:1, :]]
    for l in range(1, lmax + 1):
        sl = slice(l * l, (l + 1) * (l + 1))
        J = _pinchon_hoggan_J_fp64(l).to(device=xc.device, dtype=xc.dtype)
        y = _apply_Dy(xc[:, sl, :], cg_l, sg_l, l)
        y = torch.einsum("ij,ejc->eic", J.T, y)
        y = _apply_Dy(y, cb_l, sb_l, l)
        y = torch.einsum("ij,ejc->eic", J, y)
        y = _apply_Dy(y, ca_l, sa_l, l)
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


def _eval_e3nn_sh_l2(vec: torch.Tensor) -> torch.Tensor:
    """Exact e3nn l=0..2 real spherical harmonics (component norm) for self_test cross-check."""
    u = vec / torch.linalg.vector_norm(vec, dim=-1, keepdim=True)
    x, y, z = u[..., 0], u[..., 1], u[..., 2]
    y2 = y * y
    x2z2 = x * x + z * z
    return torch.stack(
        [
            torch.ones_like(x),
            math.sqrt(3.0) * x,
            math.sqrt(3.0) * y,
            math.sqrt(3.0) * z,
            math.sqrt(15.0) * x * z,
            math.sqrt(15.0) * x * y,
            math.sqrt(5.0) * (y2 - 0.5 * x2z2),
            math.sqrt(15.0) * y * z,
            0.5 * math.sqrt(15.0) * (z * z - x * x),
        ],
        dim=-1,
    )


def self_test() -> None:
    g = torch.Generator(device="cpu").manual_seed(23)
    E, C, lmax = 8, 5, 6
    D = (lmax + 1) * (lmax + 1)
    x = torch.randn((E, D, C), generator=g, dtype=torch.float64)
    R1 = _sample_so3(E, g)
    R2 = _sample_so3(E, g)

    # 1. Exact e3nn l=1 identity: D^(1)(R) == R
    e1 = torch.eye(3, dtype=torch.float64).unsqueeze(0).expand(E, 3, 3)
    x_l1 = torch.cat([torch.zeros((E, 1, 3), dtype=torch.float64), e1], dim=1)
    d1_out = wigner_d_rotation_oracle(x_l1, R1, lmax=1, inverse=False)[:, 1:4, :]
    assert (d1_out - R1).abs().max().item() < 1e-12, "D^(1)(R) != R in e3nn convention"

    # 2. Exact match against direct e3nn matrix_exp(a*X1)@matrix_exp(b*X0)@matrix_exp(c*X1)
    a, b, c = 0.65, 1.37, -1.92
    X1 = _e3nn_so3_generators_fp64(1)
    R_abc = (
        torch.linalg.matrix_exp(a * X1[1])
        @ torch.linalg.matrix_exp(b * X1[0])
        @ torch.linalg.matrix_exp(c * X1[1])
    ).unsqueeze(0)
    y_ph = wigner_d_rotation_oracle(x[:1], R_abc, lmax=lmax, inverse=False)
    for l in range(lmax + 1):
        X = _e3nn_so3_generators_fp64(l)
        D_e3nn = (
            torch.linalg.matrix_exp(a * X[1])
            @ torch.linalg.matrix_exp(b * X[0])
            @ torch.linalg.matrix_exp(c * X[1])
        )
        sl = slice(l * l, (l + 1) * (l + 1))
        ref_l = torch.einsum("ij,ejc->eic", D_e3nn, x[:1, sl, :])
        err = (y_ph[:, sl, :] - ref_l).abs().max().item()
        assert err < 1e-12, f"Direct e3nn wigner_D mismatch at l={l}: err={err}"

    # 3. Group homomorphism: D(R1 R2) x == D(R1)(D(R2) x)
    lhs = wigner_d_rotation_oracle(x, R1 @ R2, lmax=lmax, inverse=False)
    rhs = wigner_d_rotation_oracle(
        wigner_d_rotation_oracle(x, R2, lmax=lmax, inverse=False), R1, lmax=lmax, inverse=False
    )
    assert (lhs - rhs).abs().max().item() < 1e-12, "Group homomorphism D(R1 R2) = D(R1)D(R2) failed"

    # 4. Orthogonality and exact inverse: D(R)^T D(R) x == x and per-l norm preserved
    y = wigner_d_rotation_oracle(x, R1, lmax=lmax, inverse=False)
    x_rec = wigner_d_rotation_oracle(y, R1, lmax=lmax, inverse=True)
    assert (x_rec - x).abs().max().item() < 1e-12, "Inverse rotation failed"
    for l in range(lmax + 1):
        sl = slice(l * l, (l + 1) * (l + 1))
        n_err = (y[:, sl, :].norm(dim=1) - x[:, sl, :].norm(dim=1)).abs().max().item()
        assert n_err < 1e-12, f"Norm preservation failed at l={l}: {n_err}"

    # 5. Consistency with e3nn real spherical harmonics Y_e3nn(R v) == D(R) Y_e3nn(v)
    vecs = torch.randn((E, 3), generator=g, dtype=torch.float64)
    sh_v = _eval_e3nn_sh_l2(vecs).unsqueeze(-1)
    sh_rv = _eval_e3nn_sh_l2(torch.einsum("eij,ej->ei", R1, vecs)).unsqueeze(-1)
    sh_rot = wigner_d_rotation_oracle(sh_v, R1, lmax=2, inverse=False)
    assert (sh_rot - sh_rv).abs().max().item() < 1e-12, "Y_e3nn(R v) != D(R) Y_e3nn(v)"

    # 6. YXY gimbal lock corners (beta=0, beta=pi)
    Ry = lambda t: torch.tensor(
        [[math.cos(t), 0.0, math.sin(t)], [0.0, 1.0, 0.0], [-math.sin(t), 0.0, math.cos(t)]],
        dtype=torch.float64,
    )
    Rx_pi = torch.tensor([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=torch.float64)
    R_gimbal = torch.stack(
        [torch.eye(3, dtype=torch.float64), Ry(0.9), Ry(0.7) @ Rx_pi, Ry(-1.1) @ Rx_pi @ Ry(0.4)],
        dim=0,
    )
    sh_g = _eval_e3nn_sh_l2(vecs[:4]).unsqueeze(-1)
    sh_rg = _eval_e3nn_sh_l2(torch.einsum("eij,ej->ei", R_gimbal, vecs[:4])).unsqueeze(-1)
    assert (wigner_d_rotation_oracle(sh_g, R_gimbal, lmax=2) - sh_rg).abs().max().item() < 1e-12, (
        "Gimbal lock rotation failed"
    )

    # 7. Gradcheck w.r.t. x and R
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
