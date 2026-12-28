"""Golden reference for M3-L2-01: spherical_harmonics_3d.

Source-grounded v1.0 golden extracted directly from `e3nn/e3nn`:
  `e3nn/o3/_spherical_harmonics.py` (`SphericalHarmonics` / `_spherical_harmonics`)
  commit 2aa7f58440a06b15352a2cbce01fa4c26f824969.

Uses exact e3nn Cartesian (x, y, z) convention (Y-polar axis, so Y_1(x,y,z) = sqrt(3)*(x,y,z)
in component norm, matching Wikipedia real spherical harmonics evaluated at (y, z, x)) and
exact e3nn recursive polynomial formulas for l = 0..6.

Pure PyTorch + stdlib only, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`spherical_harmonics_3d` / `spherical_harmonics_3d_oracle`)
and ASK standalone runner (`get_inputs` / `golden_forward` / `self_test`).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


def _e3nn_spherical_harmonics(
    lmax: int, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    """Exact polynomial real spherical harmonics from e3nn/o3/_spherical_harmonics.py (component norm)."""
    sh_0_0 = torch.ones_like(x)
    if lmax == 0:
        return torch.stack([sh_0_0], dim=-1)

    sh_1_0 = math.sqrt(3) * x
    sh_1_1 = math.sqrt(3) * y
    sh_1_2 = math.sqrt(3) * z
    if lmax == 1:
        return torch.stack([sh_0_0, sh_1_0, sh_1_1, sh_1_2], dim=-1)

    sh_2_0 = math.sqrt(15) * x * z
    sh_2_1 = math.sqrt(15) * x * y
    y2 = y.pow(2)
    x2z2 = x.pow(2) + z.pow(2)
    sh_2_2 = math.sqrt(5) * (y2 - (1 / 2) * x2z2)
    sh_2_3 = math.sqrt(15) * y * z
    sh_2_4 = (1 / 2) * math.sqrt(15) * (z.pow(2) - x.pow(2))
    if lmax == 2:
        return torch.stack(
            [sh_0_0, sh_1_0, sh_1_1, sh_1_2, sh_2_0, sh_2_1, sh_2_2, sh_2_3, sh_2_4],
            dim=-1,
        )

    sh_3_0 = (1 / 6) * math.sqrt(42) * (sh_2_0 * z + sh_2_4 * x)
    sh_3_1 = math.sqrt(7) * sh_2_0 * y
    sh_3_2 = (1 / 8) * math.sqrt(168) * (4.0 * y2 - x2z2) * x
    sh_3_3 = (1 / 2) * math.sqrt(7) * y * (2.0 * y2 - 3.0 * x2z2)
    sh_3_4 = (1 / 8) * math.sqrt(168) * z * (4.0 * y2 - x2z2)
    sh_3_5 = math.sqrt(7) * sh_2_4 * y
    sh_3_6 = (1 / 6) * math.sqrt(42) * (sh_2_4 * z - sh_2_0 * x)
    if lmax == 3:
        return torch.stack(
            [
                sh_0_0,
                sh_1_0,
                sh_1_1,
                sh_1_2,
                sh_2_0,
                sh_2_1,
                sh_2_2,
                sh_2_3,
                sh_2_4,
                sh_3_0,
                sh_3_1,
                sh_3_2,
                sh_3_3,
                sh_3_4,
                sh_3_5,
                sh_3_6,
            ],
            dim=-1,
        )

    sh_4_0 = (3 / 4) * math.sqrt(2) * (sh_3_0 * z + sh_3_6 * x)
    sh_4_1 = (3 / 4) * sh_3_0 * y + (3 / 8) * math.sqrt(6) * sh_3_1 * z + (3 / 8) * math.sqrt(6) * sh_3_5 * x
    sh_4_2 = (
        -3 / 56 * math.sqrt(14) * sh_3_0 * z
        + (3 / 14) * math.sqrt(21) * sh_3_1 * y
        + (3 / 56) * math.sqrt(210) * sh_3_2 * z
        + (3 / 56) * math.sqrt(210) * sh_3_4 * x
        + (3 / 56) * math.sqrt(14) * sh_3_6 * x
    )
    sh_4_3 = (
        -3 / 56 * math.sqrt(42) * sh_3_1 * z
        + (3 / 28) * math.sqrt(105) * sh_3_2 * y
        + (3 / 28) * math.sqrt(70) * sh_3_3 * x
        + (3 / 56) * math.sqrt(42) * sh_3_5 * x
    )
    sh_4_4 = -3 / 28 * math.sqrt(42) * sh_3_2 * x + (3 / 7) * math.sqrt(7) * sh_3_3 * y - 3 / 28 * math.sqrt(42) * sh_3_4 * z
    sh_4_5 = (
        -3 / 56 * math.sqrt(42) * sh_3_1 * x
        + (3 / 28) * math.sqrt(70) * sh_3_3 * z
        + (3 / 28) * math.sqrt(105) * sh_3_4 * y
        - 3 / 56 * math.sqrt(42) * sh_3_5 * z
    )
    sh_4_6 = (
        -3 / 56 * math.sqrt(14) * sh_3_0 * x
        - 3 / 56 * math.sqrt(210) * sh_3_2 * x
        + (3 / 56) * math.sqrt(210) * sh_3_4 * z
        + (3 / 14) * math.sqrt(21) * sh_3_5 * y
        - 3 / 56 * math.sqrt(14) * sh_3_6 * z
    )
    sh_4_7 = -3 / 8 * math.sqrt(6) * sh_3_1 * x + (3 / 8) * math.sqrt(6) * sh_3_5 * z + (3 / 4) * sh_3_6 * y
    sh_4_8 = (3 / 4) * math.sqrt(2) * (-sh_3_0 * x + sh_3_6 * z)
    if lmax == 4:
        return torch.stack(
            [
                sh_0_0,
                sh_1_0,
                sh_1_1,
                sh_1_2,
                sh_2_0,
                sh_2_1,
                sh_2_2,
                sh_2_3,
                sh_2_4,
                sh_3_0,
                sh_3_1,
                sh_3_2,
                sh_3_3,
                sh_3_4,
                sh_3_5,
                sh_3_6,
                sh_4_0,
                sh_4_1,
                sh_4_2,
                sh_4_3,
                sh_4_4,
                sh_4_5,
                sh_4_6,
                sh_4_7,
                sh_4_8,
            ],
            dim=-1,
        )

    sh_5_0 = (1 / 10) * math.sqrt(110) * (sh_4_0 * z + sh_4_8 * x)
    sh_5_1 = (1 / 5) * math.sqrt(11) * sh_4_0 * y + (1 / 5) * math.sqrt(22) * sh_4_1 * z + (1 / 5) * math.sqrt(22) * sh_4_7 * x
    sh_5_2 = (
        -1 / 30 * math.sqrt(22) * sh_4_0 * z
        + (4 / 15) * math.sqrt(11) * sh_4_1 * y
        + (1 / 15) * math.sqrt(154) * sh_4_2 * z
        + (1 / 15) * math.sqrt(154) * sh_4_6 * x
        + (1 / 30) * math.sqrt(22) * sh_4_8 * x
    )
    sh_5_3 = (
        -1 / 30 * math.sqrt(66) * sh_4_1 * z
        + (1 / 15) * math.sqrt(231) * sh_4_2 * y
        + (1 / 30) * math.sqrt(462) * sh_4_3 * z
        + (1 / 30) * math.sqrt(462) * sh_4_5 * x
        + (1 / 30) * math.sqrt(66) * sh_4_7 * x
    )
    sh_5_4 = (
        -1 / 15 * math.sqrt(33) * sh_4_2 * z
        + (2 / 15) * math.sqrt(66) * sh_4_3 * y
        + (1 / 15) * math.sqrt(165) * sh_4_4 * x
        + (1 / 15) * math.sqrt(33) * sh_4_6 * x
    )
    sh_5_5 = (
        -1 / 15 * math.sqrt(110) * sh_4_3 * x + (1 / 3) * math.sqrt(11) * sh_4_4 * y - 1 / 15 * math.sqrt(110) * sh_4_5 * z
    )
    sh_5_6 = (
        -1 / 15 * math.sqrt(33) * sh_4_2 * x
        + (1 / 15) * math.sqrt(165) * sh_4_4 * z
        + (2 / 15) * math.sqrt(66) * sh_4_5 * y
        - 1 / 15 * math.sqrt(33) * sh_4_6 * z
    )
    sh_5_7 = (
        -1 / 30 * math.sqrt(66) * sh_4_1 * x
        - 1 / 30 * math.sqrt(462) * sh_4_3 * x
        + (1 / 30) * math.sqrt(462) * sh_4_5 * z
        + (1 / 15) * math.sqrt(231) * sh_4_6 * y
        - 1 / 30 * math.sqrt(66) * sh_4_7 * z
    )
    sh_5_8 = (
        -1 / 30 * math.sqrt(22) * sh_4_0 * x
        - 1 / 15 * math.sqrt(154) * sh_4_2 * x
        + (1 / 15) * math.sqrt(154) * sh_4_6 * z
        + (4 / 15) * math.sqrt(11) * sh_4_7 * y
        - 1 / 30 * math.sqrt(22) * sh_4_8 * z
    )
    sh_5_9 = -1 / 5 * math.sqrt(22) * sh_4_1 * x + (1 / 5) * math.sqrt(22) * sh_4_7 * z + (1 / 5) * math.sqrt(11) * sh_4_8 * y
    sh_5_10 = (1 / 10) * math.sqrt(110) * (-sh_4_0 * x + sh_4_8 * z)
    if lmax == 5:
        return torch.stack(
            [
                sh_0_0,
                sh_1_0,
                sh_1_1,
                sh_1_2,
                sh_2_0,
                sh_2_1,
                sh_2_2,
                sh_2_3,
                sh_2_4,
                sh_3_0,
                sh_3_1,
                sh_3_2,
                sh_3_3,
                sh_3_4,
                sh_3_5,
                sh_3_6,
                sh_4_0,
                sh_4_1,
                sh_4_2,
                sh_4_3,
                sh_4_4,
                sh_4_5,
                sh_4_6,
                sh_4_7,
                sh_4_8,
                sh_5_0,
                sh_5_1,
                sh_5_2,
                sh_5_3,
                sh_5_4,
                sh_5_5,
                sh_5_6,
                sh_5_7,
                sh_5_8,
                sh_5_9,
                sh_5_10,
            ],
            dim=-1,
        )

    sh_6_0 = (1 / 6) * math.sqrt(39) * (sh_5_0 * z + sh_5_10 * x)
    sh_6_1 = (
        (1 / 6) * math.sqrt(13) * sh_5_0 * y + (1 / 12) * math.sqrt(130) * sh_5_1 * z + (1 / 12) * math.sqrt(130) * sh_5_9 * x
    )
    sh_6_2 = (
        -1 / 132 * math.sqrt(286) * sh_5_0 * z
        + (1 / 33) * math.sqrt(715) * sh_5_1 * y
        + (1 / 132) * math.sqrt(286) * sh_5_10 * x
        + (1 / 44) * math.sqrt(1430) * sh_5_2 * z
        + (1 / 44) * math.sqrt(1430) * sh_5_8 * x
    )
    sh_6_3 = (
        -1 / 132 * math.sqrt(858) * sh_5_1 * z
        + (1 / 22) * math.sqrt(429) * sh_5_2 * y
        + (1 / 22) * math.sqrt(286) * sh_5_3 * z
        + (1 / 22) * math.sqrt(286) * sh_5_7 * x
        + (1 / 132) * math.sqrt(858) * sh_5_9 * x
    )
    sh_6_4 = (
        -1 / 66 * math.sqrt(429) * sh_5_2 * z
        + (2 / 33) * math.sqrt(286) * sh_5_3 * y
        + (1 / 66) * math.sqrt(2002) * sh_5_4 * z
        + (1 / 66) * math.sqrt(2002) * sh_5_6 * x
        + (1 / 66) * math.sqrt(429) * sh_5_8 * x
    )
    sh_6_5 = (
        -1 / 66 * math.sqrt(715) * sh_5_3 * z
        + (1 / 66) * math.sqrt(5005) * sh_5_4 * y
        + (1 / 66) * math.sqrt(3003) * sh_5_5 * x
        + (1 / 66) * math.sqrt(715) * sh_5_7 * x
    )
    sh_6_6 = (
        -1 / 66 * math.sqrt(2145) * sh_5_4 * x + (1 / 11) * math.sqrt(143) * sh_5_5 * y - 1 / 66 * math.sqrt(2145) * sh_5_6 * z
    )
    sh_6_7 = (
        -1 / 66 * math.sqrt(715) * sh_5_3 * x
        + (1 / 66) * math.sqrt(3003) * sh_5_5 * z
        + (1 / 66) * math.sqrt(5005) * sh_5_6 * y
        - 1 / 66 * math.sqrt(715) * sh_5_7 * z
    )
    sh_6_8 = (
        -1 / 66 * math.sqrt(429) * sh_5_2 * x
        - 1 / 66 * math.sqrt(2002) * sh_5_4 * x
        + (1 / 66) * math.sqrt(2002) * sh_5_6 * z
        + (2 / 33) * math.sqrt(286) * sh_5_7 * y
        - 1 / 66 * math.sqrt(429) * sh_5_8 * z
    )
    sh_6_9 = (
        -1 / 132 * math.sqrt(858) * sh_5_1 * x
        - 1 / 22 * math.sqrt(286) * sh_5_3 * x
        + (1 / 22) * math.sqrt(286) * sh_5_7 * z
        + (1 / 22) * math.sqrt(429) * sh_5_8 * y
        - 1 / 132 * math.sqrt(858) * sh_5_9 * z
    )
    sh_6_10 = (
        -1 / 132 * math.sqrt(286) * sh_5_0 * x
        - 1 / 132 * math.sqrt(286) * sh_5_10 * z
        - 1 / 44 * math.sqrt(1430) * sh_5_2 * x
        + (1 / 44) * math.sqrt(1430) * sh_5_8 * z
        + (1 / 33) * math.sqrt(715) * sh_5_9 * y
    )
    sh_6_11 = (
        -1 / 12 * math.sqrt(130) * sh_5_1 * x + (1 / 6) * math.sqrt(13) * sh_5_10 * y + (1 / 12) * math.sqrt(130) * sh_5_9 * z
    )
    sh_6_12 = (1 / 6) * math.sqrt(39) * (-sh_5_0 * x + sh_5_10 * z)
    return torch.stack(
        [
            sh_0_0,
            sh_1_0,
            sh_1_1,
            sh_1_2,
            sh_2_0,
            sh_2_1,
            sh_2_2,
            sh_2_3,
            sh_2_4,
            sh_3_0,
            sh_3_1,
            sh_3_2,
            sh_3_3,
            sh_3_4,
            sh_3_5,
            sh_3_6,
            sh_4_0,
            sh_4_1,
            sh_4_2,
            sh_4_3,
            sh_4_4,
            sh_4_5,
            sh_4_6,
            sh_4_7,
            sh_4_8,
            sh_5_0,
            sh_5_1,
            sh_5_2,
            sh_5_3,
            sh_5_4,
            sh_5_5,
            sh_5_6,
            sh_5_7,
            sh_5_8,
            sh_5_9,
            sh_5_10,
            sh_6_0,
            sh_6_1,
            sh_6_2,
            sh_6_3,
            sh_6_4,
            sh_6_5,
            sh_6_6,
            sh_6_7,
            sh_6_8,
            sh_6_9,
            sh_6_10,
            sh_6_11,
            sh_6_12,
        ],
        dim=-1,
    )


def _core(
    vec: torch.Tensor,
    lmax: int,
    normalization: str,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    if lmax < 0 or lmax > 6:
        raise ValueError(f"lmax must be in [0, 6], got {lmax}")
    if normalization not in ("integral", "component", "norm"):
        raise ValueError(f"Unsupported normalization: {normalization}")

    out_dtype = vec.dtype
    work_dtype = (
        compute_dtype
        if compute_dtype is not None
        else (torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype)
    )
    v = vec.to(work_dtype)

    # Exact e3nn.o3.SphericalHarmonics.forward(x): normalize with F.normalize (0 vector -> 0s, no NaN)
    u = F.normalize(v, dim=-1)
    sh = _e3nn_spherical_harmonics(lmax, u[..., 0], u[..., 1], u[..., 2])

    if normalization == "integral":
        sh = sh / math.sqrt(4.0 * math.pi)
    elif normalization == "norm":
        norm_div = torch.cat(
            [
                math.sqrt(2 * l + 1) * torch.ones(2 * l + 1, dtype=sh.dtype, device=sh.device)
                for l in range(lmax + 1)
            ]
        )
        sh = sh / norm_div

    return sh.to(out_dtype).contiguous()


def spherical_harmonics_3d(
    vec: torch.Tensor,
    lmax: int = 4,
    normalization: str = "integral",
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(vec, lmax, normalization, None)


def spherical_harmonics_3d_oracle(
    vec: torch.Tensor,
    lmax: int = 4,
    normalization: str = "integral",
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(vec, lmax, normalization, None)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))
    E = int(case_cfg["E"])
    lmax = int(case_cfg.get("lmax", 4))
    normalization = str(case_cfg.get("normalization", "integral"))
    vr = case_cfg.get("value_range")
    if vr is not None:
        lo, hi = float(vr[0]), float(vr[1])
        if lo == 0.0 and hi == 0.0:
            vec = torch.zeros((E, 3), dtype=torch.float64)
        else:
            vec = torch.rand((E, 3), generator=g, dtype=torch.float64) * (hi - lo) + lo
            # Avoid near-zero vector singularities that amplify FP32/FP16 rounding noise
            norms = torch.linalg.vector_norm(vec, dim=-1, keepdim=True)
            min_norm = max(0.05 * max(abs(lo), abs(hi)), 1e-2)
            fallback = torch.tensor([1.0, 0.5, -0.5], dtype=torch.float64) * min_norm
            vec = torch.where(norms < min_norm, fallback, vec)
    else:
        vec = torch.randn((E, 3), generator=g, dtype=torch.float64)
        norms = torch.linalg.vector_norm(vec, dim=-1, keepdim=True)
        vec = torch.where(norms < 0.1, torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64), vec)
    return {
        "vec": vec.to(device=device, dtype=dtype),
        "lmax": lmax,
        "normalization": normalization,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    sh = _core(
        inputs["vec"],
        int(inputs.get("lmax", 4)),
        str(inputs.get("normalization", "integral")),
        compute_dtype,
    )
    return {"sh": sh}


def _e3nn_wigner_d_single(l: int, alpha: float, beta: float, gamma: float) -> torch.Tensor:
    """Exact e3nn.o3.wigner_D(l, alpha, beta, gamma) in YXY Euler convention."""
    m = torch.arange(-l, l, dtype=torch.float64)
    raising = torch.diag(-torch.sqrt(l * (l + 1) - m * (m + 1)), diagonal=-1)
    m2 = torch.arange(-l + 1, l + 1, dtype=torch.float64)
    lowering = torch.diag(torch.sqrt(l * (l + 1) - m2 * (m2 - 1)), diagonal=1)
    m3 = torch.arange(-l, l + 1, dtype=torch.float64)
    X_su2 = torch.stack(
        [
            (0.5 * (raising + lowering)).to(torch.complex128),
            torch.diag(1j * m3),
            -0.5j * (raising - lowering),
        ],
        dim=0,
    )
    Q = torch.zeros((2 * l + 1, 2 * l + 1), dtype=torch.complex128)
    s2 = 1.0 / math.sqrt(2.0)
    for mv in range(-l, 0):
        Q[l + mv, l + abs(mv)] = s2
        Q[l + mv, l - abs(mv)] = -1j * s2
    Q[l, l] = 1.0
    for mv in range(1, l + 1):
        sign = (-1.0) ** mv
        Q[l + mv, l + abs(mv)] = sign * s2
        Q[l + mv, l - abs(mv)] = 1j * sign * s2
    Q = ((-1j) ** l) * Q
    X = (Q.conj().T @ X_su2 @ Q).real
    return (
        torch.linalg.matrix_exp(alpha * X[1])
        @ torch.linalg.matrix_exp(beta * X[0])
        @ torch.linalg.matrix_exp(gamma * X[1])
    )


def _gauss_legendre_nodes_weights(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Gauss-Legendre nodes & weights on [-1, 1] via Golub-Welsch Jacobi tridiagonal eigendecomposition."""
    i = torch.arange(1, n, dtype=torch.float64)
    beta = i / torch.sqrt(4.0 * i * i - 1.0)
    J = torch.diag(beta, 1) + torch.diag(beta, -1)
    eigvals, eigvecs = torch.linalg.eigh(J)
    weights = 2.0 * (eigvecs[0, :] ** 2)
    return eigvals, weights


def self_test() -> None:
    g = torch.Generator(device="cpu").manual_seed(17)
    vecs = torch.randn((16, 3), generator=g, dtype=torch.float64)
    # Include Y-poles (e3nn polar axis), Z-poles, and X-axis
    vecs[0] = torch.tensor([0.0, 2.5, 0.0], dtype=torch.float64)
    vecs[1] = torch.tensor([0.0, -3.0, 0.0], dtype=torch.float64)
    vecs[2] = torch.tensor([0.0, 0.0, 2.5], dtype=torch.float64)
    vecs[3] = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)

    # 1. Verify exact e3nn l=1 identity: Y_1(u) == sqrt(3) * (x, y, z) in component norm
    sh_c = spherical_harmonics_3d_oracle(vecs, lmax=6, normalization="component")
    u_ref = F.normalize(vecs, dim=-1)
    assert (sh_c[:, 1:4] - math.sqrt(3.0) * u_ref).abs().max().item() < 1e-14

    # 2. Unsold's addition theorem for all 3 normalizations up to lmax=6
    for norm_mode in ("integral", "component", "norm"):
        sh = spherical_harmonics_3d_oracle(vecs, lmax=6, normalization=norm_mode)
        for l in range(7):
            sl = slice(l * l, (l + 1) * (l + 1))
            sq_sum = (sh[:, sl] ** 2).sum(dim=-1)
            expected = (
                (2 * l + 1) / (4.0 * math.pi)
                if norm_mode == "integral"
                else (float(2 * l + 1) if norm_mode == "component" else 1.0)
            )
            err = (sq_sum - expected).abs().max().item()
            assert err < 1e-13, f"Unsold theorem failed for {norm_mode}, l={l}: err={err}"

    # 3. Exact S^2 orthonormality via Gauss-Legendre x uniform-phi quadrature (exact up to deg 2*6=12)
    n_theta, n_phi = 10, 20
    mu, w_mu = _gauss_legendre_nodes_weights(n_theta)
    sin_t = torch.sqrt((1.0 - mu * mu).clamp_min(0.0))
    phi = torch.arange(n_phi, dtype=torch.float64) * (2.0 * math.pi / n_phi)
    w_phi = 2.0 * math.pi / n_phi
    grid_x = (sin_t.unsqueeze(1) * torch.cos(phi).unsqueeze(0)).reshape(-1)
    grid_y = (sin_t.unsqueeze(1) * torch.sin(phi).unsqueeze(0)).reshape(-1)
    grid_z = mu.unsqueeze(1).expand(n_theta, n_phi).reshape(-1)
    grid_w = (w_mu.unsqueeze(1).expand(n_theta, n_phi) * w_phi).reshape(-1)
    sh_grid = spherical_harmonics_3d_oracle(
        torch.stack((grid_x, grid_y, grid_z), dim=-1), lmax=6, normalization="integral"
    )
    gram = (sh_grid * grid_w.unsqueeze(-1)).T @ sh_grid
    ortho_err = (gram - torch.eye(49, dtype=torch.float64)).abs().max().item()
    assert ortho_err < 1e-13, f"S^2 orthonormality failed: err={ortho_err}"

    # 4. Exact SO(3) rotation equivariance Y_l(R r) == D_e3nn^(l)(R) Y_l(r) for l=0..6
    a, b, c = 0.65, 1.37, -1.92
    R = _e3nn_wigner_d_single(1, a, b, c)
    sh_orig = spherical_harmonics_3d_oracle(vecs, lmax=6, normalization="integral")
    sh_rot = spherical_harmonics_3d_oracle(vecs @ R.T, lmax=6, normalization="integral")
    for l in range(7):
        D_l = _e3nn_wigner_d_single(l, a, b, c)
        sl = slice(l * l, (l + 1) * (l + 1))
        err = (sh_rot[:, sl] - sh_orig[:, sl] @ D_l.T).abs().max().item()
        assert err < 1e-12, f"SO(3) equivariance failed at l={l}: err={err}"

    # 5. Parity inversion Y_l(-r) = (-1)^l Y_l(r) and zero vector handling
    sh_neg = spherical_harmonics_3d_oracle(-vecs, lmax=6, normalization="integral")
    for l in range(7):
        sl = slice(l * l, (l + 1) * (l + 1))
        err = (sh_neg[:, sl] - ((-1.0) ** l) * sh_orig[:, sl]).abs().max().item()
        assert err < 1e-13, f"Parity check failed at l={l}: err={err}"
    sh_zero = spherical_harmonics_3d_oracle(
        torch.zeros((2, 3), dtype=torch.float64), lmax=4, normalization="integral"
    )
    assert abs(sh_zero[0, 0].item() - 1.0 / math.sqrt(4.0 * math.pi)) < 1e-14
    assert sh_zero[:, 1:].abs().max().item() == 0.0

    # 6. Gradcheck including Y-axis and Z-axis poles
    v_grad = vecs[:4].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda t: spherical_harmonics_3d_oracle(t, lmax=4, normalization="component"),
        (v_grad,),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M3-L2-01 spherical_harmonics_3d self_test")


if __name__ == "__main__":
    self_test()
