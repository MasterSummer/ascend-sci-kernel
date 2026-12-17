"""Golden reference for M3-L2-01: spherical_harmonics_3d.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`spherical_harmonics_3d` / `spherical_harmonics_3d_oracle`)
and ASK standalone runner (`get_inputs` / `golden_forward` / `self_test`).
"""

from __future__ import annotations

import math
from typing import Any

import torch


def _norm_scale(l: int, normalization: str) -> float:
    if normalization == "integral":
        return 1.0
    if normalization == "component":
        return math.sqrt(4.0 * math.pi)
    if normalization == "norm":
        return math.sqrt(4.0 * math.pi / (2.0 * l + 1.0))
    raise ValueError(f"Unsupported normalization: {normalization}")


def _core(
    vec: torch.Tensor,
    lmax: int,
    normalization: str,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    if lmax < 0 or lmax > 6:
        raise ValueError(f"lmax must be in [0, 6], got {lmax}")
    out_dtype = vec.dtype
    work_dtype = compute_dtype if compute_dtype is not None else (torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype)
    v = vec.to(work_dtype)

    norm = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    nonzero = norm > 0
    u = torch.where(nonzero, v / norm.clamp_min(1e-12), torch.zeros_like(v))
    x, y, z = u[..., 0], u[..., 1], u[..., 2]

    # Azimuthal polynomials C_m = Re((x+iy)^m), S_m = Im((x+iy)^m)
    C = [torch.ones_like(x)]
    S = [torch.zeros_like(x)]
    for _ in range(1, lmax + 1):
        cp, sp = C[-1], S[-1]
        C.append(x * cp - y * sp)
        S.append(y * cp + x * sp)

    # Reduced unsigned associated Legendre polynomials P_bar_l^m(z) = P_l^m(z) / (1 - z^2)^(m/2)
    P: dict[tuple[int, int], torch.Tensor] = {}
    for m in range(lmax + 1):
        double_fact = 1.0
        for k in range(1, 2 * m, 2):
            double_fact *= float(k)
        P[(m, m)] = torch.full_like(z, double_fact)
        if m + 1 <= lmax:
            P[(m + 1, m)] = float(2 * m + 1) * z * P[(m, m)]
        for l in range(m + 2, lmax + 1):
            P[(l, m)] = (float(2 * l - 1) * z * P[(l - 1, m)] - float(l + m - 1) * P[(l - 2, m)]) / float(l - m)

    nz_1d = nonzero.squeeze(-1)
    sqrt2 = math.sqrt(2.0)
    cols: list[torch.Tensor] = []
    for l in range(lmax + 1):
        sl_scale = _norm_scale(l, normalization)
        for m in range(-l, l + 1):
            am = abs(m)
            n_lm = sl_scale * math.sqrt(
                (2.0 * l + 1.0) / (4.0 * math.pi) * math.factorial(l - am) / math.factorial(l + am)
            )
            if m == 0:
                val = n_lm * P[(l, 0)]
            elif m > 0:
                val = (sqrt2 * n_lm) * P[(l, am)] * C[am]
            else:
                val = (sqrt2 * n_lm) * P[(l, am)] * S[am]
            if l > 0:
                val = torch.where(nz_1d, val, torch.zeros_like(val))
            cols.append(val)

    return torch.stack(cols, dim=-1).to(out_dtype).contiguous()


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


def _wigner_d_single(l: int, alpha: float, beta: float, gamma: float) -> torch.Tensor:
    dim = 2 * l + 1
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
    U = _complex_to_real_U(l)
    Xy = (U @ (1j * Jy.T) @ U.conj().T).real
    Xz = (U @ (1j * Jz.T) @ U.conj().T).real
    return torch.linalg.matrix_exp(alpha * Xz) @ torch.linalg.matrix_exp(beta * Xy) @ torch.linalg.matrix_exp(gamma * Xz)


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
    # Include poles and axes
    vecs[0] = torch.tensor([0.0, 0.0, 2.5], dtype=torch.float64)
    vecs[1] = torch.tensor([0.0, 0.0, -3.0], dtype=torch.float64)
    vecs[2] = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)

    # 1. Unsold's addition theorem for all 3 normalizations up to lmax=6
    for norm_mode in ("integral", "component", "norm"):
        sh = spherical_harmonics_3d_oracle(vecs, lmax=6, normalization=norm_mode)
        for l in range(7):
            sl = slice(l * l, (l + 1) * (l + 1))
            sq_sum = (sh[:, sl] ** 2).sum(dim=-1)
            expected = (2 * l + 1) / (4.0 * math.pi) if norm_mode == "integral" else (float(2 * l + 1) if norm_mode == "component" else 1.0)
            err = (sq_sum - expected).abs().max().item()
            assert err < 1e-13, f"Unsold theorem failed for {norm_mode}, l={l}: err={err}"

    # 2. Exact S^2 orthonormality via Gauss-Legendre x uniform-phi quadrature (exact up to deg 2*6=12)
    n_theta, n_phi = 10, 20
    mu, w_mu = _gauss_legendre_nodes_weights(n_theta)
    sin_t = torch.sqrt((1.0 - mu * mu).clamp_min(0.0))
    phi = torch.arange(n_phi, dtype=torch.float64) * (2.0 * math.pi / n_phi)
    w_phi = 2.0 * math.pi / n_phi
    grid_x = (sin_t.unsqueeze(1) * torch.cos(phi).unsqueeze(0)).reshape(-1)
    grid_y = (sin_t.unsqueeze(1) * torch.sin(phi).unsqueeze(0)).reshape(-1)
    grid_z = mu.unsqueeze(1).expand(n_theta, n_phi).reshape(-1)
    grid_w = (w_mu.unsqueeze(1).expand(n_theta, n_phi) * w_phi).reshape(-1)
    sh_grid = spherical_harmonics_3d_oracle(torch.stack((grid_x, grid_y, grid_z), dim=-1), lmax=6, normalization="integral")
    gram = (sh_grid * grid_w.unsqueeze(-1)).T @ sh_grid
    ortho_err = (gram - torch.eye(49, dtype=torch.float64)).abs().max().item()
    assert ortho_err < 1e-13, f"S^2 orthonormality failed: err={ortho_err}"

    # 3. Exact SO(3) rotation equivariance Y_l(R r) == D^(l)(R) Y_l(r) for l=0..6
    a, b, c = 0.65, 1.37, -1.92
    Rz = lambda t: torch.tensor([[math.cos(t), -math.sin(t), 0.0], [math.sin(t), math.cos(t), 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    Ry = lambda t: torch.tensor([[math.cos(t), 0.0, math.sin(t)], [0.0, 1.0, 0.0], [-math.sin(t), 0.0, math.cos(t)]], dtype=torch.float64)
    R = Rz(a) @ Ry(b) @ Rz(c)
    sh_orig = spherical_harmonics_3d_oracle(vecs, lmax=6, normalization="integral")
    sh_rot = spherical_harmonics_3d_oracle(vecs @ R.T, lmax=6, normalization="integral")
    for l in range(7):
        D_l = _wigner_d_single(l, a, b, c)
        sl = slice(l * l, (l + 1) * (l + 1))
        err = (sh_rot[:, sl] - sh_orig[:, sl] @ D_l.T).abs().max().item()
        assert err < 1e-12, f"SO(3) equivariance failed at l={l}: err={err}"

    # 4. Parity inversion Y_l(-r) = (-1)^l Y_l(r) and zero vector handling
    sh_neg = spherical_harmonics_3d_oracle(-vecs, lmax=6, normalization="integral")
    for l in range(7):
        sl = slice(l * l, (l + 1) * (l + 1))
        err = (sh_neg[:, sl] - ((-1.0) ** l) * sh_orig[:, sl]).abs().max().item()
        assert err < 1e-13, f"Parity check failed at l={l}: err={err}"
    sh_zero = spherical_harmonics_3d_oracle(torch.zeros((2, 3), dtype=torch.float64), lmax=4, normalization="integral")
    assert abs(sh_zero[0, 0].item() - 1.0 / math.sqrt(4.0 * math.pi)) < 1e-14
    assert sh_zero[:, 1:].abs().max().item() == 0.0

    # 5. Gradcheck including z-axis pole (0, 0, 1.5)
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
