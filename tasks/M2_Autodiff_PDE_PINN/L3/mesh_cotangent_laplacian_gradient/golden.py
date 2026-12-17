"""Golden reference for M2-L3-06: mesh_cotangent_laplacian_gradient.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Implements Discrete Exterior Calculus (DEC) per-face gradient and cotangent
Laplace-Beltrami operator on unstructured 3D triangle meshes.
"""

from __future__ import annotations

import math
from typing import Any

import torch


def _core(
    verts_in: torch.Tensor,
    faces: torch.Tensor,
    u_in: torch.Tensor,
    eps: float,
    compute_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_dtype = u_in.dtype
    if compute_dtype is not None:
        verts = verts_in.to(compute_dtype)
        u = u_in.to(compute_dtype)
    else:
        verts = verts_in
        u = u_in

    f0 = faces[:, 0]
    f1 = faces[:, 1]
    f2 = faces[:, 2]

    v0 = verts[f0]  # [F, 3]
    v1 = verts[f1]
    v2 = verts[f2]

    e01 = v1 - v0
    e02 = v2 - v0
    e12 = v2 - v1
    e20 = v0 - v2

    cross_n = torch.linalg.cross(e01, e02, dim=-1)  # [F, 3]
    dbl_area = torch.linalg.norm(cross_n, dim=-1, keepdim=True)  # [F, 1]
    denom = dbl_area + float(eps)
    n_hat = cross_n / denom  # [F, 3]

    # Per-face discrete gradient: [F, C, 3]
    u0 = u[f0]  # [F, C]
    u1 = u[f1]
    u2 = u[f2]
    n_cross_e20 = torch.linalg.cross(n_hat, e20, dim=-1)  # [F, 3]
    n_cross_e01 = torch.linalg.cross(n_hat, e01, dim=-1)  # [F, 3]
    grad_u = (
        (u1 - u0).unsqueeze(-1) * n_cross_e20.unsqueeze(1)
        + (u2 - u0).unsqueeze(-1) * n_cross_e01.unsqueeze(1)
    ) / denom.unsqueeze(-1)

    # Cotangents of angles opposite to edges (1,2), (2,0), (0,1)
    cot0 = (e01 * e02).sum(dim=-1, keepdim=True) / denom  # angle at v0 -> edge (1, 2)
    cot1 = (e12 * (-e01)).sum(dim=-1, keepdim=True) / denom  # angle at v1 -> edge (2, 0)
    cot2 = ((-e02) * (-e12)).sum(dim=-1, keepdim=True) / denom  # angle at v2 -> edge (0, 1)

    w12 = 0.5 * cot0
    w20 = 0.5 * cot1
    w01 = 0.5 * cot2

    c0 = w01 * (u1 - u0) + w20 * (u2 - u0)
    c1 = w12 * (u2 - u1) + w01 * (u0 - u1)
    c2 = w20 * (u0 - u2) + w12 * (u1 - u2)

    num_verts = verts.shape[0]
    lap_num = torch.zeros_like(u)
    lap_num = lap_num.index_add(0, f0, c0)
    lap_num = lap_num.index_add(0, f1, c1)
    lap_num = lap_num.index_add(0, f2, c2)

    # Barycentric vertex area mass M_v = (1/3) * sum_{f ni v} A_f = (1/6) * sum dbl_area
    area_third = (dbl_area / 6.0).squeeze(-1)  # [F]
    mass = torch.zeros((num_verts,), device=verts.device, dtype=verts.dtype)
    mass = mass.index_add(0, f0, area_third)
    mass = mass.index_add(0, f1, area_third)
    mass = mass.index_add(0, f2, area_third)

    lap_u = lap_num / (mass.unsqueeze(-1) + float(eps))
    return grad_u.to(out_dtype).contiguous(), lap_u.to(out_dtype).contiguous()


def mesh_cotangent_laplacian_gradient(
    verts: torch.Tensor,
    faces: torch.Tensor,
    u: torch.Tensor,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Plain CANN-Bench golden."""
    return _core(verts, faces, u, eps, None)


def mesh_cotangent_laplacian_gradient_oracle(
    verts: torch.Tensor,
    faces: torch.Tensor,
    u: torch.Tensor,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(verts, faces, u, eps, None)


def _build_grid_surface_mesh(
    grid_m: int,
    grid_n: int,
    curvature: float,
    jitter: float,
    g: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a guaranteed non-degenerate curved 3D triangle mesh from a grid_m x grid_n grid."""
    ys = torch.linspace(0.0, float(grid_m - 1) * 0.25, grid_m, dtype=torch.float64)
    xs = torch.linspace(0.0, float(grid_n - 1) * 0.25, grid_n, dtype=torch.float64)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    if jitter > 0.0:
        xx = xx + (torch.rand(xx.shape, generator=g, dtype=torch.float64) - 0.5) * (0.25 * jitter)
        yy = yy + (torch.rand(yy.shape, generator=g, dtype=torch.float64) - 0.5) * (0.25 * jitter)
    zz = curvature * torch.sin(xx * 0.7) * torch.cos(yy * 0.7)
    verts = torch.stack((xx.reshape(-1), yy.reshape(-1), zz.reshape(-1)), dim=-1)

    i_idx = torch.arange(grid_m - 1, dtype=torch.int64).unsqueeze(1)
    j_idx = torch.arange(grid_n - 1, dtype=torch.int64).unsqueeze(0)
    v00 = (i_idx * grid_n + j_idx).reshape(-1)
    v01 = v00 + 1
    v10 = v00 + grid_n
    v11 = v10 + 1
    t1 = torch.stack((v00, v01, v11), dim=-1)
    t2 = torch.stack((v00, v11, v10), dim=-1)
    faces = torch.cat((t1, t2), dim=0)
    return verts, faces


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))
    grid_m = int(case_cfg["grid_m"])
    grid_n = int(case_cfg["grid_n"])
    C = int(case_cfg.get("C", 1))
    curvature = float(case_cfg.get("curvature", 0.3))
    jitter = float(case_cfg.get("jitter", 0.15))
    eps = float(case_cfg.get("eps", 1e-8))
    vr = case_cfg.get("value_range", [-1.0, 1.0])
    lo, hi = float(vr[0]), float(vr[1])

    verts64, faces = _build_grid_surface_mesh(grid_m, grid_n, curvature, jitter, g)
    V = verts64.shape[0]
    u64 = torch.rand((V, C), generator=g, dtype=torch.float64) * (hi - lo) + lo
    return {
        "verts": verts64.to(device=device, dtype=dtype),
        "faces": faces.to(device=device, dtype=torch.int64),
        "u": u64.to(device=device, dtype=dtype),
        "eps": eps,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    grad_u, lap_u = _core(
        inputs["verts"],
        inputs["faces"],
        inputs["u"],
        float(inputs.get("eps", 1e-8)),
        compute_dtype,
    )
    return {"grad_u": grad_u, "lap_u": lap_u}


def self_test() -> None:
    # 1. Exact analytical check on flat 2D uniform grid (z=0):
    #    - linear function u = 2x - 3y + 5 -> grad_u == (2, -3, 0), interior lap_u == 0
    #    - quadratic function u = x^2 + y^2 -> interior lap_u == 4.0
    m, n = 9, 11
    g = torch.Generator(device="cpu").manual_seed(0)
    verts, faces = _build_grid_surface_mesh(m, n, curvature=0.0, jitter=0.0, g=g)
    x, y = verts[:, 0], verts[:, 1]
    u_lin = (2.0 * x - 3.0 * y + 5.0).unsqueeze(-1)
    u_quad = (x * x + y * y).unsqueeze(-1)
    u = torch.cat((u_lin, u_quad), dim=1)  # [V, 2]

    grad_u, lap_u = mesh_cotangent_laplacian_gradient_oracle(verts, faces, u, eps=0.0)
    expected_grad_lin = torch.tensor([2.0, -3.0, 0.0], dtype=torch.float64).view(1, 3)
    assert (grad_u[:, 0, :] - expected_grad_lin).abs().max().item() < 1e-12

    lap_grid = lap_u.view(m, n, 2)
    interior_lin = lap_grid[1:-1, 1:-1, 0]
    interior_quad = lap_grid[1:-1, 1:-1, 1]
    assert interior_lin.abs().max().item() < 1e-11, f"Linear Laplacian error: {interior_lin.abs().max().item()}"
    assert (interior_quad - 4.0).abs().max().item() < 1e-11, (
        f"Quadratic Laplacian error: {(interior_quad - 4.0).abs().max().item()}"
    )

    # 2. Gradcheck wrt u on a curved mesh
    cfg_gc = {"grid_m": 4, "grid_n": 4, "C": 2, "curvature": 0.4, "jitter": 0.1, "eps": 1e-8, "seed": 41}
    inp_gc = get_inputs(cfg_gc, dtype=torch.float64)
    u_req = inp_gc["u"].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda u_: mesh_cotangent_laplacian_gradient_oracle(inp_gc["verts"], inp_gc["faces"], u_, eps=1e-8),
        (u_req,),
        eps=1e-6,
        atol=1e-5,
    )
    print("[PASS] M2-L3-06 mesh_cotangent_laplacian_gradient self_test")


if __name__ == "__main__":
    self_test()
