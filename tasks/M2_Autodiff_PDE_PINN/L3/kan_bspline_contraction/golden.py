"""Golden reference for M2-L3-13: kan_bspline_contraction (v1.1 source-grounded).

Upstream provenance:
  - Repo:    KindXiaoming/pykan
  - Commit:  ecde4ec3274d3bef1ad737479cf126aed38ab530
  - Files:   kan/spline.py, kan/KANLayer.py
  - Symbols: B_batch, coef2curve, extend_grid, KANLayer.forward
  - License: MIT

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Line-by-line extraction of Cox-de Boor B-spline recursion (B_batch), curve evaluation
(coef2curve), and KANLayer.forward residual + masked contraction over in_dim.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


def _extend_grid(grid: torch.Tensor, k_extend: int = 0) -> torch.Tensor:
    """Faithful extraction of KindXiaoming/pykan kan/spline.py:extend_grid."""
    h = (grid[:, [-1]] - grid[:, [0]]) / (grid.shape[1] - 1)
    for _ in range(k_extend):
        grid = torch.cat([grid[:, [0]] - h, grid], dim=1)
        grid = torch.cat([grid, grid[:, [-1]] + h], dim=1)
    return grid


def _b_batch(x: torch.Tensor, grid: torch.Tensor, k: int = 0) -> torch.Tensor:
    """Faithful extraction of KindXiaoming/pykan kan/spline.py:B_batch (Cox-de Boor recursion)."""
    x_exp = x.unsqueeze(dim=2)
    grid_exp = grid.unsqueeze(dim=0)

    if k == 0:
        value = ((x_exp >= grid_exp[:, :, :-1]) * (x_exp < grid_exp[:, :, 1:])).to(x.dtype)
    else:
        b_km1 = _b_batch(x_exp[:, :, 0], grid=grid_exp[0], k=k - 1)
        value = (
            (x_exp - grid_exp[:, :, : -(k + 1)])
            / (grid_exp[:, :, k:-1] - grid_exp[:, :, : -(k + 1)])
            * b_km1[:, :, :-1]
            + (grid_exp[:, :, k + 1 :] - x_exp)
            / (grid_exp[:, :, k + 1 :] - grid_exp[:, :, 1:(-k)])
            * b_km1[:, :, 1:]
        )

    # in case grid is degenerate
    value = torch.nan_to_num(value)
    return value


def _coef2curve(
    x_eval: torch.Tensor,
    grid: torch.Tensor,
    coef: torch.Tensor,
    k: int,
) -> torch.Tensor:
    """Faithful extraction of KindXiaoming/pykan kan/spline.py:coef2curve."""
    b_splines = _b_batch(x_eval, grid, k=k)
    return torch.einsum("ijk,jlk->ijl", b_splines, coef)


def _base_act(x: torch.Tensor, base_fun: str) -> torch.Tensor:
    if base_fun == "silu":
        return F.silu(x)
    if base_fun == "tanh":
        return torch.tanh(x)
    if base_fun == "identity":
        return x
    raise ValueError(f"Unsupported base_fun: {base_fun!r}")


def _core(
    x_in: torch.Tensor,
    grid_in: torch.Tensor,
    coef_in: torch.Tensor,
    scale_base_in: torch.Tensor,
    scale_sp_in: torch.Tensor,
    mask_in: torch.Tensor,
    k: int,
    base_fun: str,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    out_dtype = x_in.dtype
    if compute_dtype is not None:
        x = x_in.to(compute_dtype)
        grid = grid_in.to(compute_dtype)
        coef = coef_in.to(compute_dtype)
        scale_base = scale_base_in.to(compute_dtype)
        scale_sp = scale_sp_in.to(compute_dtype)
        mask = mask_in.to(compute_dtype)
    else:
        x, grid, coef = x_in, grid_in, coef_in
        scale_base, scale_sp, mask = scale_base_in, scale_sp_in, mask_in

    # Faithful extraction of KindXiaoming/pykan kan/KANLayer.py:KANLayer.forward
    base = _base_act(x, base_fun)  # (batch, in_dim)
    y = _coef2curve(x_eval=x, grid=grid, coef=coef, k=int(k))  # (batch, in_dim, out_dim)
    y = scale_base[None, :, :] * base[:, :, None] + scale_sp[None, :, :] * y
    y = mask[None, :, :] * y
    y = torch.sum(y, dim=1)  # (batch, out_dim)
    return y.to(out_dtype).contiguous()


def kan_bspline_contraction(
    x: torch.Tensor,
    grid: torch.Tensor,
    coef: torch.Tensor,
    scale_base: torch.Tensor,
    scale_sp: torch.Tensor,
    mask: torch.Tensor,
    k: int = 3,
    base_fun: str = "silu",
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(x, grid, coef, scale_base, scale_sp, mask, k, base_fun, None)


def kan_bspline_contraction_oracle(
    x: torch.Tensor,
    grid: torch.Tensor,
    coef: torch.Tensor,
    scale_base: torch.Tensor,
    scale_sp: torch.Tensor,
    mask: torch.Tensor,
    k: int = 3,
    base_fun: str = "silu",
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(x, grid, coef, scale_base, scale_sp, mask, k, base_fun, None)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))
    B = int(case_cfg["B"])
    in_dim = int(case_cfg["in_dim"])
    out_dim = int(case_cfg["out_dim"])
    G = int(case_cfg["G"])
    k = int(case_cfg.get("k", 3))
    base_fun = str(case_cfg.get("base_fun", "silu"))
    vr = case_cfg.get("value_range", [-1.0, 1.0])
    lo, hi = float(vr[0]), float(vr[1])
    grid_lo = float(case_cfg.get("grid_lo", -1.0))
    grid_hi = float(case_cfg.get("grid_hi", 1.0))
    nonuniform = bool(case_cfg.get("nonuniform_grid", False))
    sparsity = float(case_cfg.get("mask_sparsity", 0.0))

    x = (torch.rand((B, in_dim), generator=g, dtype=torch.float64) * (hi - lo) + lo).to(device=device, dtype=dtype)

    if nonuniform:
        # Strictly monotonic per-dimension adaptive grid (emulating update_grid_from_samples)
        gaps = torch.rand((in_dim, G), generator=g, dtype=torch.float64) * 0.6 + 0.7
        cdf = torch.cumsum(gaps, dim=1)
        cdf = cdf / cdf[:, -1:]
        zeros = torch.zeros((in_dim, 1), dtype=torch.float64)
        base_grid = grid_lo + (grid_hi - grid_lo) * torch.cat([zeros, cdf], dim=1)
    else:
        base_grid = (
            torch.linspace(grid_lo, grid_hi, steps=G + 1, dtype=torch.float64)[None, :]
            .expand(in_dim, G + 1)
            .contiguous()
        )
    grid = _extend_grid(base_grid, k_extend=k).to(device=device, dtype=dtype)

    n_coef = G + k
    inv_sqrt_in = 1.0 / math.sqrt(in_dim)
    coef = (torch.randn((in_dim, out_dim, n_coef), generator=g, dtype=torch.float64) * 0.3).to(
        device=device, dtype=dtype
    )
    scale_base = ((torch.rand((in_dim, out_dim), generator=g, dtype=torch.float64) * 2.0 - 1.0) * inv_sqrt_in).to(
        device=device, dtype=dtype
    )
    scale_sp = (torch.randn((in_dim, out_dim), generator=g, dtype=torch.float64) * inv_sqrt_in).to(
        device=device, dtype=dtype
    )
    if sparsity > 0.0:
        mask = (torch.rand((in_dim, out_dim), generator=g, dtype=torch.float64) >= sparsity).to(
            device=device, dtype=dtype
        )
    else:
        mask = torch.ones((in_dim, out_dim), device=device, dtype=dtype)

    return {
        "x": x,
        "grid": grid,
        "coef": coef,
        "scale_base": scale_base,
        "scale_sp": scale_sp,
        "mask": mask,
        "k": k,
        "base_fun": base_fun,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    y = _core(
        inputs["x"],
        inputs["grid"],
        inputs["coef"],
        inputs["scale_base"],
        inputs["scale_sp"],
        inputs["mask"],
        int(inputs.get("k", 3)),
        str(inputs.get("base_fun", "silu")),
        compute_dtype,
    )
    return {"y": y}


def _scalar_cox_de_boor(x_val: float, knots: list[float], i: int, k: int) -> float:
    if k == 0:
        return 1.0 if (knots[i] <= x_val < knots[i + 1]) else 0.0
    d1 = knots[i + k] - knots[i]
    d2 = knots[i + k + 1] - knots[i + 1]
    t1 = ((x_val - knots[i]) / d1 * _scalar_cox_de_boor(x_val, knots, i, k - 1)) if d1 != 0.0 else 0.0
    t2 = ((knots[i + k + 1] - x_val) / d2 * _scalar_cox_de_boor(x_val, knots, i + 1, k - 1)) if d2 != 0.0 else 0.0
    return t1 + t2


def self_test() -> None:
    # 1. Partition of unity: sum_m B_{m,k}(x) == 1 on interior [grid_lo, grid_hi) for all k in {1, 2, 3, 4}
    for k in (1, 2, 3, 4):
        cfg = {
            "B": 16,
            "in_dim": 5,
            "out_dim": 4,
            "G": 6,
            "k": k,
            "base_fun": "silu",
            "value_range": [-0.95, 0.95],
            "nonuniform_grid": True,
            "seed": 50 + k,
        }
        inp = get_inputs(cfg, dtype=torch.float64)
        B_mat = _b_batch(inp["x"], inp["grid"], k=k)
        pou_err = (B_mat.sum(dim=-1) - 1.0).abs().max().item()
        assert pou_err < 1e-13, f"Partition of unity failed for k={k}: max_err={pou_err}"

        # With coef=1, scale_base=0, scale_sp=1, mask=1 -> output must equal in_dim identically
        y_const = kan_bspline_contraction_oracle(
            inp["x"],
            inp["grid"],
            torch.ones_like(inp["coef"]),
            torch.zeros_like(inp["scale_base"]),
            torch.ones_like(inp["scale_sp"]),
            torch.ones_like(inp["mask"]),
            k=k,
            base_fun="silu",
        )
        const_err = (y_const - float(cfg["in_dim"])).abs().max().item()
        assert const_err < 1e-13, f"Constant spline reproduction failed for k={k}: err={const_err}"

    # 2. Verify against independent scalar Cox-de Boor recursion on non-uniform grid
    cfg_sc = {"B": 4, "in_dim": 3, "out_dim": 2, "G": 5, "k": 3, "nonuniform_grid": True, "seed": 61}
    inp_sc = get_inputs(cfg_sc, dtype=torch.float64)
    B_vec = _b_batch(inp_sc["x"], inp_sc["grid"], k=3)
    for b in range(4):
        for d in range(3):
            knots = inp_sc["grid"][d].tolist()
            xv = float(inp_sc["x"][b, d].item())
            for m in range(B_vec.shape[2]):
                ref = _scalar_cox_de_boor(xv, knots, m, 3)
                assert abs(B_vec[b, d, m].item() - ref) < 1e-14

    # 3. Verify base_fun residual path + mask across all base_fun options
    for bf in ("silu", "tanh", "identity"):
        cfg_bf = {"B": 8, "in_dim": 4, "out_dim": 3, "G": 5, "k": 3, "base_fun": bf, "mask_sparsity": 0.4, "seed": 71}
        inp_bf = get_inputs(cfg_bf, dtype=torch.float64)
        y_base_only = kan_bspline_contraction_oracle(
            inp_bf["x"],
            inp_bf["grid"],
            inp_bf["coef"],
            inp_bf["scale_base"],
            torch.zeros_like(inp_bf["scale_sp"]),
            inp_bf["mask"],
            k=3,
            base_fun=bf,
        )
        ref_base = _base_act(inp_bf["x"], bf) @ (inp_bf["scale_base"] * inp_bf["mask"])
        assert (y_base_only - ref_base).abs().max().item() < 1e-14, f"Base path mismatch for {bf}"

    # 4. Autograd gradcheck w.r.t. (x, coef, scale_base, scale_sp)
    cfg_gc = {"B": 3, "in_dim": 2, "out_dim": 2, "G": 4, "k": 3, "value_range": [-0.8, 0.8], "seed": 81}
    inp_gc = get_inputs(cfg_gc, dtype=torch.float64)
    x_r = inp_gc["x"].clone().requires_grad_(True)
    coef_r = inp_gc["coef"].clone().requires_grad_(True)
    sb_r = inp_gc["scale_base"].clone().requires_grad_(True)
    ss_r = inp_gc["scale_sp"].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda xr, cr, sbr, ssr: kan_bspline_contraction_oracle(
            xr, inp_gc["grid"], cr, sbr, ssr, inp_gc["mask"], k=3, base_fun="silu"
        ),
        (x_r, coef_r, sb_r, ss_r),
        eps=1e-6,
        atol=1e-5,
    )
    print("[PASS] M2-L3-13 kan_bspline_contraction self_test")


if __name__ == "__main__":
    self_test()
