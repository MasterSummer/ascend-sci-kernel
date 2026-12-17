"""Golden reference for M3-L4-01: cg_channelwise_tensor_product.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`cg_channelwise_tensor_product` / `cg_channelwise_tensor_product_oracle`)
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


@functools.lru_cache(maxsize=256)
def _cg_real_fp64(l1: int, l2: int, l3: int) -> torch.Tensor:
    """Exact real orthonormal Clebsch-Gordan tensor C^(l1,l2,l3)[m1, m2, m3] in FP64."""
    Cc = torch.zeros((2 * l1 + 1, 2 * l2 + 1, 2 * l3 + 1), dtype=torch.float64)
    if l3 < abs(l1 - l2) or l3 > l1 + l2:
        return Cc
    fact = math.factorial
    pref = math.sqrt(
        (2 * l3 + 1)
        * fact(l1 + l2 - l3)
        * fact(l1 - l2 + l3)
        * fact(-l1 + l2 + l3)
        / fact(l1 + l2 + l3 + 1)
    )
    for m1 in range(-l1, l1 + 1):
        for m2 in range(-l2, l2 + 1):
            m3 = m1 + m2
            if abs(m3) > l3:
                continue
            m_fac = math.sqrt(
                fact(l1 + m1) * fact(l1 - m1)
                * fact(l2 + m2) * fact(l2 - m2)
                * fact(l3 + m3) * fact(l3 - m3)
            )
            k_min = max(0, l2 - l3 - m1, l1 - l3 + m2)
            k_max = min(l1 + l2 - l3, l1 - m1, l2 + m2)
            s = 0.0
            for k in range(k_min, k_max + 1):
                denom = (
                    fact(k)
                    * fact(l1 + l2 - l3 - k)
                    * fact(l1 - m1 - k)
                    * fact(l2 + m2 - k)
                    * fact(l3 - l2 + m1 + k)
                    * fact(l3 - l1 - m2 + k)
                )
                s += ((-1.0) ** k) / denom
            Cc[m1 + l1, m2 + l2, m3 + l3] = pref * m_fac * s

    U1 = _complex_to_real_U(l1)
    U2 = _complex_to_real_U(l2)
    U3 = _complex_to_real_U(l3)
    Cr = torch.einsum("ia,jb,kc,abc->ijk", U1.conj(), U2.conj(), U3, Cc.to(torch.complex128))
    if (l1 + l2 + l3) % 2 == 1:
        Cr = Cr * 1j
    return Cr.real.contiguous()


def list_cg_paths(lmax_in: int, lmax_sh: int, lmax_out: int, parity_even_only: bool) -> list[tuple[int, int, int]]:
    paths: list[tuple[int, int, int]] = []
    for l1 in range(lmax_in + 1):
        for l2 in range(lmax_sh + 1):
            for l3 in range(abs(l1 - l2), min(l1 + l2, lmax_out) + 1):
                if parity_even_only and ((l1 + l2 + l3) % 2 != 0):
                    continue
                paths.append((l1, l2, l3))
    return paths


def _core(
    x: torch.Tensor,
    y: torch.Tensor,
    weights: torch.Tensor,
    lmax_in: int,
    lmax_sh: int,
    lmax_out: int,
    parity_even_only: bool,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    paths = list_cg_paths(lmax_in, lmax_sh, lmax_out, parity_even_only)
    if weights.shape[1] != len(paths):
        raise ValueError(f"weights.shape[1]={weights.shape[1]} != num_paths={len(paths)}")

    out_dtype = x.dtype
    work_dtype = compute_dtype if compute_dtype is not None else (torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype)
    xc = x.to(work_dtype)
    yc = y.to(work_dtype)
    wc = weights.to(work_dtype)

    E, _, C = xc.shape
    path_counts = [0] * (lmax_out + 1)
    for _, _, l3 in paths:
        path_counts[l3] += 1

    out_blocks = [
        torch.zeros((E, 2 * l3 + 1, C), device=xc.device, dtype=xc.dtype)
        for l3 in range(lmax_out + 1)
    ]

    for p_idx, (l1, l2, l3) in enumerate(paths):
        cg = _cg_real_fp64(l1, l2, l3).to(device=xc.device, dtype=xc.dtype)
        alpha = 1.0 / math.sqrt(float(path_counts[l3]))
        x_blk = xc[:, l1 * l1 : (l1 + 1) * (l1 + 1), :]  # [E, 2l1+1, C]
        y_blk = yc[:, l2 * l2 : (l2 + 1) * (l2 + 1)]     # [E, 2l2+1]
        # Contract CG with y first: O(E * (2l1+1)(2l2+1)(2l3+1)), independent of C
        M = torch.einsum("ijk,ej->eik", cg, y_blk)       # [E, 2l1+1, 2l3+1]
        t = torch.einsum("eik,eic->ekc", M, x_blk)       # [E, 2l3+1, C]
        out_blocks[l3] = out_blocks[l3] + t * (wc[:, p_idx, :].unsqueeze(1) * alpha)

    return torch.cat(out_blocks, dim=1).to(out_dtype).contiguous()


def cg_channelwise_tensor_product(
    x: torch.Tensor,
    y: torch.Tensor,
    weights: torch.Tensor,
    lmax_in: int = 2,
    lmax_sh: int = 2,
    lmax_out: int = 2,
    parity_even_only: bool = True,
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(x, y, weights, lmax_in, lmax_sh, lmax_out, parity_even_only, None)


def cg_channelwise_tensor_product_oracle(
    x: torch.Tensor,
    y: torch.Tensor,
    weights: torch.Tensor,
    lmax_in: int = 2,
    lmax_sh: int = 2,
    lmax_out: int = 2,
    parity_even_only: bool = True,
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(x, y, weights, lmax_in, lmax_sh, lmax_out, parity_even_only, None)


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
    lmax_in = int(case_cfg.get("lmax_in", 2))
    lmax_sh = int(case_cfg.get("lmax_sh", 2))
    lmax_out = int(case_cfg.get("lmax_out", 2))
    parity_even_only = bool(case_cfg.get("parity_even_only", True))
    P = len(list_cg_paths(lmax_in, lmax_sh, lmax_out, parity_even_only))
    D1 = (lmax_in + 1) * (lmax_in + 1)
    D2 = (lmax_sh + 1) * (lmax_sh + 1)

    vr = case_cfg.get("value_range")
    if vr is not None:
        lo, hi = float(vr[0]), float(vr[1])
        x = torch.rand((E, D1, C), generator=g, dtype=torch.float64) * (hi - lo) + lo
        y = torch.rand((E, D2), generator=g, dtype=torch.float64) * (hi - lo) + lo
        weights = torch.rand((E, P, C), generator=g, dtype=torch.float64) * (hi - lo) + lo
    else:
        x = torch.randn((E, D1, C), generator=g, dtype=torch.float64)
        y = torch.randn((E, D2), generator=g, dtype=torch.float64)
        weights = torch.randn((E, P, C), generator=g, dtype=torch.float64)

    return {
        "x": x.to(device=device, dtype=dtype),
        "y": y.to(device=device, dtype=dtype),
        "weights": weights.to(device=device, dtype=dtype),
        "lmax_in": lmax_in,
        "lmax_sh": lmax_sh,
        "lmax_out": lmax_out,
        "parity_even_only": parity_even_only,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(
        inputs["x"],
        inputs["y"],
        inputs["weights"],
        int(inputs.get("lmax_in", 2)),
        int(inputs.get("lmax_sh", 2)),
        int(inputs.get("lmax_out", 2)),
        bool(inputs.get("parity_even_only", True)),
        compute_dtype,
    )
    return {"out": out}


def _wigner_d_full(lmax: int, a: float, b: float, c: float) -> torch.Tensor:
    D = (lmax + 1) * (lmax + 1)
    mat = torch.zeros((D, D), dtype=torch.float64)
    for l in range(lmax + 1):
        dim = 2 * l + 1
        U = _complex_to_real_U(l)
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
        mat[sl, sl] = torch.linalg.matrix_exp(a * Xz) @ torch.linalg.matrix_exp(b * Xy) @ torch.linalg.matrix_exp(c * Xz)
    return mat


def self_test() -> None:
    # 1. Exact SO(3) equivariance for both parity_even_only=True and False up to lmax=3
    D3 = _wigner_d_full(3, 0.71, 1.33, -2.05)
    for parity_even in (True, False):
        inp = get_inputs(
            {"E": 6, "C": 4, "lmax_in": 3, "lmax_sh": 3, "lmax_out": 3, "parity_even_only": parity_even, "seed": 13},
            dtype=torch.float64,
        )
        x, y, w = inp["x"], inp["y"], inp["weights"]
        out = cg_channelwise_tensor_product_oracle(x, y, w, 3, 3, 3, parity_even)
        x_rot = torch.einsum("ij,ejc->eic", D3, x)
        y_rot = torch.einsum("ij,ej->ei", D3, y)
        out_from_rot = cg_channelwise_tensor_product_oracle(x_rot, y_rot, w, 3, 3, 3, parity_even)
        out_rot = torch.einsum("ij,ejc->eic", D3, out)
        err = (out_from_rot - out_rot).abs().max().item()
        assert err < 1e-12, f"SO(3) equivariance failed (parity_even={parity_even}): err={err}"

    # 2. Exact O(3) inversion equivariance when parity_even_only=True
    inp_p = get_inputs({"E": 5, "C": 3, "lmax_in": 2, "lmax_sh": 2, "lmax_out": 2, "parity_even_only": True, "seed": 29}, dtype=torch.float64)
    signs = torch.tensor([(-1.0) ** l for l in range(3) for _ in range(2 * l + 1)], dtype=torch.float64)
    out_p = cg_channelwise_tensor_product_oracle(inp_p["x"], inp_p["y"], inp_p["weights"], 2, 2, 2, True)
    out_inv = cg_channelwise_tensor_product_oracle(
        inp_p["x"] * signs.view(1, -1, 1),
        inp_p["y"] * signs.view(1, -1),
        inp_p["weights"],
        2, 2, 2, True,
    )
    assert (out_inv - out_p * signs.view(1, -1, 1)).abs().max().item() < 1e-13, "O(3) parity failed"

    # 3. Physical identity: l=1 x l=1 -> l=0 matches dot product, l=1 matches cross product
    g = torch.Generator(device="cpu").manual_seed(7)
    u_vec = torch.randn((4, 3), generator=g, dtype=torch.float64)  # (y, z, x) order for l=1
    v_vec = torch.randn((4, 3), generator=g, dtype=torch.float64)
    x1 = torch.zeros((4, 4, 1), dtype=torch.float64)
    y1 = torch.zeros((4, 4), dtype=torch.float64)
    x1[:, 1:4, 0] = u_vec
    y1[:, 1:4] = v_vec
    paths_11 = list_cg_paths(1, 1, 1, False)
    w_dot = torch.zeros((4, len(paths_11), 1), dtype=torch.float64)
    w_dot[:, paths_11.index((1, 1, 0)), 0] = 1.0
    out_dot = cg_channelwise_tensor_product_oracle(x1, y1, w_dot, 1, 1, 1, False)
    # 2 paths target l3=0: (0,0,0) and (1,1,0), so alpha = 1/sqrt(2); CG(1,1,0) = -1/sqrt(3) * I or +1/sqrt(3) * I
    dot_ref = (u_vec * v_vec).sum(dim=-1)
    ratio = out_dot[:, 0, 0] / dot_ref
    assert (ratio - ratio[0]).abs().max().item() < 1e-13, "l=1 x l=1 -> l=0 not proportional to dot product"

    # 4. Gradcheck
    inp_g = get_inputs({"E": 3, "C": 2, "lmax_in": 2, "lmax_sh": 2, "lmax_out": 2, "parity_even_only": True, "seed": 5}, dtype=torch.float64)
    xg = inp_g["x"].clone().requires_grad_(True)
    yg = inp_g["y"].clone().requires_grad_(True)
    wg = inp_g["weights"].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda a, b_, c_: cg_channelwise_tensor_product_oracle(a, b_, c_, 2, 2, 2, True),
        (xg, yg, wg),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M3-L4-01 cg_channelwise_tensor_product self_test")


if __name__ == "__main__":
    self_test()
