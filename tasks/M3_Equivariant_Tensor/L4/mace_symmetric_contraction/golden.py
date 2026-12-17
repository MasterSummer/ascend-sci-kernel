"""Golden reference for M3-L4-03: mace_symmetric_contraction.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`mace_symmetric_contraction` / `mace_symmetric_contraction_oracle`)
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


def list_mace_paths(
    lmax: int, lmax_out: int, correlation: int
) -> tuple[list[int], list[tuple[int, int, int]], list[tuple[int, int, int, int, int]]]:
    if lmax < 1 or lmax > 3:
        raise ValueError(f"lmax must be in [1, 3], got {lmax}")
    if lmax_out < 0 or lmax_out > lmax:
        raise ValueError(f"lmax_out must be in [0, lmax], got {lmax_out}")
    if correlation not in (2, 3):
        raise ValueError(f"correlation must be 2 or 3, got {correlation}")

    paths1 = list(range(lmax_out + 1))
    paths2: list[tuple[int, int, int]] = []
    for l1 in range(lmax + 1):
        for l2 in range(l1, lmax + 1):
            for l in range(abs(l1 - l2), min(l1 + l2, lmax_out) + 1):
                if (l1 + l2 + l) % 2 == 0:
                    paths2.append((l1, l2, l))

    paths3: list[tuple[int, int, int, int, int]] = []
    if correlation >= 3:
        for l1 in range(lmax + 1):
            for l2 in range(l1, lmax + 1):
                for l3 in range(l2, lmax + 1):
                    for l12 in range(abs(l1 - l2), l1 + l2 + 1):
                        if (l1 + l2 + l12) % 2 != 0:
                            continue
                        for l in range(abs(l12 - l3), min(l12 + l3, lmax_out) + 1):
                            if (l12 + l3 + l) % 2 == 0:
                                paths3.append((l1, l2, l12, l3, l))
    return paths1, paths2, paths3


def _core(
    node_feats: torch.Tensor,
    species_idx: torch.Tensor,
    weights: torch.Tensor,
    lmax: int,
    lmax_out: int,
    correlation: int,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    paths1, paths2, paths3 = list_mace_paths(lmax, lmax_out, correlation)
    p_total = len(paths1) + len(paths2) + len(paths3)
    if weights.shape[1] != p_total:
        raise ValueError(f"weights.shape[1]={weights.shape[1]} != P_total={p_total}")

    out_dtype = node_feats.dtype
    work_dtype = compute_dtype if compute_dtype is not None else (torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype)
    A = node_feats.to(work_dtype)
    W = weights.to(work_dtype)
    z = species_idx.to(torch.long)

    N, _, C = A.shape
    w_node = W.index_select(0, z)  # [N, P_total, C]

    # Count total active paths per output degree l for variance normalization
    path_counts = [0] * (lmax_out + 1)
    for l in paths1:
        path_counts[l] += 1
    for _, _, l in paths2:
        path_counts[l] += 1
    for _, _, _, _, l in paths3:
        path_counts[l] += 1
    alphas = [1.0 / math.sqrt(float(max(cnt, 1))) for cnt in path_counts]

    A_blocks = [A[:, l * l : (l + 1) * (l + 1), :] for l in range(lmax + 1)]
    out_blocks = [
        torch.zeros((N, 2 * l + 1, C), device=A.device, dtype=A.dtype)
        for l in range(lmax_out + 1)
    ]

    # nu = 1
    p_cursor = 0
    for l in paths1:
        out_blocks[l] = out_blocks[l] + A_blocks[l] * (w_node[:, p_cursor, :].unsqueeze(1) * alphas[l])
        p_cursor += 1

    # Precompute needed unique pairs (l1, l2, l12) shared between nu=2 and nu=3
    needed_pairs: set[tuple[int, int, int]] = set(paths2)
    for l1, l2, l12, _, _ in paths3:
        needed_pairs.add((l1, l2, l12))

    pair_cache: dict[tuple[int, int, int], torch.Tensor] = {}
    for l1, l2, l12 in sorted(needed_pairs):
        cg = _cg_real_fp64(l1, l2, l12).to(device=A.device, dtype=A.dtype)
        pair_cache[(l1, l2, l12)] = torch.einsum("ijk,nic,njc->nkc", cg, A_blocks[l1], A_blocks[l2])

    # nu = 2
    for l1, l2, l in paths2:
        out_blocks[l] = out_blocks[l] + pair_cache[(l1, l2, l)] * (w_node[:, p_cursor, :].unsqueeze(1) * alphas[l])
        p_cursor += 1

    # nu = 3
    for l1, l2, l12, l3, l in paths3:
        cg = _cg_real_fp64(l12, l3, l).to(device=A.device, dtype=A.dtype)
        triple = torch.einsum("ijk,nic,njc->nkc", cg, pair_cache[(l1, l2, l12)], A_blocks[l3])
        out_blocks[l] = out_blocks[l] + triple * (w_node[:, p_cursor, :].unsqueeze(1) * alphas[l])
        p_cursor += 1

    return torch.cat(out_blocks, dim=1).to(out_dtype).contiguous()


def mace_symmetric_contraction(
    node_feats: torch.Tensor,
    species_idx: torch.Tensor,
    weights: torch.Tensor,
    lmax: int = 2,
    lmax_out: int = 2,
    correlation: int = 3,
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(node_feats, species_idx, weights, lmax, lmax_out, correlation, None)


def mace_symmetric_contraction_oracle(
    node_feats: torch.Tensor,
    species_idx: torch.Tensor,
    weights: torch.Tensor,
    lmax: int = 2,
    lmax_out: int = 2,
    correlation: int = 3,
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(node_feats, species_idx, weights, lmax, lmax_out, correlation, None)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))
    N = int(case_cfg["N"])
    C = int(case_cfg["C"])
    S = int(case_cfg.get("num_species", 4))
    lmax = int(case_cfg.get("lmax", 2))
    lmax_out = int(case_cfg.get("lmax_out", 2))
    correlation = int(case_cfg.get("correlation", 3))

    p1, p2, p3 = list_mace_paths(lmax, lmax_out, correlation)
    p_total = len(p1) + len(p2) + len(p3)
    D_in = (lmax + 1) * (lmax + 1)

    vr = case_cfg.get("value_range")
    if vr is not None:
        lo, hi = float(vr[0]), float(vr[1])
        node_feats = torch.rand((N, D_in, C), generator=g, dtype=torch.float64) * (hi - lo) + lo
        weights = torch.rand((S, p_total, C), generator=g, dtype=torch.float64) * (hi - lo) + lo
    else:
        node_feats = torch.randn((N, D_in, C), generator=g, dtype=torch.float64) * 0.7
        weights = torch.randn((S, p_total, C), generator=g, dtype=torch.float64) * 0.7
    species_idx = torch.randint(0, S, (N,), generator=g, dtype=torch.int64)

    return {
        "node_feats": node_feats.to(device=device, dtype=dtype),
        "species_idx": species_idx.to(device=device),
        "weights": weights.to(device=device, dtype=dtype),
        "lmax": lmax,
        "lmax_out": lmax_out,
        "correlation": correlation,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(
        inputs["node_feats"],
        inputs["species_idx"],
        inputs["weights"],
        int(inputs.get("lmax", 2)),
        int(inputs.get("lmax_out", 2)),
        int(inputs.get("correlation", 3)),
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
    # 1. Exact SO(3) equivariance for correlation=2 & 3, lmax=2 & 3
    for lmax, lout, corr in ((2, 2, 2), (2, 2, 3), (3, 2, 3)):
        D_in = _wigner_d_full(lmax, 0.47, 1.19, -1.61)
        D_out = _wigner_d_full(lout, 0.47, 1.19, -1.61)
        inp = get_inputs(
            {"N": 6, "C": 4, "num_species": 3, "lmax": lmax, "lmax_out": lout, "correlation": corr, "seed": 11},
            dtype=torch.float64,
        )
        out = mace_symmetric_contraction_oracle(inp["node_feats"], inp["species_idx"], inp["weights"], lmax, lout, corr)
        A_rot = torch.einsum("ij,njc->nic", D_in, inp["node_feats"])
        out_from_rot = mace_symmetric_contraction_oracle(A_rot, inp["species_idx"], inp["weights"], lmax, lout, corr)
        out_rot = torch.einsum("ij,njc->nic", D_out, out)
        err = (out_from_rot - out_rot).abs().max().item()
        assert err < 1e-12, f"SO(3) equivariance failed for ({lmax},{lout},nu={corr}): err={err}"

    # 2. Exact O(3) parity equivariance
    inp = get_inputs({"N": 5, "C": 3, "num_species": 2, "lmax": 2, "lmax_out": 2, "correlation": 3, "seed": 19}, dtype=torch.float64)
    signs = torch.tensor([(-1.0) ** l for l in range(3) for _ in range(2 * l + 1)], dtype=torch.float64).view(1, -1, 1)
    out = mace_symmetric_contraction_oracle(inp["node_feats"], inp["species_idx"], inp["weights"], 2, 2, 3)
    out_inv = mace_symmetric_contraction_oracle(inp["node_feats"] * signs, inp["species_idx"], inp["weights"], 2, 2, 3)
    assert (out_inv - out * signs).abs().max().item() < 1e-12, "O(3) parity failed"

    # 3. Body-order homogeneity: activating only nu=k weights scales output by lam^k
    p1, p2, p3 = list_mace_paths(2, 2, 3)
    lam = 1.7
    offsets = [(0, len(p1), 1), (len(p1), len(p1) + len(p2), 2), (len(p1) + len(p2), len(p1) + len(p2) + len(p3), 3)]
    for s_idx, e_idx, order in offsets:
        w_only = torch.zeros_like(inp["weights"])
        w_only[:, s_idx:e_idx, :] = inp["weights"][:, s_idx:e_idx, :]
        y1 = mace_symmetric_contraction_oracle(inp["node_feats"], inp["species_idx"], w_only, 2, 2, 3)
        y2 = mace_symmetric_contraction_oracle(lam * inp["node_feats"], inp["species_idx"], w_only, 2, 2, 3)
        err = (y2 - (lam ** order) * y1).abs().max().item()
        assert err < 1e-12, f"Homogeneity failed for nu={order}: err={err}"

    # 4. Gradcheck
    inp_g = get_inputs({"N": 3, "C": 2, "num_species": 2, "lmax": 2, "lmax_out": 2, "correlation": 3, "seed": 3}, dtype=torch.float64)
    Ag = inp_g["node_feats"].clone().requires_grad_(True)
    Wg = inp_g["weights"].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda a, w: mace_symmetric_contraction_oracle(a, inp_g["species_idx"], w, 2, 2, 3),
        (Ag, Wg),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M3-L4-03 mace_symmetric_contraction self_test")


if __name__ == "__main__":
    self_test()
