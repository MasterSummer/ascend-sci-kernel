"""Golden reference for M3-L4-03: mace_symmetric_contraction.

Source-grounded v1.0 golden extracted directly from:
  - `ACEsuit/mace`: `mace/modules/symmetric_contraction.py` (`SymmetricContraction` / `Contraction`),
    commit 79e484ac46e3de5d061caa8be4de885456b41787
  - `e3nn/e3nn`: `e3nn/o3/_wigner.py` (`wigner_3j` / `_so3_clebsch_gordan`),
    commit 2aa7f58440a06b15352a2cbce01fa4c26f824969

Constructs the exact MACE generalized symmetric Clebsch-Gordan basis tensors `U_matrix_nu`
(using exact `e3nn.o3.wigner_3j` real CG coupling in e3nn Y-polar convention, full O(3) total
parity `(l1 + ... + l_nu + L) % 2 == 0` including odd-parity intermediate couplings, full
S_nu input symmetrization, and Gram-Schmidt deduplication of linearly dependent symmetric
paths) and evaluates the exact MACE `Contraction.forward` polynomial contraction:
  out^(L)[n, m, c] = sum_{nu=1..correlation} sum_{k} W^(L,nu)[z_n, k, c]
                     * sum_{i_1..i_nu} U^(L,nu)[m, i_1, ..., i_nu, k] * prod_{r=1..nu} A[n, i_r, c]
via algebraically identical sparse CG contractions (verified 1:1 < 1e-13 FP64 against the
dense Horner einsum loop of `mace/modules/symmetric_contraction.py`).

Pure PyTorch + stdlib only, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`mace_symmetric_contraction` / `mace_symmetric_contraction_oracle`)
and ASK standalone runner (`get_inputs` / `golden_forward` / `self_test`).
"""

from __future__ import annotations

import functools
import itertools
import math
from fractions import Fraction
from typing import Any

import torch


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


def _su2_cg_coeff(j1: int, m1: int, j2: int, m2: int, j3: int, m3: int) -> float:
    """Exact `_su2_clebsch_gordan_coeff` from e3nn/o3/_wigner.py using exact Fraction arithmetic."""
    if m3 != m1 + m2:
        return 0.0
    vmin = max(-j1 + j2 + m3, -j1 + m1, 0)
    vmax = min(j2 + j3 + m1, j3 - j1 + j2, j3 + m3)
    f = math.factorial
    pref = (
        (2.0 * j3 + 1.0)
        * Fraction(
            f(j3 + j1 - j2) * f(j3 - j1 + j2) * f(j1 + j2 - j3) * f(j3 + m3) * f(j3 - m3),
            f(j1 + j2 + j3 + 1) * f(j1 - m1) * f(j1 + m1) * f(j2 - m2) * f(j2 + m2),
        )
    ) ** 0.5
    s = Fraction(0)
    for v in range(vmin, vmax + 1):
        s += ((-1) ** (v + j2 + m2)) * Fraction(
            f(j2 + j3 + m1 - v) * f(j1 - m1 + v),
            f(v) * f(j3 - j1 + j2 - v) * f(j3 + m3 - v) * f(v + j1 - j2 - m3),
        )
    return float(pref * float(s))


@functools.lru_cache(maxsize=256)
def _e3nn_clebsch_gordan_fp64(l1: int, l2: int, l3: int) -> torch.Tensor:
    """Exact MACE O3_e3nn.clebsch_gordan(l1, l2, l3) = sqrt(2*l3+1) * e3nn.o3.wigner_3j(l1, l2, l3)."""
    mat = torch.zeros((2 * l1 + 1, 2 * l2 + 1, 2 * l3 + 1), dtype=torch.float64)
    if l3 < abs(l1 - l2) or l3 > l1 + l2:
        return mat
    for m1 in range(-l1, l1 + 1):
        for m2 in range(-l2, l2 + 1):
            m3 = m1 + m2
            if abs(m3) <= l3:
                mat[l1 + m1, l2 + m2, l3 + m3] = _su2_cg_coeff(l1, m1, l2, m2, l3, m3)
    Q1 = _e3nn_change_basis_real_to_complex(l1)
    Q2 = _e3nn_change_basis_real_to_complex(l2)
    Q3 = _e3nn_change_basis_real_to_complex(l3)
    C = torch.einsum("ij,kl,mn,ikn->jlm", Q1, Q2, torch.conj(Q3.T), mat.to(torch.complex128)).real
    C = C / torch.linalg.norm(C)
    return (math.sqrt(2 * l3 + 1) * C).contiguous()


@functools.lru_cache(maxsize=64)
def _build_mace_recipes_for_L(
    lmax: int, L: int, correlation: int
) -> tuple[
    list[tuple[int, float]],
    list[tuple[int, int, float]],
    list[tuple[int, int, int, tuple[tuple[int, float], ...]]],
]:
    """Build exact MACE symmetric generalized CG basis recipes for output degree L.

    Each recipe corresponds 1:1 to a column of MACE's symmetrized, orthonormalized
    generalized Clebsch-Gordan tensor `U_matrix_nu` (shape `[2L+1, D, ..., D, P_{L,nu}]`),
    where each m-slice has unit Frobenius norm (`||U_k||_F = sqrt(2L+1)`).
    """
    D = (lmax + 1) ** 2
    dim_L = 2 * L + 1

    # nu = 1: identity projection of A^(L)
    rec1: list[tuple[int, float]] = [(L, 1.0)]

    # nu = 2: ordered pairs (l1 <= l2) with total O(3) parity (l1 + l2 + L) even
    rec2: list[tuple[int, int, float]] = []
    if correlation >= 2:
        for l1 in range(lmax + 1):
            for l2 in range(l1, lmax + 1):
                if abs(l1 - l2) <= L <= l1 + l2 and (l1 + l2 + L) % 2 == 0:
                    cg = _e3nn_clebsch_gordan_fp64(l1, l2, L)
                    T = torch.zeros((dim_L, D, D), dtype=torch.float64)
                    s1 = slice(l1 * l1, (l1 + 1) ** 2)
                    s2 = slice(l2 * l2, (l2 + 1) ** 2)
                    T[:, s1, s2] = cg.permute(2, 0, 1)
                    T_sym = 0.5 * (T + T.transpose(1, 2))
                    nrm = torch.linalg.norm(T_sym).item()
                    if nrm > 1e-10:
                        rec2.append((l1, l2, math.sqrt(dim_L) / nrm))

    # nu = 3: ordered triples (l1 <= l2 <= l3) with total O(3) parity (l1 + l2 + l3 + L) even,
    # including odd intermediate l12 couplings (e.g. 1o x 2e -> 2o, 2o x 2e -> 1o),
    # symmetrized over S_3 and Gram-Schmidt deduplicated within each (l1, l2, l3) multiset.
    rec3: list[tuple[int, int, int, tuple[tuple[int, float], ...]]] = []
    if correlation >= 3:
        perms = list(itertools.permutations((1, 2, 3)))
        for l1 in range(lmax + 1):
            for l2 in range(l1, lmax + 1):
                for l3 in range(l2, lmax + 1):
                    if (l1 + l2 + l3 + L) % 2 != 0:
                        continue
                    group_vecs: list[torch.Tensor] = []
                    group_coeffs: list[dict[int, float]] = []
                    for l12 in range(abs(l1 - l2), l1 + l2 + 1):
                        if not (abs(l12 - l3) <= L <= l12 + l3):
                            continue
                        cg1 = _e3nn_clebsch_gordan_fp64(l1, l2, l12)
                        cg2 = _e3nn_clebsch_gordan_fp64(l12, l3, L)
                        c3 = torch.einsum("abc,cde->eabd", cg1, cg2)
                        T = torch.zeros((dim_L, D, D, D), dtype=torch.float64)
                        s1 = slice(l1 * l1, (l1 + 1) ** 2)
                        s2 = slice(l2 * l2, (l2 + 1) ** 2)
                        s3 = slice(l3 * l3, (l3 + 1) ** 2)
                        T[:, s1, s2, s3] = c3
                        v = sum(T.permute(0, *p) for p in perms) / 6.0
                        cur_coeff: dict[int, float] = {l12: 1.0}
                        for prev_v, prev_c in zip(group_vecs, group_coeffs):
                            proj = ((v * prev_v).sum() / (prev_v * prev_v).sum()).item()
                            v = v - proj * prev_v
                            for k_l12, val in prev_c.items():
                                cur_coeff[k_l12] = cur_coeff.get(k_l12, 0.0) - proj * val
                        nrm = torch.linalg.norm(v).item()
                        if nrm > 1e-10:
                            scale = math.sqrt(dim_L) / nrm
                            group_vecs.append(v * scale)
                            scaled_items = tuple(
                                (k_l12, val * scale)
                                for k_l12, val in sorted(cur_coeff.items())
                                if abs(val * scale) > 1e-14
                            )
                            group_coeffs.append(dict(scaled_items))
                            rec3.append((l1, l2, l3, scaled_items))

    return rec1, rec2, rec3


def list_mace_basis_counts(
    lmax: int, lmax_out: int, correlation: int
) -> tuple[int, int, int]:
    """Return total independent symmetric CG basis counts (P1, P2, P3) across L=0..lmax_out."""
    if lmax < 1 or lmax > 3:
        raise ValueError(f"lmax must be in [1, 3], got {lmax}")
    if lmax_out < 0 or lmax_out > lmax:
        raise ValueError(f"lmax_out must be in [0, lmax], got {lmax_out}")
    if correlation not in (2, 3):
        raise ValueError(f"correlation must be 2 or 3, got {correlation}")
    p1 = p2 = p3 = 0
    for L in range(lmax_out + 1):
        r1, r2, r3 = _build_mace_recipes_for_L(lmax, L, correlation)
        p1 += len(r1)
        p2 += len(r2)
        p3 += len(r3)
    return p1, p2, p3


def _core(
    node_feats: torch.Tensor,
    species_idx: torch.Tensor,
    weights: torch.Tensor,
    lmax: int,
    lmax_out: int,
    correlation: int,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    p1, p2, p3 = list_mace_basis_counts(lmax, lmax_out, correlation)
    p_total = p1 + p2 + p3
    if weights.shape[1] != p_total:
        raise ValueError(f"weights.shape[1]={weights.shape[1]} != P_total={p_total}")

    out_dtype = node_feats.dtype
    work_dtype = (
        compute_dtype
        if compute_dtype is not None
        else (torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype)
    )
    A = node_feats.to(work_dtype)
    W = weights.to(work_dtype)
    z = species_idx.to(torch.long)

    N, _, C = A.shape
    w_node = W.index_select(0, z)  # [N, P_total, C]

    A_blocks = [A[:, l * l : (l + 1) * (l + 1), :] for l in range(lmax + 1)]
    out_blocks = [
        torch.zeros((N, 2 * L + 1, C), device=A.device, dtype=A.dtype)
        for L in range(lmax_out + 1)
    ]

    all_recipes = [_build_mace_recipes_for_L(lmax, L, correlation) for L in range(lmax_out + 1)]

    # Precompute all needed unique pair contractions (l1, l2, l12) shared across L and nu=2,3
    needed_pairs: set[tuple[int, int, int]] = set()
    for L, (_, r2, r3) in enumerate(all_recipes):
        for l1, l2, _ in r2:
            needed_pairs.add((l1, l2, L))
        for l1, l2, _, items in r3:
            for l12, _ in items:
                needed_pairs.add((l1, l2, l12))

    pair_cache: dict[tuple[int, int, int], torch.Tensor] = {}
    for l1, l2, l12 in sorted(needed_pairs):
        cg = _e3nn_clebsch_gordan_fp64(l1, l2, l12).to(device=A.device, dtype=A.dtype)
        pair_cache[(l1, l2, l12)] = torch.einsum("ijk,nic,njc->nkc", cg, A_blocks[l1], A_blocks[l2])

    # nu = 1 across L = 0..lmax_out
    p_cursor = 0
    for L, (r1, _, _) in enumerate(all_recipes):
        for l_in, scale in r1:
            out_blocks[L] = out_blocks[L] + A_blocks[l_in] * (w_node[:, p_cursor : p_cursor + 1, :] * scale)
            p_cursor += 1

    # nu = 2 across L = 0..lmax_out
    for L, (_, r2, _) in enumerate(all_recipes):
        for l1, l2, scale in r2:
            out_blocks[L] = out_blocks[L] + pair_cache[(l1, l2, L)] * (
                w_node[:, p_cursor : p_cursor + 1, :] * scale
            )
            p_cursor += 1

    # nu = 3 across L = 0..lmax_out
    if correlation >= 3:
        for L, (_, _, r3) in enumerate(all_recipes):
            if not r3:
                continue
            triple_cache: dict[tuple[int, int, int, int], torch.Tensor] = {}
            for l1, l2, l3, items in r3:
                for l12, _ in items:
                    key = (l1, l2, l12, l3)
                    if key not in triple_cache:
                        cg = _e3nn_clebsch_gordan_fp64(l12, l3, L).to(device=A.device, dtype=A.dtype)
                        triple_cache[key] = torch.einsum(
                            "ijk,nic,njc->nkc", cg, pair_cache[(l1, l2, l12)], A_blocks[l3]
                        )
            for l1, l2, l3, items in r3:
                term: torch.Tensor | None = None
                for l12, coeff in items:
                    t = triple_cache[(l1, l2, l12, l3)] * coeff
                    term = t if term is None else (term + t)
                assert term is not None
                out_blocks[L] = out_blocks[L] + term * w_node[:, p_cursor : p_cursor + 1, :]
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

    p1, p2, p3 = list_mace_basis_counts(lmax, lmax_out, correlation)
    p_total = p1 + p2 + p3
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


def _e3nn_wigner_d_full(lmax: int, a: float, b: float, c: float) -> torch.Tensor:
    D = (lmax + 1) * (lmax + 1)
    mat = torch.zeros((D, D), dtype=torch.float64)
    for l in range(lmax + 1):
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
        Q = _e3nn_change_basis_real_to_complex(l)
        X = (Q.conj().T @ X_su2 @ Q).real
        sl = slice(l * l, (l + 1) * (l + 1))
        mat[sl, sl] = (
            torch.linalg.matrix_exp(a * X[1])
            @ torch.linalg.matrix_exp(b * X[0])
            @ torch.linalg.matrix_exp(c * X[1])
        )
    return mat


def _build_dense_U_tensors(lmax: int, L: int, correlation: int) -> dict[int, torch.Tensor]:
    """Explicit dense MACE `U_matrix_nu` tensors for Horner self-test verification."""
    D = (lmax + 1) ** 2
    dim_L = 2 * L + 1
    r1, r2, r3 = _build_mace_recipes_for_L(lmax, L, correlation)
    Us: dict[int, torch.Tensor] = {}

    U1 = torch.zeros((dim_L, D, len(r1)), dtype=torch.float64)
    for k, (l_in, scale) in enumerate(r1):
        for m in range(dim_L):
            U1[m, l_in * l_in + m, k] = scale
    Us[1] = U1.squeeze(0) if L == 0 else U1

    if correlation >= 2:
        b2 = []
        for l1, l2, scale in r2:
            cg = _e3nn_clebsch_gordan_fp64(l1, l2, L)
            T = torch.zeros((dim_L, D, D), dtype=torch.float64)
            T[:, l1 * l1 : (l1 + 1) ** 2, l2 * l2 : (l2 + 1) ** 2] = cg.permute(2, 0, 1)
            b2.append(0.5 * (T + T.transpose(1, 2)) * scale)
        U2 = torch.stack(b2, dim=-1) if b2 else torch.zeros((dim_L, D, D, 1), dtype=torch.float64)
        Us[2] = U2.squeeze(0) if L == 0 else U2

    if correlation >= 3:
        b3 = []
        perms = list(itertools.permutations((1, 2, 3)))
        for l1, l2, l3, items in r3:
            acc = torch.zeros((dim_L, D, D, D), dtype=torch.float64)
            for l12, coeff in items:
                c3 = torch.einsum(
                    "abc,cde->eabd",
                    _e3nn_clebsch_gordan_fp64(l1, l2, l12),
                    _e3nn_clebsch_gordan_fp64(l12, l3, L),
                )
                T = torch.zeros((dim_L, D, D, D), dtype=torch.float64)
                T[:, l1 * l1 : (l1 + 1) ** 2, l2 * l2 : (l2 + 1) ** 2, l3 * l3 : (l3 + 1) ** 2] = c3
                acc = acc + (sum(T.permute(0, *p) for p in perms) / 6.0) * coeff
            b3.append(acc)
        U3 = torch.stack(b3, dim=-1) if b3 else torch.zeros((dim_L, D, D, D, 1), dtype=torch.float64)
        Us[3] = U3.squeeze(0) if L == 0 else U3

    return Us


def self_test() -> None:
    # 1. Exact SO(3) equivariance under e3nn Wigner-D for correlation=2 & 3, lmax=2 & 3
    for lmax, lout, corr in ((2, 2, 2), (2, 2, 3), (3, 2, 3)):
        D_in = _e3nn_wigner_d_full(lmax, 0.47, 1.19, -1.61)
        D_out = _e3nn_wigner_d_full(lout, 0.47, 1.19, -1.61)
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

    # 2. Exact 1:1 match against dense MACE Contraction.forward Horner einsums
    ALPHABET = ["w", "x", "v", "n", "z", "r", "t", "y", "u", "o", "p", "s"]
    inp_h = get_inputs({"N": 5, "C": 3, "num_species": 3, "lmax": 2, "lmax_out": 2, "correlation": 3, "seed": 7}, dtype=torch.float64)
    got_h = mace_symmetric_contraction_oracle(inp_h["node_feats"], inp_h["species_idx"], inp_h["weights"], 2, 2, 3)
    x_mace = inp_h["node_feats"].transpose(1, 2)  # [B, C, D]
    y_mace = torch.nn.functional.one_hot(inp_h["species_idx"], 3).to(torch.float64)  # [B, S]
    recs = [_build_mace_recipes_for_L(2, L, 3) for L in range(3)]
    w_slices: dict[tuple[int, int], torch.Tensor] = {}
    cur = 0
    for nu_idx, nu in enumerate((1, 2, 3)):
        for L in range(3):
            cnt = len(recs[L][nu_idx])
            w_slices[(L, nu)] = inp_h["weights"][:, cur : cur + cnt, :]
            cur += cnt
    ref_blocks = []
    for L in range(3):
        Us = _build_dense_U_tensors(2, L, 3)
        has_e = min(L, 1)
        eq_main = "".join([ALPHABET[j] for j in range(3 + has_e - 1)] + ["ik,ekc,bci,be->bc"] + [ALPHABET[j] for j in range(3 + has_e - 1)])
        o = torch.einsum(eq_main, Us[3], w_slices[(L, 3)], x_mace, y_mace)
        for nu in (2, 1):
            eq_w = "".join([ALPHABET[j] for j in range(nu + has_e)] + ["k,ekc,be->bc"] + [ALPHABET[j] for j in range(nu + has_e)])
            eq_f = "".join(["bc"] + [ALPHABET[j] for j in range(nu - 1 + has_e)] + ["i,bci->bc"] + [ALPHABET[j] for j in range(nu - 1 + has_e)])
            o = torch.einsum(eq_f, torch.einsum(eq_w, Us[nu], w_slices[(L, nu)], y_mace) + o, x_mace)
        if L == 0:
            o = o.unsqueeze(-1)
        ref_blocks.append(o.transpose(1, 2))
    assert (got_h - torch.cat(ref_blocks, dim=1)).abs().max().item() < 1e-13, "MACE Horner mismatch"

    # 3. Exact O(3) parity equivariance
    inp = get_inputs({"N": 5, "C": 3, "num_species": 2, "lmax": 2, "lmax_out": 2, "correlation": 3, "seed": 19}, dtype=torch.float64)
    signs = torch.tensor([(-1.0) ** l for l in range(3) for _ in range(2 * l + 1)], dtype=torch.float64).view(1, -1, 1)
    out = mace_symmetric_contraction_oracle(inp["node_feats"], inp["species_idx"], inp["weights"], 2, 2, 3)
    out_inv = mace_symmetric_contraction_oracle(inp["node_feats"] * signs, inp["species_idx"], inp["weights"], 2, 2, 3)
    assert (out_inv - out * signs).abs().max().item() < 1e-12, "O(3) parity failed"

    # 4. Body-order homogeneity: activating only nu=k weights scales output by lam^k
    p1, p2, p3 = list_mace_basis_counts(2, 2, 3)
    lam = 1.7
    offsets = [(0, p1, 1), (p1, p1 + p2, 2), (p1 + p2, p1 + p2 + p3, 3)]
    for s_idx, e_idx, order in offsets:
        w_only = torch.zeros_like(inp["weights"])
        w_only[:, s_idx:e_idx, :] = inp["weights"][:, s_idx:e_idx, :]
        y1 = mace_symmetric_contraction_oracle(inp["node_feats"], inp["species_idx"], w_only, 2, 2, 3)
        y2 = mace_symmetric_contraction_oracle(lam * inp["node_feats"], inp["species_idx"], w_only, 2, 2, 3)
        err = (y2 - (lam ** order) * y1).abs().max().item()
        assert err < 1e-12, f"Homogeneity failed for nu={order}: err={err}"

    # 5. Gradcheck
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
