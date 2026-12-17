"""Golden reference for M3-L4-02: cg_fully_connected_tp_conv.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`cg_fully_connected_tp_conv` / `cg_fully_connected_tp_conv_oracle`)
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


def list_cg_paths(lmax_in: int, lmax_sh: int, lmax_out: int) -> list[tuple[int, int, int]]:
    paths: list[tuple[int, int, int]] = []
    for l1 in range(lmax_in + 1):
        for l2 in range(lmax_sh + 1):
            for l3 in range(abs(l1 - l2), min(l1 + l2, lmax_out) + 1):
                if (l1 + l2 + l3) % 2 == 0:
                    paths.append((l1, l2, l3))
    return paths


def _core(
    node_feats: torch.Tensor,
    edge_sh: torch.Tensor,
    edge_weights: torch.Tensor,
    src_idx: torch.Tensor,
    dst_idx: torch.Tensor,
    lmax_in: int,
    lmax_sh: int,
    lmax_out: int,
    reduce: str,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    if reduce not in ("sum", "mean"):
        raise ValueError(f"Unsupported reduce: {reduce}")
    paths = list_cg_paths(lmax_in, lmax_sh, lmax_out)
    if edge_weights.shape[1] != len(paths):
        raise ValueError(f"edge_weights.shape[1]={edge_weights.shape[1]} != num_paths={len(paths)}")

    out_dtype = node_feats.dtype
    work_dtype = compute_dtype if compute_dtype is not None else (torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype)
    xf = node_feats.to(work_dtype)
    sh = edge_sh.to(work_dtype)
    ew = edge_weights.to(work_dtype)
    src = src_idx.to(torch.long)
    dst = dst_idx.to(torch.long)

    N = xf.shape[0]
    E = sh.shape[0]
    C_out = ew.shape[3]
    D_out = (lmax_out + 1) * (lmax_out + 1)

    path_counts = [0] * (lmax_out + 1)
    for _, _, l3 in paths:
        path_counts[l3] += 1

    cg_cache = {
        (l1, l2, l3): _cg_real_fp64(l1, l2, l3).to(device=xf.device, dtype=xf.dtype)
        for (l1, l2, l3) in paths
    }

    out = torch.zeros((N, D_out, C_out), device=xf.device, dtype=xf.dtype)
    chunk_size = 2048
    for start in range(0, E, chunk_size):
        end = min(start + chunk_size, E)
        src_c = src[start:end]
        dst_c = dst[start:end]
        sh_c = sh[start:end]
        ew_c = ew[start:end]
        x_c = xf.index_select(0, src_c)  # [Ec, D_in, C_in]
        Ec = end - start

        msg_blocks = [
            torch.zeros((Ec, 2 * l3 + 1, C_out), device=xf.device, dtype=xf.dtype)
            for l3 in range(lmax_out + 1)
        ]
        for p_idx, (l1, l2, l3) in enumerate(paths):
            cg = cg_cache[(l1, l2, l3)]
            alpha = 1.0 / math.sqrt(float(path_counts[l3]))
            x_l1 = x_c[:, l1 * l1 : (l1 + 1) * (l1 + 1), :]
            y_l2 = sh_c[:, l2 * l2 : (l2 + 1) * (l2 + 1)]
            M = torch.einsum("ijk,ej->eik", cg, y_l2)          # [Ec, 2l1+1, 2l3+1]
            U = torch.einsum("eik,eic->ekc", M, x_l1)          # [Ec, 2l3+1, C_in]
            msg_p = torch.matmul(U, ew_c[:, p_idx, :, :])      # [Ec, 2l3+1, C_out]
            msg_blocks[l3] = msg_blocks[l3] + msg_p * alpha

        msg_c = torch.cat(msg_blocks, dim=1)  # [Ec, D_out, C_out]
        out = out.index_add(0, dst_c, msg_c)

    if reduce == "mean":
        deg = torch.zeros((N,), device=xf.device, dtype=xf.dtype)
        deg = deg.index_add(0, dst, torch.ones((E,), device=xf.device, dtype=xf.dtype))
        out = out / deg.clamp_min(1.0).view(N, 1, 1)

    return out.to(out_dtype).contiguous()


def cg_fully_connected_tp_conv(
    node_feats: torch.Tensor,
    edge_sh: torch.Tensor,
    edge_weights: torch.Tensor,
    src_idx: torch.Tensor,
    dst_idx: torch.Tensor,
    lmax_in: int = 2,
    lmax_sh: int = 2,
    lmax_out: int = 2,
    reduce: str = "sum",
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(node_feats, edge_sh, edge_weights, src_idx, dst_idx, lmax_in, lmax_sh, lmax_out, reduce, None)


def cg_fully_connected_tp_conv_oracle(
    node_feats: torch.Tensor,
    edge_sh: torch.Tensor,
    edge_weights: torch.Tensor,
    src_idx: torch.Tensor,
    dst_idx: torch.Tensor,
    lmax_in: int = 2,
    lmax_sh: int = 2,
    lmax_out: int = 2,
    reduce: str = "sum",
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(node_feats, edge_sh, edge_weights, src_idx, dst_idx, lmax_in, lmax_sh, lmax_out, reduce, None)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))
    N = int(case_cfg["N"])
    E = int(case_cfg["E"])
    C_in = int(case_cfg["C_in"])
    C_out = int(case_cfg["C_out"])
    lmax_in = int(case_cfg.get("lmax_in", 2))
    lmax_sh = int(case_cfg.get("lmax_sh", 2))
    lmax_out = int(case_cfg.get("lmax_out", 2))
    reduce = str(case_cfg.get("reduce", "sum"))

    P = len(list_cg_paths(lmax_in, lmax_sh, lmax_out))
    D1 = (lmax_in + 1) * (lmax_in + 1)
    D2 = (lmax_sh + 1) * (lmax_sh + 1)
    avg_deg = max(float(E) / max(float(N), 1.0), 1.0)
    w_scale = 1.0 / math.sqrt(float(C_in) * (avg_deg if reduce == "sum" else 1.0))

    vr = case_cfg.get("value_range")
    if vr is not None:
        lo, hi = float(vr[0]), float(vr[1])
        node_feats = torch.rand((N, D1, C_in), generator=g, dtype=torch.float64) * (hi - lo) + lo
        edge_sh = torch.rand((E, D2), generator=g, dtype=torch.float64) * (hi - lo) + lo
        edge_weights = (torch.rand((E, P, C_in, C_out), generator=g, dtype=torch.float64) * (hi - lo) + lo) * w_scale
    else:
        node_feats = torch.randn((N, D1, C_in), generator=g, dtype=torch.float64)
        edge_sh = torch.randn((E, D2), generator=g, dtype=torch.float64)
        edge_weights = torch.randn((E, P, C_in, C_out), generator=g, dtype=torch.float64) * w_scale

    src_idx = torch.randint(0, N, (E,), generator=g, dtype=torch.int64)
    dst_idx = torch.randint(0, N, (E,), generator=g, dtype=torch.int64)

    return {
        "node_feats": node_feats.to(device=device, dtype=dtype),
        "edge_sh": edge_sh.to(device=device, dtype=dtype),
        "edge_weights": edge_weights.to(device=device, dtype=dtype),
        "src_idx": src_idx.to(device=device),
        "dst_idx": dst_idx.to(device=device),
        "lmax_in": lmax_in,
        "lmax_sh": lmax_sh,
        "lmax_out": lmax_out,
        "reduce": reduce,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(
        inputs["node_feats"],
        inputs["edge_sh"],
        inputs["edge_weights"],
        inputs["src_idx"],
        inputs["dst_idx"],
        int(inputs.get("lmax_in", 2)),
        int(inputs.get("lmax_sh", 2)),
        int(inputs.get("lmax_out", 2)),
        str(inputs.get("reduce", "sum")),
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
    D2 = _wigner_d_full(2, -0.83, 1.41, 0.62)

    # 1. SO(3) equivariance for both sum and mean reductions
    for red in ("sum", "mean"):
        inp = get_inputs(
            {"N": 7, "E": 18, "C_in": 4, "C_out": 5, "lmax_in": 2, "lmax_sh": 2, "lmax_out": 2, "reduce": red, "seed": 17},
            dtype=torch.float64,
        )
        out = cg_fully_connected_tp_conv_oracle(
            inp["node_feats"], inp["edge_sh"], inp["edge_weights"], inp["src_idx"], inp["dst_idx"], 2, 2, 2, red
        )
        nf_rot = torch.einsum("ij,njc->nic", D2, inp["node_feats"])
        sh_rot = torch.einsum("ij,ej->ei", D2, inp["edge_sh"])
        out_from_rot = cg_fully_connected_tp_conv_oracle(
            nf_rot, sh_rot, inp["edge_weights"], inp["src_idx"], inp["dst_idx"], 2, 2, 2, red
        )
        out_rot = torch.einsum("ij,njc->nic", D2, out)
        err = (out_from_rot - out_rot).abs().max().item()
        assert err < 1e-12, f"SO(3) equivariance failed (reduce={red}): err={err}"

    # 2. Graph node permutation equivariance
    inp = get_inputs({"N": 6, "E": 15, "C_in": 3, "C_out": 4, "lmax_in": 2, "lmax_sh": 2, "lmax_out": 2, "reduce": "sum", "seed": 21}, dtype=torch.float64)
    out = cg_fully_connected_tp_conv_oracle(
        inp["node_feats"], inp["edge_sh"], inp["edge_weights"], inp["src_idx"], inp["dst_idx"], 2, 2, 2, "sum"
    )
    perm = torch.tensor([3, 0, 5, 2, 1, 4], dtype=torch.int64)
    inv_perm = torch.argsort(perm)
    out_perm = cg_fully_connected_tp_conv_oracle(
        inp["node_feats"][perm], inp["edge_sh"], inp["edge_weights"], inv_perm[inp["src_idx"]], inv_perm[inp["dst_idx"]], 2, 2, 2, "sum"
    )
    assert (out_perm - out[perm]).abs().max().item() < 1e-13, "Graph node permutation equivariance failed"

    # 3. Gradcheck
    inp_g = get_inputs({"N": 4, "E": 6, "C_in": 2, "C_out": 2, "lmax_in": 1, "lmax_sh": 1, "lmax_out": 1, "reduce": "mean", "seed": 9}, dtype=torch.float64)
    nfg = inp_g["node_feats"].clone().requires_grad_(True)
    shg = inp_g["edge_sh"].clone().requires_grad_(True)
    ewg = inp_g["edge_weights"].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda a, b_, c_: cg_fully_connected_tp_conv_oracle(a, b_, c_, inp_g["src_idx"], inp_g["dst_idx"], 1, 1, 1, "mean"),
        (nfg, shg, ewg),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M3-L4-02 cg_fully_connected_tp_conv self_test")


if __name__ == "__main__":
    self_test()
