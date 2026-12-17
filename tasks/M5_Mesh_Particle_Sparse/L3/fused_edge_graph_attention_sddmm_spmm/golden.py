"""Golden reference for M5-L3-02: fused_edge_graph_attention_sddmm_spmm.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`fused_edge_graph_attention_sddmm_spmm` / `fused_edge_graph_attention_sddmm_spmm_oracle`)
and ASK standalone runner (`get_inputs` / `golden_forward` / `self_test`).
"""

from __future__ import annotations

import math
from typing import Any

import torch


def _compute_attn_and_out(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    edge_bias: torch.Tensor,
    row_ptr: torch.Tensor,
    col_idx: torch.Tensor,
    scale: float,
    compute_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_dtype = q.dtype
    if compute_dtype is not None:
        acc_dtype = compute_dtype
    elif out_dtype in (torch.float16, torch.bfloat16):
        acc_dtype = torch.float32
    else:
        acc_dtype = out_dtype

    qc = q.to(acc_dtype)
    kc = k.to(acc_dtype)
    vc = v.to(acc_dtype)
    bc = edge_bias.to(acc_dtype)

    V, H, D = qc.shape
    E = int(col_idx.shape[0])
    device = qc.device
    eff_scale = float(scale) if float(scale) > 0.0 else (1.0 / math.sqrt(float(D)))

    if V == 0 or E == 0:
        return (
            torch.zeros((V, H, D), device=device, dtype=out_dtype).contiguous(),
            torch.zeros((E, H), device=device, dtype=acc_dtype),
        )

    ptr = row_ptr.to(torch.long)
    counts = ptr[1:] - ptr[:-1]
    dst_idx = torch.repeat_interleave(
        torch.arange(V, device=device, dtype=torch.long), counts
    )
    src_idx = col_idx.to(torch.long)

    # Chunked SDDMM to bound peak memory
    edge_chunk = max(1, min(E, max(1, 262144 // max(H * D, 1))))
    logit_chunks: list[torch.Tensor] = []
    for e0 in range(0, E, edge_chunk):
        e1 = min(e0 + edge_chunk, E)
        d_c = dst_idx[e0:e1]
        s_c = src_idx[e0:e1]
        dot = (qc[d_c] * kc[s_c]).sum(dim=-1) * eff_scale + bc[e0:e1]
        logit_chunks.append(dot)
    logits = torch.cat(logit_chunks, dim=0)  # [E, H]

    # Segmented numerically stable softmax over incoming edges per target node
    dst_exp = dst_idx.unsqueeze(-1).expand(-1, H)
    row_max = torch.zeros((V, H), device=device, dtype=acc_dtype)
    row_max = row_max.scatter_reduce(0, dst_exp, logits, reduce="amax", include_self=False)
    exp_s = torch.exp(logits - row_max[dst_idx])
    row_sum = torch.zeros((V, H), device=device, dtype=acc_dtype)
    row_sum = row_sum.index_add(0, dst_idx, exp_s)
    attn = exp_s / row_sum[dst_idx].clamp(min=1e-30)  # [E, H]

    # Chunked SpMM message aggregation
    out = torch.zeros((V, H, D), device=device, dtype=acc_dtype)
    for e0 in range(0, E, edge_chunk):
        e1 = min(e0 + edge_chunk, E)
        d_c = dst_idx[e0:e1]
        s_c = src_idx[e0:e1]
        msg = attn[e0:e1].unsqueeze(-1) * vc[s_c]
        out = out.index_add(0, d_c, msg)

    return out.to(out_dtype).contiguous(), attn


def fused_edge_graph_attention_sddmm_spmm(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    edge_bias: torch.Tensor,
    row_ptr: torch.Tensor,
    col_idx: torch.Tensor,
    scale: float = 0.0,
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    out, _ = _compute_attn_and_out(q, k, v, edge_bias, row_ptr, col_idx, scale, None)
    return out


def fused_edge_graph_attention_sddmm_spmm_oracle(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    edge_bias: torch.Tensor,
    row_ptr: torch.Tensor,
    col_idx: torch.Tensor,
    scale: float = 0.0,
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    out, _ = _compute_attn_and_out(q, k, v, edge_bias, row_ptr, col_idx, scale, None)
    return out


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))

    V = int(case_cfg["V"])
    avg_deg = int(case_cfg["avg_deg"])
    H = int(case_cfg["H"])
    D = int(case_cfg["D"])
    scale = float(case_cfg.get("scale", 0.0))
    pattern = str(case_cfg.get("pattern", "mesh"))
    vr = case_cfg.get("value_range", [-1.0, 1.0])
    lo, hi = float(vr[0]), float(vr[1])

    if pattern == "mesh":
        # Nearly regular mesh degree (like icosahedral / triangle meshes: deg ~ avg_deg)
        lo_d = max(1, avg_deg - max(1, avg_deg // 3))
        hi_d = max(lo_d + 1, avg_deg + max(1, avg_deg // 3) + 1)
        deg = torch.randint(lo_d, hi_d, (V,), generator=g, dtype=torch.int64)
    elif pattern == "sparse_isolated":
        deg = torch.randint(0, max(2, 2 * avg_deg), (V,), generator=g, dtype=torch.int64)
        mask_iso = torch.rand((V,), generator=g, dtype=torch.float64) < 0.2
        deg = torch.where(mask_iso, torch.zeros_like(deg), deg)
    elif pattern == "skewed":
        u = torch.rand((V,), generator=g, dtype=torch.float64).clamp(min=1e-3)
        raw = u ** (-0.5) - 1.0
        mean_raw = max(float(raw.mean().item()), 1e-6)
        deg = torch.round(raw * (avg_deg / mean_raw)).clamp(min=0, max=max(32, avg_deg * 8)).to(torch.int64)
        if V >= 4:
            deg[0] = 0
            deg[1] = max(avg_deg * 4, 12)
    else:
        raise ValueError(f"Unknown graph pattern: {pattern}")

    row_ptr = torch.zeros((V + 1,), dtype=torch.int64)
    row_ptr[1:] = torch.cumsum(deg, dim=0)
    E = int(row_ptr[-1].item())
    col_idx = torch.randint(0, max(1, V), (E,), generator=g, dtype=torch.int64)

    q = torch.rand((V, H, D), generator=g, dtype=torch.float64) * (hi - lo) + lo
    k = torch.rand((V, H, D), generator=g, dtype=torch.float64) * (hi - lo) + lo
    v = torch.rand((V, H, D), generator=g, dtype=torch.float64) * (hi - lo) + lo
    edge_bias = (torch.rand((E, H), generator=g, dtype=torch.float64) * (hi - lo) + lo) * 0.25

    return {
        "q": q.to(device=device, dtype=dtype),
        "k": k.to(device=device, dtype=dtype),
        "v": v.to(device=device, dtype=dtype),
        "edge_bias": edge_bias.to(device=device, dtype=dtype),
        "row_ptr": row_ptr.to(device=device, dtype=torch.int32),
        "col_idx": col_idx.to(device=device, dtype=torch.int32),
        "scale": scale,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out, _ = _compute_attn_and_out(
        inputs["q"],
        inputs["k"],
        inputs["v"],
        inputs["edge_bias"],
        inputs["row_ptr"],
        inputs["col_idx"],
        float(inputs.get("scale", 0.0)),
        compute_dtype,
    )
    return {"out": out}


def self_test() -> None:
    # Build small graph with isolated nodes, singleton node, and multi-edge nodes
    row_ptr = torch.tensor([0, 0, 1, 5, 5, 11, 14], dtype=torch.int32)
    col_idx = torch.tensor([2, 0, 1, 3, 5, 0, 1, 2, 3, 4, 5, 1, 4, 2], dtype=torch.int32)
    V = row_ptr.shape[0] - 1
    E = col_idx.shape[0]
    H, D = 3, 4
    g = torch.Generator(device="cpu").manual_seed(77)
    q = torch.randn((V, H, D), generator=g, dtype=torch.float64)
    k = torch.randn((V, H, D), generator=g, dtype=torch.float64)
    v = torch.randn((V, H, D), generator=g, dtype=torch.float64)
    edge_bias = torch.randn((E, H), generator=g, dtype=torch.float64) * 0.5
    scale = 1.0 / math.sqrt(D)

    out, attn = _compute_attn_and_out(q, k, v, edge_bias, row_ptr, col_idx, 0.0, None)

    # 1. Explicit per-node reference check + exact segmented attention normalization
    ref_out = torch.zeros((V, H, D), dtype=torch.float64)
    for i in range(V):
        s0, s1 = int(row_ptr[i].item()), int(row_ptr[i + 1].item())
        if s1 == s0:
            assert out[i].abs().max().item() == 0.0, f"Isolated node {i} must output 0"
            continue
        nbrs = col_idx[s0:s1].to(torch.long)
        # Check attention weights sum to 1 and are positive
        a_seg = attn[s0:s1]  # [deg, H]
        assert (a_seg > 0.0).all(), "Attention weights must be strictly positive"
        assert (a_seg.sum(dim=0) - 1.0).abs().max().item() < 1e-13, "Attention normalization failed"

        scores = (q[i].unsqueeze(0) * k[nbrs]).sum(dim=-1) * scale + edge_bias[s0:s1]
        weights = torch.softmax(scores, dim=0)
        assert (a_seg - weights).abs().max().item() < 1e-13
        ref_out[i] = (weights.unsqueeze(-1) * v[nbrs]).sum(dim=0)

    err = (out - ref_out).abs().max().item()
    assert err < 1e-13, f"Explicit per-node GAT cross-check failed: max_err={err}"

    # 2. Constant value test: v == 1 => out == 1 for non-empty nodes, 0 for isolated nodes
    v_ones = torch.ones_like(v)
    out_ones = fused_edge_graph_attention_sddmm_spmm_oracle(q, k, v_ones, edge_bias, row_ptr, col_idx, 0.0)
    deg = row_ptr[1:] - row_ptr[:-1]
    expected_ones = (deg > 0).to(torch.float64).view(V, 1, 1).expand_as(out_ones)
    assert (out_ones - expected_ones).abs().max().item() < 1e-13, "Constant-value normalization check failed"

    # 3. Gradcheck w.r.t. q, k, v, edge_bias
    qg = q.clone().requires_grad_(True)
    kg = k.clone().requires_grad_(True)
    vg = v.clone().requires_grad_(True)
    bg = edge_bias.clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda qq, kk, vv, bb: fused_edge_graph_attention_sddmm_spmm_oracle(qq, kk, vv, bb, row_ptr, col_idx, 0.0),
        (qg, kg, vg, bg),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M5-L3-02 fused_edge_graph_attention_sddmm_spmm self_test")


if __name__ == "__main__":
    self_test()
