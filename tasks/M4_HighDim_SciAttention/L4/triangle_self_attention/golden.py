"""Golden reference for M4-L4-02: triangle_self_attention.

Source-grounded v1.0 extracted from:
  aqlaboratory/openfold @ be2ec1841f16c966c65ae0e7599ebbadc725757d
  openfold/model/triangular_attention.py :: TriangleAttention

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`triangle_self_attention` /
`triangle_self_attention_oracle`) and ASK standalone runner
(`get_inputs` / `golden_forward` / `self_test`).
"""

from __future__ import annotations

import math
from typing import Any

import torch


def _sample_tensor(
    shape: tuple[int, ...],
    g: torch.Generator,
    value_range: list[float] | None,
    device: str | torch.device,
    dtype: torch.dtype,
    scale: float = 1.0,
) -> torch.Tensor:
    if value_range is not None:
        lo, hi = float(value_range[0]), float(value_range[1])
        t = torch.rand(shape, generator=g, dtype=torch.float64) * (hi - lo) + lo
    else:
        t = torch.randn(shape, generator=g, dtype=torch.float64) * scale
    return t.to(device=device, dtype=dtype)


def _starting_node_core(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pair_bias: torch.Tensor,
    mask: torch.Tensor,
    gate: torch.Tensor,
    sc: float,
    inf: float,
) -> torch.Tensor:
    # OpenFold TriangleAttention (starting=True) core attention + gating:
    # q/k/v/gate: [B, N, N, H, D], pair_bias: [B, H, N, N], mask: [B, N, N]
    B, N, _, H, D = q.shape
    # triangle_bias: [B, 1, H, N, N]
    bias_exp = pair_bias.unsqueeze(1)

    # Chunk along starting-node row axis i to bound O(B*H*N^3) peak memory
    chunk = max(1, min(N, 32))
    out_chunks = []
    for i0 in range(0, N, chunk):
        i1 = min(N, i0 + chunk)
        # [B, ci, H, N, D]
        q_blk = q[:, i0:i1].permute(0, 1, 3, 2, 4) * sc
        k_blk = k[:, i0:i1].permute(0, 1, 3, 2, 4)
        v_blk = v[:, i0:i1].permute(0, 1, 3, 2, 4)
        g_blk = gate[:, i0:i1]  # [B, ci, N, H, D]
        m_blk = mask[:, i0:i1]  # [B, ci, N]

        # OpenFold line 125: mask_bias = (self.inf * (mask - 1))[..., :, None, None, :]
        # Finite additive mask_bias is inherently NaN-free in both forward and backward
        # even when an entire row is masked (Protenix #379).
        mask_bias = (inf * (m_blk - 1.0)).unsqueeze(2).unsqueeze(3)  # [B, ci, 1, 1, N]

        logits = torch.matmul(q_blk, k_blk.transpose(-2, -1)) + mask_bias + bias_exp
        attn = torch.softmax(logits, dim=-1)

        ctx = torch.matmul(attn, v_blk).permute(0, 1, 3, 2, 4)  # [B, ci, N, H, D]
        out_blk = ctx * torch.sigmoid(g_blk)
        out_chunks.append(out_blk)

    return torch.cat(out_chunks, dim=1)


def _core(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pair_bias: torch.Tensor,
    mask: torch.Tensor,
    gate: torch.Tensor,
    mode: str,
    scale: float,
    inf: float,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    out_dtype = q.dtype
    if compute_dtype is not None:
        acc_dtype = compute_dtype
    elif q.dtype in (torch.float16, torch.bfloat16):
        acc_dtype = torch.float32
    else:
        acc_dtype = q.dtype

    qc = q.to(acc_dtype)
    kc = k.to(acc_dtype)
    vc = v.to(acc_dtype)
    bc = pair_bias.to(acc_dtype)
    mc = mask.to(acc_dtype)
    gc = gate.to(acc_dtype)

    D = qc.shape[-1]
    sc = float(scale) if float(scale) > 0.0 else (1.0 / math.sqrt(D))

    if mode == "starting":
        out = _starting_node_core(qc, kc, vc, bc, mc, gc, sc, float(inf))
    elif mode == "ending":
        # OpenFold TriangleAttentionEndingNode (starting=False):
        # transpose (i, j) <-> (j, i) on activations & mask, and transpose triangle_bias (-2, -1)
        out_t = _starting_node_core(
            qc.transpose(1, 2),
            kc.transpose(1, 2),
            vc.transpose(1, 2),
            bc.transpose(-2, -1),
            mc.transpose(1, 2),
            gc.transpose(1, 2),
            sc,
            float(inf),
        )
        out = out_t.transpose(1, 2)
    else:
        raise ValueError(f"Unsupported mode: {mode!r} (expected 'starting' or 'ending')")

    return out.to(out_dtype).contiguous()


def triangle_self_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pair_bias: torch.Tensor,
    mask: torch.Tensor,
    gate: torch.Tensor,
    mode: str = "starting",
    scale: float = 0.0,
    inf: float = 1e9,
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(q, k, v, pair_bias, mask, gate, str(mode), float(scale), float(inf), None)


def triangle_self_attention_oracle(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pair_bias: torch.Tensor,
    mask: torch.Tensor,
    gate: torch.Tensor,
    mode: str = "starting",
    scale: float = 0.0,
    inf: float = 1e9,
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(q, k, v, pair_bias, mask, gate, str(mode), float(scale), float(inf), None)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))

    B = int(case_cfg["B"])
    N = int(case_cfg["N"])
    H = int(case_cfg["H"])
    D = int(case_cfg["D"])
    mode = str(case_cfg.get("mode", "starting"))
    scale = float(case_cfg.get("scale", 0.0))
    inf = float(case_cfg.get("inf", 1e9))
    vr = case_cfg.get("value_range")

    q = _sample_tensor((B, N, N, H, D), g, vr, device, dtype)
    k = _sample_tensor((B, N, N, H, D), g, vr, device, dtype)
    v = _sample_tensor((B, N, N, H, D), g, vr, device, dtype)
    pair_bias = _sample_tensor((B, H, N, N), g, vr, device, dtype, scale=0.5)
    gate = _sample_tensor((B, N, N, H, D), g, vr, device, dtype)

    # Support explicit full-masked rows/cols (Protenix #379 edge case)
    full_mask_rows = int(case_cfg.get("full_mask_rows", 1 if N >= 4 else 0))
    valid_frac = float(case_cfg.get("valid_frac", 0.9))
    mask = torch.ones((B, N, N), dtype=torch.float64)
    if valid_frac <= 0.0:
        mask.zero_()
    else:
        if valid_frac < 1.0 and N > 1:
            n_val = max(1, int(round(N * valid_frac)))
            mask[:, n_val:, :] = 0.0
            mask[:, :, n_val:] = 0.0
        if full_mask_rows > 0 and N > 1:
            r_cnt = min(full_mask_rows, N)
            mask[:, -r_cnt:, :] = 0.0
            mask[:, :, -r_cnt:] = 0.0

    return {
        "q": q,
        "k": k,
        "v": v,
        "pair_bias": pair_bias,
        "mask": mask.to(device=device, dtype=dtype),
        "gate": gate,
        "mode": mode,
        "scale": scale,
        "inf": inf,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(
        inputs["q"],
        inputs["k"],
        inputs["v"],
        inputs["pair_bias"],
        inputs["mask"],
        inputs["gate"],
        str(inputs.get("mode", "starting")),
        float(inputs.get("scale", 0.0)),
        float(inputs.get("inf", 1e9)),
        compute_dtype,
    )
    return {"out": out}


def self_test() -> None:
    # Non-16/32-multiple N=7 with explicit full-masked rows & cols
    cfg = {"B": 2, "N": 7, "H": 3, "D": 4, "mode": "starting", "full_mask_rows": 2, "seed": 91}
    inp = get_inputs(cfg, device="cpu", dtype=torch.float64)

    B, N, _, H, D = inp["q"].shape
    sc = 1.0 / math.sqrt(D)
    inf = 1e9
    for mode in ("starting", "ending"):
        q_r = inp["q"].clone().requires_grad_(True)
        k_r = inp["k"].clone().requires_grad_(True)
        v_r = inp["v"].clone().requires_grad_(True)
        b_r = inp["pair_bias"].clone().requires_grad_(True)
        g_r = inp["gate"].clone().requires_grad_(True)
        out = triangle_self_attention_oracle(q_r, k_r, v_r, b_r, inp["mask"], g_r, mode, 0.0, inf)
        assert torch.isfinite(out).all(), f"{mode}: non-finite forward on full-masked rows"

        # Backward NaN check on full-masked rows
        out.sum().backward()
        for name, t in (("q", q_r), ("k", k_r), ("v", v_r), ("bias", b_r), ("gate", g_r)):
            assert torch.isfinite(t.grad).all(), f"{mode}: NaN/Inf gradient in {name}"

        # Direct OpenFold formula check
        ref = torch.zeros_like(out)
        for b in range(B):
            for i in range(N):
                for j in range(N):
                    for h in range(H):
                        if mode == "starting":
                            scores = torch.tensor(
                                [
                                    sc * torch.dot(inp["q"][b, i, j, h], inp["k"][b, i, kk, h]).item()
                                    + inf * (inp["mask"][b, i, kk].item() - 1.0)
                                    + inp["pair_bias"][b, h, j, kk].item()
                                    for kk in range(N)
                                ],
                                dtype=torch.float64,
                            )
                            w = torch.softmax(scores, dim=0)
                            acc = sum(w[kk] * inp["v"][b, i, kk, h] for kk in range(N))
                            ref[b, i, j, h] = acc * torch.sigmoid(inp["gate"][b, i, j, h])
                        else:
                            scores = torch.tensor(
                                [
                                    sc * torch.dot(inp["q"][b, i, j, h], inp["k"][b, kk, j, h]).item()
                                    + inf * (inp["mask"][b, kk, j].item() - 1.0)
                                    + inp["pair_bias"][b, h, kk, i].item()
                                    for kk in range(N)
                                ],
                                dtype=torch.float64,
                            )
                            w = torch.softmax(scores, dim=0)
                            acc = sum(w[kk] * inp["v"][b, kk, j, h] for kk in range(N))
                            ref[b, i, j, h] = acc * torch.sigmoid(inp["gate"][b, i, j, h])
        assert (out.detach() - ref).abs().max().item() < 1e-13, f"{mode}: formula mismatch"

    # Gradcheck on small non-aligned N=5 with full-masked row
    qg = inp["q"][:1, :5, :5, :2, :2].clone().requires_grad_(True)
    kg = inp["k"][:1, :5, :5, :2, :2].clone().requires_grad_(True)
    vg = inp["v"][:1, :5, :5, :2, :2].clone().requires_grad_(True)
    bg = inp["pair_bias"][:1, :2, :5, :5].clone().requires_grad_(True)
    gg = inp["gate"][:1, :5, :5, :2, :2].clone().requires_grad_(True)
    mg = inp["mask"][:1, :5, :5].clone()
    mg[:, -1, :] = 0.0
    mg[:, :, -1] = 0.0
    for mode in ("starting", "ending"):
        # Use inf=1e4 in finite-difference gradcheck so (logits - inf) retains full FP64 mantissa
        assert torch.autograd.gradcheck(
            lambda q_, k_, v_, b_, g_: triangle_self_attention_oracle(q_, k_, v_, b_, mg, g_, mode, 0.0, 1e4),
            (qg, kg, vg, bg, gg),
            eps=1e-6,
            atol=1e-6,
        )
    print("[PASS] M4-L4-02 triangle_self_attention self_test")


if __name__ == "__main__":
    self_test()
