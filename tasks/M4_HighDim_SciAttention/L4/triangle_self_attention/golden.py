"""Golden reference for M4-L4-02: triangle_self_attention.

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
) -> torch.Tensor:
    # q/k/v/gate: [B, N, N, H, D], pair_bias: [B, H, N, N], mask: [B, N, N]
    B, N, _, H, D = q.shape
    acc_dtype = q.dtype
    bias_exp = pair_bias.unsqueeze(1)  # [B, 1, H, N, N]

    # Chunk along starting-node row axis i to avoid O(B*H*N^3) peak memory
    chunk = max(1, min(N, 32))
    out_chunks = []
    for i0 in range(0, N, chunk):
        i1 = min(N, i0 + chunk)
        # [B, ci, H, N, D]
        q_blk = q[:, i0:i1].permute(0, 1, 3, 2, 4)
        k_blk = k[:, i0:i1].permute(0, 1, 3, 2, 4)
        v_blk = v[:, i0:i1].permute(0, 1, 3, 2, 4)
        g_blk = gate[:, i0:i1]  # [B, ci, N, H, D]
        m_blk = mask[:, i0:i1]  # [B, ci, N]

        logits = torch.matmul(q_blk, k_blk.transpose(-2, -1)) * sc + bias_exp  # [B, ci, H, N, N]

        key_valid = (m_blk >= 0.5).unsqueeze(2).unsqueeze(3)  # [B, ci, 1, 1, N]
        has_valid = key_valid.any(dim=-1, keepdim=True)  # [B, ci, 1, 1, 1]
        zeros = torch.zeros_like(logits)
        neg_inf = torch.full_like(logits, float("-inf"))
        # NaN-safe in BOTH forward and backward when an entire row is masked (Protenix #379)
        safe_logits = torch.where(key_valid, logits, torch.where(has_valid, neg_inf, zeros))
        attn = torch.softmax(safe_logits, dim=-1)
        attn = torch.where(has_valid & key_valid, attn, zeros)

        ctx = torch.matmul(attn, v_blk).permute(0, 1, 3, 2, 4)  # [B, ci, N, H, D]
        q_valid = (m_blk >= 0.5).to(acc_dtype).unsqueeze(-1).unsqueeze(-1)
        out_blk = torch.sigmoid(g_blk) * ctx * q_valid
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
        out = _starting_node_core(qc, kc, vc, bc, mc, gc, sc)
    elif mode == "ending":
        # AF2 Algorithm 14: transpose (i, j) <-> (j, i) and bias (j, k) <-> (k, j)
        out_t = _starting_node_core(
            qc.transpose(1, 2),
            kc.transpose(1, 2),
            vc.transpose(1, 2),
            bc.transpose(-2, -1),
            mc.transpose(1, 2),
            gc.transpose(1, 2),
            sc,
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
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(q, k, v, pair_bias, mask, gate, str(mode), float(scale), None)


def triangle_self_attention_oracle(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pair_bias: torch.Tensor,
    mask: torch.Tensor,
    gate: torch.Tensor,
    mode: str = "starting",
    scale: float = 0.0,
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(q, k, v, pair_bias, mask, gate, str(mode), float(scale), None)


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
        compute_dtype,
    )
    return {"out": out}


def self_test() -> None:
    # Protenix #379 test: non-16/32-multiple N=7 with explicit full-masked rows & cols
    cfg = {"B": 2, "N": 7, "H": 3, "D": 4, "mode": "starting", "full_mask_rows": 2, "seed": 91}
    inp = get_inputs(cfg, device="cpu", dtype=torch.float64)

    # 1. Explicit elementwise reference for starting & ending modes
    B, N, _, H, D = inp["q"].shape
    sc = 1.0 / math.sqrt(D)
    for mode in ("starting", "ending"):
        q_r = inp["q"].clone().requires_grad_(True)
        k_r = inp["k"].clone().requires_grad_(True)
        v_r = inp["v"].clone().requires_grad_(True)
        b_r = inp["pair_bias"].clone().requires_grad_(True)
        g_r = inp["gate"].clone().requires_grad_(True)
        out = triangle_self_attention_oracle(q_r, k_r, v_r, b_r, inp["mask"], g_r, mode, 0.0)
        assert torch.isfinite(out).all(), f"{mode}: non-finite forward on full-masked rows"

        # Backward NaN check on full-masked rows (Protenix #379 regression test!)
        out.sum().backward()
        for name, t in (("q", q_r), ("k", k_r), ("v", v_r), ("bias", b_r), ("gate", g_r)):
            assert torch.isfinite(t.grad).all(), f"{mode}: NaN/Inf gradient in {name}"

        # Direct formula check
        ref = torch.zeros_like(out)
        for b in range(B):
            for i in range(N):
                for j in range(N):
                    if inp["mask"][b, i, j] < 0.5:
                        continue
                    if mode == "starting":
                        keys = [kk for kk in range(N) if inp["mask"][b, i, kk] >= 0.5]
                        for h in range(H):
                            scores = torch.tensor(
                                [
                                    sc * torch.dot(inp["q"][b, i, j, h], inp["k"][b, i, kk, h]).item()
                                    + inp["pair_bias"][b, h, j, kk].item()
                                    for kk in keys
                                ],
                                dtype=torch.float64,
                            )
                            w = torch.softmax(scores, dim=0)
                            acc = sum(w[idx] * inp["v"][b, i, kk, h] for idx, kk in enumerate(keys))
                            ref[b, i, j, h] = torch.sigmoid(inp["gate"][b, i, j, h]) * acc
                    else:
                        keys = [kk for kk in range(N) if inp["mask"][b, kk, j] >= 0.5]
                        for h in range(H):
                            scores = torch.tensor(
                                [
                                    sc * torch.dot(inp["q"][b, i, j, h], inp["k"][b, kk, j, h]).item()
                                    + inp["pair_bias"][b, h, kk, i].item()
                                    for kk in keys
                                ],
                                dtype=torch.float64,
                            )
                            w = torch.softmax(scores, dim=0)
                            acc = sum(w[idx] * inp["v"][b, kk, j, h] for idx, kk in enumerate(keys))
                            ref[b, i, j, h] = torch.sigmoid(inp["gate"][b, i, j, h]) * acc
        assert (out.detach() - ref).abs().max().item() < 1e-13, f"{mode}: formula mismatch"

    # 2. Gradcheck on small non-aligned N=5 with full-masked row
    qg = inp["q"][:1, :5, :5, :2, :2].clone().requires_grad_(True)
    kg = inp["k"][:1, :5, :5, :2, :2].clone().requires_grad_(True)
    vg = inp["v"][:1, :5, :5, :2, :2].clone().requires_grad_(True)
    bg = inp["pair_bias"][:1, :2, :5, :5].clone().requires_grad_(True)
    gg = inp["gate"][:1, :5, :5, :2, :2].clone().requires_grad_(True)
    mg = inp["mask"][:1, :5, :5].clone()
    mg[:, -1, :] = 0.0
    mg[:, :, -1] = 0.0
    for mode in ("starting", "ending"):
        assert torch.autograd.gradcheck(
            lambda q_, k_, v_, b_, g_: triangle_self_attention_oracle(q_, k_, v_, b_, mg, g_, mode, 0.0),
            (qg, kg, vg, bg, gg),
            eps=1e-6,
            atol=1e-6,
        )
    print("[PASS] M4-L4-02 triangle_self_attention self_test")


if __name__ == "__main__":
    self_test()
