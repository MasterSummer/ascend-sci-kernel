"""Golden reference for M4-L4-04: atom_local_window_attention.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`atom_local_window_attention` /
`atom_local_window_attention_oracle`) and ASK standalone runner
(`get_inputs` / `golden_forward` / `self_test`).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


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


def _core(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pair_bias: torch.Tensor,
    gate: torch.Tensor,
    atom_mask: torch.Tensor,
    w_q: int,
    w_kv: int,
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

    assert w_q >= 1 and w_kv >= w_q, f"Require 1 <= w_q <= w_kv, got w_q={w_q}, w_kv={w_kv}"

    qc = q.to(acc_dtype)
    kc = k.to(acc_dtype)
    vc = v.to(acc_dtype)
    bc = pair_bias.to(acc_dtype)
    gc = gate.to(acc_dtype)
    mc = atom_mask.to(acc_dtype)

    B, N_atoms, H, D = qc.shape
    N_blk = (N_atoms + w_q - 1) // w_q
    N_pad = N_blk * w_q
    pad_end = N_pad - N_atoms
    pad_left = (w_kv - w_q) // 2
    pad_right = (w_kv - w_q) - pad_left + pad_end

    assert bc.shape == (B, N_blk, H, w_q, w_kv), f"pair_bias shape {bc.shape} != {(B, N_blk, H, w_q, w_kv)}"

    sc = float(scale) if float(scale) > 0.0 else (1.0 / math.sqrt(D))

    # Pad Q along N_atoms to N_pad -> [B, N_blk, H, w_q, D]
    q_pad = F.pad(qc, (0, 0, 0, 0, 0, pad_end))
    q_blk = q_pad.view(B, N_blk, w_q, H, D).permute(0, 1, 3, 2, 4)

    # Pad K, V, mask on both ends and unfold overlapping windows of width w_kv, stride w_q
    k_pad = F.pad(kc, (0, 0, 0, 0, pad_left, pad_right))  # [B, (N_blk-1)*w_q + w_kv, H, D]
    v_pad = F.pad(vc, (0, 0, 0, 0, pad_left, pad_right))
    m_pad = F.pad(mc, (pad_left, pad_right))  # [B, (N_blk-1)*w_q + w_kv]

    # unfold puts window axis at the end: [B, N_blk, H, D, w_kv] -> [B, N_blk, H, w_kv, D]
    k_win = k_pad.unfold(1, w_kv, w_q).permute(0, 1, 2, 4, 3)
    v_win = v_pad.unfold(1, w_kv, w_q).permute(0, 1, 2, 4, 3)
    m_win = m_pad.unfold(1, w_kv, w_q)  # [B, N_blk, w_kv]

    logits = torch.matmul(q_blk, k_win.transpose(-2, -1)) * sc + bc  # [B, N_blk, H, w_q, w_kv]

    key_valid = (m_win >= 0.5).unsqueeze(2).unsqueeze(3)  # [B, N_blk, 1, 1, w_kv]
    has_valid = key_valid.any(dim=-1, keepdim=True)
    zeros = torch.zeros_like(logits)
    neg_inf = torch.full_like(logits, float("-inf"))
    safe_logits = torch.where(key_valid, logits, torch.where(has_valid, neg_inf, zeros))
    attn = torch.softmax(safe_logits, dim=-1)
    attn = torch.where(has_valid & key_valid, attn, zeros)

    ctx = torch.matmul(attn, v_win)  # [B, N_blk, H, w_q, D]
    ctx = ctx.permute(0, 1, 3, 2, 4).reshape(B, N_pad, H, D)[:, :N_atoms]

    q_valid = (mc >= 0.5).to(acc_dtype).view(B, N_atoms, 1, 1)
    out = torch.sigmoid(gc) * ctx * q_valid
    return out.to(out_dtype).contiguous()


def atom_local_window_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pair_bias: torch.Tensor,
    gate: torch.Tensor,
    atom_mask: torch.Tensor,
    w_q: int = 32,
    w_kv: int = 128,
    scale: float = 0.0,
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(q, k, v, pair_bias, gate, atom_mask, int(w_q), int(w_kv), float(scale), None)


def atom_local_window_attention_oracle(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pair_bias: torch.Tensor,
    gate: torch.Tensor,
    atom_mask: torch.Tensor,
    w_q: int = 32,
    w_kv: int = 128,
    scale: float = 0.0,
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(q, k, v, pair_bias, gate, atom_mask, int(w_q), int(w_kv), float(scale), None)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))

    B = int(case_cfg["B"])
    N_atoms = int(case_cfg["N_atoms"])
    H = int(case_cfg["H"])
    D = int(case_cfg["D"])
    w_q = int(case_cfg.get("w_q", 32))
    w_kv = int(case_cfg.get("w_kv", 128))
    scale = float(case_cfg.get("scale", 0.0))
    vr = case_cfg.get("value_range")

    N_blk = (N_atoms + w_q - 1) // w_q

    q = _sample_tensor((B, N_atoms, H, D), g, vr, device, dtype)
    k = _sample_tensor((B, N_atoms, H, D), g, vr, device, dtype)
    v = _sample_tensor((B, N_atoms, H, D), g, vr, device, dtype)
    pair_bias = _sample_tensor((B, N_blk, H, w_q, w_kv), g, vr, device, dtype, scale=0.5)
    gate = _sample_tensor((B, N_atoms, H, D), g, vr, device, dtype)

    valid_frac = float(case_cfg.get("valid_frac", 0.92))
    atom_mask = torch.ones((B, N_atoms), dtype=torch.float64)
    if valid_frac <= 0.0:
        atom_mask.zero_()
    elif valid_frac < 1.0 and N_atoms > 1:
        atom_mask[:, max(1, int(round(N_atoms * valid_frac))):] = 0.0

    return {
        "q": q,
        "k": k,
        "v": v,
        "pair_bias": pair_bias,
        "gate": gate,
        "atom_mask": atom_mask.to(device=device, dtype=dtype),
        "w_q": w_q,
        "w_kv": w_kv,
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
        inputs["gate"],
        inputs["atom_mask"],
        int(inputs.get("w_q", 32)),
        int(inputs.get("w_kv", 128)),
        float(inputs.get("scale", 0.0)),
        compute_dtype,
    )
    return {"out": out}


def self_test() -> None:
    # Test non-divisible N_atoms=11 with w_q=4, w_kv=8 against equivalent dense banded attention
    cfg = {"B": 2, "N_atoms": 11, "H": 3, "D": 4, "w_q": 4, "w_kv": 8, "valid_frac": 0.85, "seed": 111}
    inp = get_inputs(cfg, device="cpu", dtype=torch.float64)
    out = atom_local_window_attention_oracle(
        inp["q"], inp["k"], inp["v"], inp["pair_bias"], inp["gate"], inp["atom_mask"], 4, 8, 0.0
    )

    # 1. Exact dense banded attention equivalence
    B, N_atoms, H, D = inp["q"].shape
    w_q, w_kv = 4, 8
    pad_left = (w_kv - w_q) // 2
    sc = 1.0 / math.sqrt(D)
    ref = torch.zeros_like(out)
    for b in range(B):
        for i in range(N_atoms):
            if inp["atom_mask"][b, i] < 0.5:
                continue
            m_blk = i // w_q
            u = i % w_q
            j_start = m_blk * w_q - pad_left
            valid_pairs = []
            for v_loc in range(w_kv):
                j = j_start + v_loc
                if 0 <= j < N_atoms and inp["atom_mask"][b, j] >= 0.5:
                    valid_pairs.append((v_loc, j))
            if not valid_pairs:
                continue
            for h in range(H):
                scores = torch.tensor(
                    [
                        sc * torch.dot(inp["q"][b, i, h], inp["k"][b, j, h]).item()
                        + inp["pair_bias"][b, m_blk, h, u, v_loc].item()
                        for v_loc, j in valid_pairs
                    ],
                    dtype=torch.float64,
                )
                w = torch.softmax(scores, dim=0)
                acc = sum(w[idx] * inp["v"][b, j, h] for idx, (_, j) in enumerate(valid_pairs))
                ref[b, i, h] = torch.sigmoid(inp["gate"][b, i, h]) * acc
    assert (out - ref).abs().max().item() < 1e-13, "Dense banded attention equivalence failed"

    # 2. All-masked atom safety
    out0 = atom_local_window_attention_oracle(
        inp["q"], inp["k"], inp["v"], inp["pair_bias"], inp["gate"], torch.zeros_like(inp["atom_mask"]), 4, 8, 0.0
    )
    assert torch.isfinite(out0).all() and out0.abs().max().item() == 0.0

    # 3. Gradcheck
    qg = inp["q"][:1, :7, :2, :2].clone().requires_grad_(True)
    kg = inp["k"][:1, :7, :2, :2].clone().requires_grad_(True)
    vg = inp["v"][:1, :7, :2, :2].clone().requires_grad_(True)
    bg = inp["pair_bias"][:1, :2, :2, :4, :8].clone().requires_grad_(True)
    gg = inp["gate"][:1, :7, :2, :2].clone().requires_grad_(True)
    mg = inp["atom_mask"][:1, :7]
    assert torch.autograd.gradcheck(
        lambda q_, k_, v_, b_, g_: atom_local_window_attention_oracle(q_, k_, v_, b_, g_, mg, 4, 8, 0.0),
        (qg, kg, vg, bg, gg),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M4-L4-04 atom_local_window_attention self_test")


if __name__ == "__main__":
    self_test()
