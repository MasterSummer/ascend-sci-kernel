"""Golden reference for M4-L3-01: attention_with_pair_bias.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`attention_with_pair_bias` /
`attention_with_pair_bias_oracle`) and ASK standalone runner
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


def _core(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pair_bias: torch.Tensor,
    mask: torch.Tensor,
    gate: torch.Tensor,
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

    logits = torch.matmul(qc, kc.transpose(-2, -1)) * sc + bc  # [B, H, N, N]

    key_valid = (mc >= 0.5).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, N]
    has_valid = key_valid.any(dim=-1, keepdim=True)  # [B, 1, 1, 1]
    zeros = torch.zeros_like(logits)
    neg_inf = torch.full_like(logits, float("-inf"))
    safe_logits = torch.where(key_valid, logits, torch.where(has_valid, neg_inf, zeros))
    attn = torch.softmax(safe_logits, dim=-1)
    attn = torch.where(has_valid & key_valid, attn, zeros)

    out = torch.matmul(attn, vc)  # [B, H, N, D]
    out = torch.sigmoid(gc) * out
    q_mask = (mc >= 0.5).to(acc_dtype).unsqueeze(1).unsqueeze(-1)  # [B, 1, N, 1]
    out = out * q_mask
    return out.to(out_dtype).contiguous()


def attention_with_pair_bias(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pair_bias: torch.Tensor,
    mask: torch.Tensor,
    gate: torch.Tensor,
    scale: float = 0.0,
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(q, k, v, pair_bias, mask, gate, float(scale), None)


def attention_with_pair_bias_oracle(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pair_bias: torch.Tensor,
    mask: torch.Tensor,
    gate: torch.Tensor,
    scale: float = 0.0,
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(q, k, v, pair_bias, mask, gate, float(scale), None)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))

    B = int(case_cfg["B"])
    H = int(case_cfg["H"])
    N = int(case_cfg["N"])
    D = int(case_cfg["D"])
    scale = float(case_cfg.get("scale", 0.0))
    vr = case_cfg.get("value_range")

    q = _sample_tensor((B, H, N, D), g, vr, device, dtype)
    k = _sample_tensor((B, H, N, D), g, vr, device, dtype)
    v = _sample_tensor((B, H, N, D), g, vr, device, dtype)
    pair_bias = _sample_tensor((B, H, N, N), g, vr, device, dtype, scale=0.5)
    gate = _sample_tensor((B, H, N, D), g, vr, device, dtype)

    valid_frac = float(case_cfg.get("valid_frac", 0.9))
    mask = torch.ones((B, N), dtype=torch.float64)
    if valid_frac <= 0.0:
        mask.zero_()
    elif valid_frac < 1.0 and N > 1:
        n_valid = max(1, int(round(N * valid_frac)))
        mask[:, n_valid:] = 0.0

    return {
        "q": q,
        "k": k,
        "v": v,
        "pair_bias": pair_bias,
        "mask": mask.to(device=device, dtype=dtype),
        "gate": gate,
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
        float(inputs.get("scale", 0.0)),
        compute_dtype,
    )
    return {"out": out}


def self_test() -> None:
    cfg = {"B": 2, "H": 3, "N": 7, "D": 4, "scale": 0.0, "valid_frac": 0.75, "seed": 17}
    inp = get_inputs(cfg, device="cpu", dtype=torch.float64)
    out = attention_with_pair_bias_oracle(
        inp["q"], inp["k"], inp["v"], inp["pair_bias"], inp["mask"], inp["gate"], inp["scale"]
    )

    # 1. Explicit elementwise reference cross-check
    B, H, N, D = inp["q"].shape
    sc = 1.0 / math.sqrt(D)
    ref = torch.zeros_like(out)
    for b in range(B):
        valid_idx = [j for j in range(N) if inp["mask"][b, j] >= 0.5]
        for h in range(H):
            for i in valid_idx:
                scores = torch.tensor(
                    [
                        sc * torch.dot(inp["q"][b, h, i], inp["k"][b, h, j]).item()
                        + inp["pair_bias"][b, h, i, j].item()
                        for j in valid_idx
                    ],
                    dtype=torch.float64,
                )
                w = torch.softmax(scores, dim=0)
                acc = torch.zeros(D, dtype=torch.float64)
                for p, j in enumerate(valid_idx):
                    acc = acc + w[p] * inp["v"][b, h, j]
                ref[b, h, i] = torch.sigmoid(inp["gate"][b, h, i]) * acc
    assert (out - ref).abs().max().item() < 1e-13, "Naive reference mismatch"

    # 2. All-masked batch safety (no NaN in forward or backward)
    zero_mask = torch.zeros_like(inp["mask"])
    q0 = inp["q"].clone().requires_grad_(True)
    k0 = inp["k"].clone().requires_grad_(True)
    v0 = inp["v"].clone().requires_grad_(True)
    b0 = inp["pair_bias"].clone().requires_grad_(True)
    g0 = inp["gate"].clone().requires_grad_(True)
    out0 = attention_with_pair_bias_oracle(q0, k0, v0, b0, zero_mask, g0, 0.0)
    assert torch.isfinite(out0).all() and out0.abs().max().item() == 0.0
    out0.sum().backward()
    for t in (q0, k0, v0, b0, g0):
        assert torch.isfinite(t.grad).all() and t.grad.abs().max().item() == 0.0

    # 3. Gradcheck
    q_g = inp["q"][:1, :2, :4, :3].clone().requires_grad_(True)
    k_g = inp["k"][:1, :2, :4, :3].clone().requires_grad_(True)
    v_g = inp["v"][:1, :2, :4, :3].clone().requires_grad_(True)
    b_g = inp["pair_bias"][:1, :2, :4, :4].clone().requires_grad_(True)
    g_g = inp["gate"][:1, :2, :4, :3].clone().requires_grad_(True)
    m_g = inp["mask"][:1, :4]
    assert torch.autograd.gradcheck(
        lambda q_, k_, v_, b_, g_: attention_with_pair_bias_oracle(q_, k_, v_, b_, m_g, g_, 0.25),
        (q_g, k_g, v_g, b_g, g_g),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M4-L3-01 attention_with_pair_bias self_test")


if __name__ == "__main__":
    self_test()
