"""Golden reference for M4-L3-03: msa_pair_weighted_averaging.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`msa_pair_weighted_averaging` /
`msa_pair_weighted_averaging_oracle`) and ASK standalone runner
(`get_inputs` / `golden_forward` / `self_test`).
"""

from __future__ import annotations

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
    v: torch.Tensor,
    gate: torch.Tensor,
    pair_bias: torch.Tensor,
    mask: torch.Tensor,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    out_dtype = v.dtype
    if compute_dtype is not None:
        acc_dtype = compute_dtype
    elif v.dtype in (torch.float16, torch.bfloat16):
        acc_dtype = torch.float32
    else:
        acc_dtype = v.dtype

    vc = v.to(acc_dtype)
    gc = gate.to(acc_dtype)
    bc = pair_bias.to(acc_dtype)
    mc = mask.to(acc_dtype)

    B, S, N, H, D = vc.shape

    key_valid = (mc >= 0.5).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, N]
    has_valid = key_valid.any(dim=-1, keepdim=True)  # [B, 1, 1, 1]
    zeros = torch.zeros_like(bc)
    neg_inf = torch.full_like(bc, float("-inf"))
    safe_logits = torch.where(key_valid, bc, torch.where(has_valid, neg_inf, zeros))
    w = torch.softmax(safe_logits, dim=-1)  # [B, H, N, N]
    w = torch.where(has_valid & key_valid, w, zeros)

    # Batched GEMM reusing W[B, H, N, N] across all S sequences:
    # V: [B, H, N, S*D] -> W @ V -> [B, H, N, S*D] -> [B, S, N, H, D]
    v_bh = vc.permute(0, 3, 2, 1, 4).reshape(B, H, N, S * D)
    agg = torch.matmul(w, v_bh).view(B, H, N, S, D).permute(0, 3, 2, 1, 4)

    q_mask = (mc >= 0.5).to(acc_dtype).view(B, 1, N, 1, 1)
    out = torch.sigmoid(gc) * agg * q_mask
    return out.to(out_dtype).contiguous()


def msa_pair_weighted_averaging(
    v: torch.Tensor,
    gate: torch.Tensor,
    pair_bias: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(v, gate, pair_bias, mask, None)


def msa_pair_weighted_averaging_oracle(
    v: torch.Tensor,
    gate: torch.Tensor,
    pair_bias: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(v, gate, pair_bias, mask, None)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))

    B = int(case_cfg["B"])
    S = int(case_cfg["S"])
    N = int(case_cfg["N"])
    H = int(case_cfg["H"])
    D = int(case_cfg["D"])
    vr = case_cfg.get("value_range")

    v = _sample_tensor((B, S, N, H, D), g, vr, device, dtype)
    gate = _sample_tensor((B, S, N, H, D), g, vr, device, dtype)
    pair_bias = _sample_tensor((B, H, N, N), g, vr, device, dtype, scale=0.5)

    valid_frac = float(case_cfg.get("valid_frac", 0.9))
    mask = torch.ones((B, N), dtype=torch.float64)
    if valid_frac <= 0.0:
        mask.zero_()
    elif valid_frac < 1.0 and N > 1:
        n_valid = max(1, int(round(N * valid_frac)))
        mask[:, n_valid:] = 0.0

    return {
        "v": v,
        "gate": gate,
        "pair_bias": pair_bias,
        "mask": mask.to(device=device, dtype=dtype),
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(
        inputs["v"],
        inputs["gate"],
        inputs["pair_bias"],
        inputs["mask"],
        compute_dtype,
    )
    return {"out": out}


def self_test() -> None:
    cfg = {"B": 2, "S": 4, "N": 6, "H": 3, "D": 4, "valid_frac": 0.8, "seed": 31}
    inp = get_inputs(cfg, device="cpu", dtype=torch.float64)
    out = msa_pair_weighted_averaging_oracle(inp["v"], inp["gate"], inp["pair_bias"], inp["mask"])

    # 1. Explicit einsum reference
    w_ref = torch.softmax(
        inp["pair_bias"].masked_fill(inp["mask"][:, None, None, :] < 0.5, float("-inf")), dim=-1
    )
    ref = torch.einsum("bhij,bsjhd->bsihd", w_ref, inp["v"]) * torch.sigmoid(inp["gate"])
    ref = ref * (inp["mask"] >= 0.5).to(torch.float64).view(2, 1, 6, 1, 1)
    assert (out - ref).abs().max().item() < 1e-13

    # 2. All-masked safety
    zm = torch.zeros_like(inp["mask"])
    v0 = inp["v"].clone().requires_grad_(True)
    g0 = inp["gate"].clone().requires_grad_(True)
    b0 = inp["pair_bias"].clone().requires_grad_(True)
    out0 = msa_pair_weighted_averaging_oracle(v0, g0, b0, zm)
    assert torch.isfinite(out0).all() and out0.abs().max().item() == 0.0
    out0.sum().backward()
    for t in (v0, g0, b0):
        assert torch.isfinite(t.grad).all() and t.grad.abs().max().item() == 0.0

    # 3. Gradcheck
    vg = inp["v"][:1, :2, :4, :2, :2].clone().requires_grad_(True)
    gg = inp["gate"][:1, :2, :4, :2, :2].clone().requires_grad_(True)
    bg = inp["pair_bias"][:1, :2, :4, :4].clone().requires_grad_(True)
    mg = inp["mask"][:1, :4]
    assert torch.autograd.gradcheck(
        lambda v_, g_, b_: msa_pair_weighted_averaging_oracle(v_, g_, b_, mg),
        (vg, gg, bg),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M4-L3-03 msa_pair_weighted_averaging self_test")


if __name__ == "__main__":
    self_test()
