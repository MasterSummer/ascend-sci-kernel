"""Golden reference for M4-L3-05: transolver_physics_attention.

Source-grounded v1.0 extracted from:
  thuml/Transolver @ 75e0f67643806a81cd1d3f6adc88dd8c02416fe7
  Physics_Attention.py :: Physics_Attention_Irregular_Mesh

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`transolver_physics_attention` /
`transolver_physics_attention_oracle`) and ASK standalone runner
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
    x: torch.Tensor,
    slice_logits: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    temperature: float,
    eps: float,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    out_dtype = x.dtype
    if compute_dtype is not None:
        acc_dtype = compute_dtype
    elif x.dtype in (torch.float16, torch.bfloat16):
        acc_dtype = torch.float32
    else:
        acc_dtype = x.dtype

    xc = x.to(acc_dtype)
    sc = slice_logits.to(acc_dtype)
    wq = w_q.to(acc_dtype)
    wk = w_k.to(acc_dtype)
    wv = w_v.to(acc_dtype)

    assert float(temperature) > 0.0, f"temperature must be positive, got {temperature}"
    B, N, H, D = xc.shape
    assert wq.shape == (D, D) and wk.shape == (D, D) and wv.shape == (D, D), (
        f"Expected shared [D, D] Q/K/V weights matching Transolver to_q/to_k/to_v, got {wq.shape}"
    )

    # Transolver Physics_Attention_Irregular_Mesh.forward (lines 38-55):
    # (1) Slice: fx_mid [B, H, N, D], slice_weights [B, H, N, G]
    fx_mid = xc.permute(0, 2, 1, 3)  # [B, H, N, D]
    slice_weights = torch.softmax(sc.permute(0, 2, 1, 3) / float(temperature), dim=-1)  # [B, H, N, G]
    slice_norm = slice_weights.sum(dim=2)  # [B, H, G]
    slice_token = torch.einsum("bhnc,bhng->bhgc", fx_mid, slice_weights)
    slice_token = slice_token / (slice_norm + float(eps)).unsqueeze(-1)  # [B, H, G, D]

    # (2) Attention among slice tokens (shared head projections to_q/to_k/to_v: nn.Linear(D, D, bias=False))
    q_slice_token = torch.matmul(slice_token, wq)
    k_slice_token = torch.matmul(slice_token, wk)
    v_slice_token = torch.matmul(slice_token, wv)
    dots = torch.matmul(q_slice_token, k_slice_token.transpose(-1, -2)) * (D ** -0.5)
    attn = torch.softmax(dots, dim=-1)
    out_slice_token = torch.matmul(attn, v_slice_token)  # [B, H, G, D]

    # (3) Deslice back to N mesh points: [B, H, N, D] -> [B, N, H, D]
    out_x = torch.einsum("bhgc,bhng->bhnc", out_slice_token, slice_weights)
    out = out_x.permute(0, 2, 1, 3)  # [B, N, H, D]
    return out.to(out_dtype).contiguous()


def transolver_physics_attention(
    x: torch.Tensor,
    slice_logits: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    temperature: float = 0.5,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(x, slice_logits, w_q, w_k, w_v, float(temperature), float(eps), None)


def transolver_physics_attention_oracle(
    x: torch.Tensor,
    slice_logits: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    temperature: float = 0.5,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(x, slice_logits, w_q, w_k, w_v, float(temperature), float(eps), None)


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
    G = int(case_cfg["G"])
    D = int(case_cfg["D"])
    temperature = float(case_cfg.get("temperature", 0.5))
    eps = float(case_cfg.get("eps", 1e-5))
    vr = case_cfg.get("value_range")

    x = _sample_tensor((B, N, H, D), g, vr, device, dtype)
    if vr is not None:
        s_scale = min(1.0, 2.0 / max(1.0, max(abs(vr[0]), abs(vr[1]))))
        s_vr = [vr[0] * s_scale, vr[1] * s_scale]
    else:
        s_vr = None
    slice_logits = _sample_tensor((B, N, H, G), g, s_vr, device, dtype, scale=0.8)

    w_scale = 1.0 / math.sqrt(D)
    w_vr = [vr[0] * w_scale, vr[1] * w_scale] if vr is not None else None
    w_q = _sample_tensor((D, D), g, w_vr, device, dtype, scale=w_scale)
    w_k = _sample_tensor((D, D), g, w_vr, device, dtype, scale=w_scale)
    w_v = _sample_tensor((D, D), g, w_vr, device, dtype, scale=w_scale)

    return {
        "x": x,
        "slice_logits": slice_logits,
        "w_q": w_q,
        "w_k": w_k,
        "w_v": w_v,
        "temperature": temperature,
        "eps": eps,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(
        inputs["x"],
        inputs["slice_logits"],
        inputs["w_q"],
        inputs["w_k"],
        inputs["w_v"],
        float(inputs.get("temperature", 0.5)),
        float(inputs.get("eps", 1e-5)),
        compute_dtype,
    )
    return {"out": out}


def self_test() -> None:
    cfg = {"B": 2, "N": 19, "H": 3, "G": 5, "D": 4, "temperature": 0.6, "eps": 1e-6, "seed": 61}
    inp = get_inputs(cfg, device="cpu", dtype=torch.float64)
    out = transolver_physics_attention_oracle(
        inp["x"], inp["slice_logits"], inp["w_q"], inp["w_k"], inp["w_v"], inp["temperature"], inp["eps"]
    )

    # 1. Mesh-point permutation equivariance
    perm = torch.randperm(19, generator=torch.Generator(device="cpu").manual_seed(123))
    out_perm = transolver_physics_attention_oracle(
        inp["x"][:, perm],
        inp["slice_logits"][:, perm],
        inp["w_q"],
        inp["w_k"],
        inp["w_v"],
        inp["temperature"],
        inp["eps"],
    )
    perm_err = (out[:, perm] - out_perm).abs().max().item()
    assert perm_err < 1e-13, f"Permutation equivariance failed: err={perm_err}"

    # 2. Constant physical field preservation when w_v = I and eps -> 0
    const_val = torch.tensor([1.5, -0.5, 2.0, 0.25], dtype=torch.float64).view(1, 1, 1, 4)
    x_const = const_val.expand_as(inp["x"]).clone()
    eye = torch.eye(4, dtype=torch.float64)
    out_const = transolver_physics_attention_oracle(
        x_const, inp["slice_logits"], inp["w_q"], inp["w_k"], eye, inp["temperature"], 1e-12
    )
    assert (out_const - x_const).abs().max().item() < 1e-9, "Constant field not preserved"

    # 3. Gradcheck
    xg = inp["x"][:1, :6, :2, :3].clone().requires_grad_(True)
    sg = inp["slice_logits"][:1, :6, :2, :4].clone().requires_grad_(True)
    wqg = inp["w_q"][:3, :3].clone().requires_grad_(True)
    wkg = inp["w_k"][:3, :3].clone().requires_grad_(True)
    wvg = inp["w_v"][:3, :3].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda x_, s_, wq_, wk_, wv_: transolver_physics_attention_oracle(x_, s_, wq_, wk_, wv_, 0.5, 1e-5),
        (xg, sg, wqg, wkg, wvg),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M4-L3-05 transolver_physics_attention self_test")


if __name__ == "__main__":
    self_test()
