"""Golden reference for M4-L3-02: outer_product_mean.

Source-grounded v1.0 extracted from:
  aqlaboratory/openfold @ be2ec1841f16c966c65ae0e7599ebbadc725757d
  openfold/model/outer_product_mean.py :: OuterProductMean

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`outer_product_mean` / `outer_product_mean_oracle`)
and ASK standalone runner (`get_inputs` / `golden_forward` / `self_test`).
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
    a: torch.Tensor,
    b: torch.Tensor,
    msa_mask: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    eps: float,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    out_dtype = a.dtype
    if compute_dtype is not None:
        acc_dtype = compute_dtype
    elif a.dtype in (torch.float16, torch.bfloat16):
        acc_dtype = torch.float32
    else:
        acc_dtype = a.dtype

    ac = a.to(acc_dtype)
    bc = b.to(acc_dtype)
    mc = msa_mask.to(acc_dtype)
    wc = w_out.to(acc_dtype)
    bias_c = b_out.to(acc_dtype)

    B, S, N, C_h = ac.shape
    C_z = wc.shape[1]
    assert wc.shape[0] == C_h * C_h, f"w_out shape {wc.shape} incompatible with C_h={C_h}"

    a_m = ac * mc.unsqueeze(-1)  # [B, S, N, C_h]
    b_m = bc * mc.unsqueeze(-1)  # [B, S, N, C_h]

    # OpenFold OuterProductMean._forward:
    # norm = einsum("...abc,...adc->...bdc", mask, mask) + self.eps
    norm = torch.matmul(mc.transpose(1, 2), mc) + float(eps)  # [B, N, N]

    # Chunk along query residue axis i to avoid materializing 5D [B, S, N, N, C_h^2].
    # Crucially, OpenFold applies linear_out (including b_out) BEFORE dividing by norm!
    b_flat = b_m.reshape(B, S, N * C_h)  # [B, S, N*C_h]
    chunk = max(1, min(N, 64))
    out_chunks = []
    for i0 in range(0, N, chunk):
        i1 = min(N, i0 + chunk)
        ni = i1 - i0
        a_blk = a_m[:, :, i0:i1, :].permute(0, 2, 3, 1).reshape(B, ni * C_h, S)  # [B, ni*C_h, S]
        # [B, ni*C_h, N*C_h] -> [B, ni, C_h, N, C_h] -> [B, ni, N, C_h*C_h]
        outer_blk = (
            torch.matmul(a_blk, b_flat)
            .view(B, ni, C_h, N, C_h)
            .permute(0, 1, 3, 2, 4)
            .reshape(B, ni, N, C_h * C_h)
        )
        proj_blk = torch.matmul(outer_blk, wc) + bias_c.view(1, 1, 1, C_z)
        proj_blk = proj_blk / norm[:, i0:i1, :].unsqueeze(-1)
        out_chunks.append(proj_blk)

    out = torch.cat(out_chunks, dim=1)
    return out.to(out_dtype).contiguous()


def outer_product_mean(
    a: torch.Tensor,
    b: torch.Tensor,
    msa_mask: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    eps: float = 1e-3,
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(a, b, msa_mask, w_out, b_out, float(eps), None)


def outer_product_mean_oracle(
    a: torch.Tensor,
    b: torch.Tensor,
    msa_mask: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    eps: float = 1e-3,
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(a, b, msa_mask, w_out, b_out, float(eps), None)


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
    C_h = int(case_cfg["C_h"])
    C_z = int(case_cfg["C_z"])
    eps = float(case_cfg.get("eps", 1e-3))
    vr = case_cfg.get("value_range")

    a = _sample_tensor((B, S, N, C_h), g, vr, device, dtype)
    b = _sample_tensor((B, S, N, C_h), g, vr, device, dtype)
    w_scale = 1.0 / math.sqrt(C_h * C_h)
    w_vr = [vr[0] * w_scale, vr[1] * w_scale] if vr is not None else None
    w_out = _sample_tensor((C_h * C_h, C_z), g, w_vr, device, dtype, scale=w_scale)
    b_out = _sample_tensor((C_z,), g, vr, device, dtype, scale=0.2)

    valid_frac = float(case_cfg.get("valid_frac", 0.85))
    if valid_frac <= 0.0:
        msa_mask = torch.zeros((B, S, N), dtype=torch.float64)
    elif valid_frac >= 1.0:
        msa_mask = torch.ones((B, S, N), dtype=torch.float64)
    else:
        msa_mask = (torch.rand((B, S, N), generator=g, dtype=torch.float64) < valid_frac).to(torch.float64)

    return {
        "a": a,
        "b": b,
        "msa_mask": msa_mask.to(device=device, dtype=dtype),
        "w_out": w_out,
        "b_out": b_out,
        "eps": eps,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(
        inputs["a"],
        inputs["b"],
        inputs["msa_mask"],
        inputs["w_out"],
        inputs["b_out"],
        float(inputs.get("eps", 1e-3)),
        compute_dtype,
    )
    return {"out": out}


def self_test() -> None:
    cfg = {"B": 2, "S": 5, "N": 6, "C_h": 4, "C_z": 5, "eps": 1e-3, "seed": 23}
    inp = get_inputs(cfg, device="cpu", dtype=torch.float64)
    out = outer_product_mean_oracle(
        inp["a"], inp["b"], inp["msa_mask"], inp["w_out"], inp["b_out"], inp["eps"]
    )

    # 1. Explicit OpenFold einsum cross-check (linear_out BEFORE / norm)
    a_m = (inp["a"] * inp["msa_mask"].unsqueeze(-1)).transpose(-2, -3)
    b_m = (inp["b"] * inp["msa_mask"].unsqueeze(-1)).transpose(-2, -3)
    outer = torch.einsum("...bac,...dae->...bdce", a_m, b_m).reshape(2, 6, 6, 16)
    outer = outer @ inp["w_out"] + inp["b_out"]
    norm = torch.einsum("...abc,...adc->...bdc", inp["msa_mask"].unsqueeze(-1), inp["msa_mask"].unsqueeze(-1)) + inp["eps"]
    ref = outer / norm
    err = (out - ref).abs().max().item()
    assert err < 1e-13, f"OpenFold einsum reference mismatch: err={err}"

    # 2. All-zero mask stability -> equals b_out / eps everywhere
    out_zero = outer_product_mean_oracle(
        inp["a"], inp["b"], torch.zeros_like(inp["msa_mask"]), inp["w_out"], inp["b_out"], inp["eps"]
    )
    assert (out_zero - (inp["b_out"] / inp["eps"]).view(1, 1, 1, -1)).abs().max().item() < 1e-11

    # 3. Gradcheck
    a_g = inp["a"][:1, :3, :3, :2].clone().requires_grad_(True)
    b_g = inp["b"][:1, :3, :3, :2].clone().requires_grad_(True)
    m_g = inp["msa_mask"][:1, :3, :3]
    w_g = inp["w_out"][:4, :3].clone().requires_grad_(True)
    bias_g = inp["b_out"][:3].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda a_, b_, w_, bias_: outer_product_mean_oracle(a_, b_, m_g, w_, bias_, 1e-3),
        (a_g, b_g, w_g, bias_g),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M4-L3-02 outer_product_mean self_test")


if __name__ == "__main__":
    self_test()
