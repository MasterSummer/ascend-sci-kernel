"""Golden reference for M4-L4-01: triangle_multiplicative_update.

Source-grounded v1.0 extracted from:
  aqlaboratory/openfold @ be2ec1841f16c966c65ae0e7599ebbadc725757d
  openfold/model/triangular_multiplicative_update.py :: TriangleMultiplicativeUpdate

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`triangle_multiplicative_update` /
`triangle_multiplicative_update_oracle`) and ASK standalone runner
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
    z: torch.Tensor,
    mask: torch.Tensor,
    ln_in_w: torch.Tensor,
    ln_in_b: torch.Tensor,
    w_a_proj: torch.Tensor,
    b_a_proj: torch.Tensor,
    w_a_gate: torch.Tensor,
    b_a_gate: torch.Tensor,
    w_b_proj: torch.Tensor,
    b_b_proj: torch.Tensor,
    w_b_gate: torch.Tensor,
    b_b_gate: torch.Tensor,
    ln_out_w: torch.Tensor,
    ln_out_b: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    w_g_out: torch.Tensor,
    b_g_out: torch.Tensor,
    mode: str,
    eps: float,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    out_dtype = z.dtype
    if compute_dtype is not None:
        acc_dtype = compute_dtype
    elif z.dtype in (torch.float16, torch.bfloat16):
        acc_dtype = torch.float32
    else:
        acc_dtype = z.dtype

    zc = z.to(acc_dtype)
    mc = mask.to(acc_dtype).unsqueeze(-1)  # [B, N, N, 1]
    C = zc.shape[-1]
    C_h = w_a_proj.shape[-1]

    # OpenFold TriangleMultiplicativeUpdate.forward
    x = F.layer_norm(zc, (C,), ln_in_w.to(acc_dtype), ln_in_b.to(acc_dtype), float(eps))

    a_g = torch.matmul(x, w_a_gate.to(acc_dtype)) + b_a_gate.to(acc_dtype)
    a_p = torch.matmul(x, w_a_proj.to(acc_dtype)) + b_a_proj.to(acc_dtype)
    a = (mc * torch.sigmoid(a_g)) * a_p

    b_g = torch.matmul(x, w_b_gate.to(acc_dtype)) + b_b_gate.to(acc_dtype)
    b_p = torch.matmul(x, w_b_proj.to(acc_dtype)) + b_b_proj.to(acc_dtype)
    b = (mc * torch.sigmoid(b_g)) * b_p

    # OpenFold BaseTriangleMultiplicativeUpdate._combine_projections
    if mode == "outgoing":
        # permute_final_dims(a, (2, 0, 1)) @ permute_final_dims(b, (2, 1, 0))
        # sum_k a[b, i, k, c] * b[b, j, k, c]
        t = torch.matmul(a.permute(0, 3, 1, 2), b.permute(0, 3, 2, 1)).permute(0, 2, 3, 1)
    elif mode == "incoming":
        # permute_final_dims(a, (2, 1, 0)) @ permute_final_dims(b, (2, 0, 1))
        # sum_k a[b, k, i, c] * b[b, k, j, c]
        t = torch.matmul(a.permute(0, 3, 2, 1), b.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
    else:
        raise ValueError(f"Unsupported mode: {mode!r} (expected 'outgoing' or 'incoming')")

    t_norm = F.layer_norm(t, (C_h,), ln_out_w.to(acc_dtype), ln_out_b.to(acc_dtype), float(eps))
    proj = torch.matmul(t_norm, w_out.to(acc_dtype)) + b_out.to(acc_dtype)
    g_out = torch.sigmoid(torch.matmul(x, w_g_out.to(acc_dtype)) + b_g_out.to(acc_dtype))
    out = proj * g_out
    return out.to(out_dtype).contiguous()


def triangle_multiplicative_update(
    z: torch.Tensor,
    mask: torch.Tensor,
    ln_in_w: torch.Tensor,
    ln_in_b: torch.Tensor,
    w_a_proj: torch.Tensor,
    b_a_proj: torch.Tensor,
    w_a_gate: torch.Tensor,
    b_a_gate: torch.Tensor,
    w_b_proj: torch.Tensor,
    b_b_proj: torch.Tensor,
    w_b_gate: torch.Tensor,
    b_b_gate: torch.Tensor,
    ln_out_w: torch.Tensor,
    ln_out_b: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    w_g_out: torch.Tensor,
    b_g_out: torch.Tensor,
    mode: str = "outgoing",
    eps: float = 1e-5,
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(
        z,
        mask,
        ln_in_w,
        ln_in_b,
        w_a_proj,
        b_a_proj,
        w_a_gate,
        b_a_gate,
        w_b_proj,
        b_b_proj,
        w_b_gate,
        b_b_gate,
        ln_out_w,
        ln_out_b,
        w_out,
        b_out,
        w_g_out,
        b_g_out,
        str(mode),
        float(eps),
        None,
    )


def triangle_multiplicative_update_oracle(
    z: torch.Tensor,
    mask: torch.Tensor,
    ln_in_w: torch.Tensor,
    ln_in_b: torch.Tensor,
    w_a_proj: torch.Tensor,
    b_a_proj: torch.Tensor,
    w_a_gate: torch.Tensor,
    b_a_gate: torch.Tensor,
    w_b_proj: torch.Tensor,
    b_b_proj: torch.Tensor,
    w_b_gate: torch.Tensor,
    b_b_gate: torch.Tensor,
    ln_out_w: torch.Tensor,
    ln_out_b: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    w_g_out: torch.Tensor,
    b_g_out: torch.Tensor,
    mode: str = "outgoing",
    eps: float = 1e-5,
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(
        z,
        mask,
        ln_in_w,
        ln_in_b,
        w_a_proj,
        b_a_proj,
        w_a_gate,
        b_a_gate,
        w_b_proj,
        b_b_proj,
        w_b_gate,
        b_b_gate,
        ln_out_w,
        ln_out_b,
        w_out,
        b_out,
        w_g_out,
        b_g_out,
        str(mode),
        float(eps),
        None,
    )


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
    C = int(case_cfg["C"])
    C_h = int(case_cfg.get("C_h", C))
    mode = str(case_cfg.get("mode", "outgoing"))
    eps = float(case_cfg.get("eps", 1e-5))
    vr = case_cfg.get("value_range")

    z = _sample_tensor((B, N, N, C), g, vr, device, dtype)

    valid_frac = float(case_cfg.get("valid_frac", 0.9))
    mask_1d = torch.ones((B, N), dtype=torch.float64)
    if valid_frac <= 0.0:
        mask_1d.zero_()
    elif valid_frac < 1.0 and N > 1:
        mask_1d[:, max(1, int(round(N * valid_frac))):] = 0.0
    mask = (mask_1d.unsqueeze(2) * mask_1d.unsqueeze(1)).to(device=device, dtype=dtype)

    ln_in_w = (torch.ones((C,), dtype=torch.float64) + torch.randn((C,), generator=g, dtype=torch.float64) * 0.1).to(
        device=device, dtype=dtype
    )
    ln_in_b = (torch.randn((C,), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)
    ln_out_w = (
        torch.ones((C_h,), dtype=torch.float64) + torch.randn((C_h,), generator=g, dtype=torch.float64) * 0.1
    ).to(device=device, dtype=dtype)
    ln_out_b = (torch.randn((C_h,), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)

    sc_c = 1.0 / math.sqrt(C)
    sc_h = 1.0 / math.sqrt(C_h)
    w_vr_c = [vr[0] * sc_c, vr[1] * sc_c] if vr is not None else None
    w_vr_h = [vr[0] * sc_h, vr[1] * sc_h] if vr is not None else None
    b_vr = [vr[0] * 0.2, vr[1] * 0.2] if vr is not None else None

    w_a_proj = _sample_tensor((C, C_h), g, w_vr_c, device, dtype, scale=sc_c)
    b_a_proj = _sample_tensor((C_h,), g, b_vr, device, dtype, scale=0.1)
    w_a_gate = _sample_tensor((C, C_h), g, w_vr_c, device, dtype, scale=sc_c)
    b_a_gate = _sample_tensor((C_h,), g, b_vr, device, dtype, scale=0.1)
    w_b_proj = _sample_tensor((C, C_h), g, w_vr_c, device, dtype, scale=sc_c)
    b_b_proj = _sample_tensor((C_h,), g, b_vr, device, dtype, scale=0.1)
    w_b_gate = _sample_tensor((C, C_h), g, w_vr_c, device, dtype, scale=sc_c)
    b_b_gate = _sample_tensor((C_h,), g, b_vr, device, dtype, scale=0.1)
    w_out = _sample_tensor((C_h, C), g, w_vr_h, device, dtype, scale=sc_h)
    b_out = _sample_tensor((C,), g, b_vr, device, dtype, scale=0.1)
    w_g_out = _sample_tensor((C, C), g, w_vr_c, device, dtype, scale=sc_c)
    b_g_out = _sample_tensor((C,), g, b_vr, device, dtype, scale=0.1)

    return {
        "z": z,
        "mask": mask,
        "ln_in_w": ln_in_w,
        "ln_in_b": ln_in_b,
        "w_a_proj": w_a_proj,
        "b_a_proj": b_a_proj,
        "w_a_gate": w_a_gate,
        "b_a_gate": b_a_gate,
        "w_b_proj": w_b_proj,
        "b_b_proj": b_b_proj,
        "w_b_gate": w_b_gate,
        "b_b_gate": b_b_gate,
        "ln_out_w": ln_out_w,
        "ln_out_b": ln_out_b,
        "w_out": w_out,
        "b_out": b_out,
        "w_g_out": w_g_out,
        "b_g_out": b_g_out,
        "mode": mode,
        "eps": eps,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(
        inputs["z"],
        inputs["mask"],
        inputs["ln_in_w"],
        inputs["ln_in_b"],
        inputs["w_a_proj"],
        inputs["b_a_proj"],
        inputs["w_a_gate"],
        inputs["b_a_gate"],
        inputs["w_b_proj"],
        inputs["b_b_proj"],
        inputs["w_b_gate"],
        inputs["b_b_gate"],
        inputs["ln_out_w"],
        inputs["ln_out_b"],
        inputs["w_out"],
        inputs["b_out"],
        inputs["w_g_out"],
        inputs["b_g_out"],
        str(inputs.get("mode", "outgoing")),
        float(inputs.get("eps", 1e-5)),
        compute_dtype,
    )
    return {"out": out}


def self_test() -> None:
    cfg = {"B": 2, "N": 6, "C": 4, "C_h": 5, "mode": "outgoing", "eps": 1e-5, "seed": 81}
    inp = get_inputs(cfg, device="cpu", dtype=torch.float64)

    def _call(z_, m_, mode_):
        return triangle_multiplicative_update_oracle(
            z_,
            m_,
            inp["ln_in_w"],
            inp["ln_in_b"],
            inp["w_a_proj"],
            inp["b_a_proj"],
            inp["w_a_gate"],
            inp["b_a_gate"],
            inp["w_b_proj"],
            inp["b_b_proj"],
            inp["w_b_gate"],
            inp["b_b_gate"],
            inp["ln_out_w"],
            inp["ln_out_b"],
            inp["w_out"],
            inp["b_out"],
            inp["w_g_out"],
            inp["b_g_out"],
            mode_,
            inp["eps"],
        )

    # 1. Explicit einsum cross-check for both outgoing & incoming
    for mode in ("outgoing", "incoming"):
        out = _call(inp["z"], inp["mask"], mode)
        x = F.layer_norm(inp["z"], (4,), inp["ln_in_w"], inp["ln_in_b"], inp["eps"])
        m = inp["mask"].unsqueeze(-1)
        a = (m * torch.sigmoid(x @ inp["w_a_gate"] + inp["b_a_gate"])) * (x @ inp["w_a_proj"] + inp["b_a_proj"])
        b = (m * torch.sigmoid(x @ inp["w_b_gate"] + inp["b_b_gate"])) * (x @ inp["w_b_proj"] + inp["b_b_proj"])
        t = torch.einsum("bikc,bjkc->bijc", a, b) if mode == "outgoing" else torch.einsum("bkic,bkjc->bijc", a, b)
        proj = F.layer_norm(t, (5,), inp["ln_out_w"], inp["ln_out_b"], inp["eps"]) @ inp["w_out"] + inp["b_out"]
        ref = proj * torch.sigmoid(x @ inp["w_g_out"] + inp["b_g_out"])
        assert (out - ref).abs().max().item() < 1e-13, f"{mode} einsum mismatch"

    # 2. Symmetric pair representation: outgoing == incoming identically
    z_sym = 0.5 * (inp["z"] + inp["z"].transpose(1, 2))
    m_sym = inp["mask"] * inp["mask"].transpose(1, 2)
    out_out = _call(z_sym, m_sym, "outgoing")
    out_in = _call(z_sym, m_sym, "incoming")
    assert (out_out - out_in).abs().max().item() < 1e-13, "Symmetric outgoing/incoming duality failed"

    # 3. Gradcheck
    zg = inp["z"][:1, :3, :3].clone().requires_grad_(True)
    mg = inp["mask"][:1, :3, :3]
    for mode in ("outgoing", "incoming"):
        assert torch.autograd.gradcheck(
            lambda z_: _call(z_, mg, mode),
            (zg,),
            eps=1e-6,
            atol=1e-6,
        )
    print("[PASS] M4-L4-01 triangle_multiplicative_update self_test")


if __name__ == "__main__":
    self_test()
