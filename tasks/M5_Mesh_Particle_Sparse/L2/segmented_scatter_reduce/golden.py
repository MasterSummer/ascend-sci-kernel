"""Golden reference for M5-L2-03: segmented_scatter_reduce.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`segmented_scatter_reduce` / `segmented_scatter_reduce_oracle`)
and ASK standalone runner (`get_inputs` / `golden_forward` / `self_test`).
"""

from __future__ import annotations

from typing import Any

import torch


def _core(
    src: torch.Tensor,
    row_ptr: torch.Tensor,
    reduce: str,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    out_dtype = src.dtype
    if compute_dtype is not None:
        acc_dtype = compute_dtype
    elif out_dtype in (torch.float16, torch.bfloat16) and reduce in ("sum", "mean"):
        acc_dtype = torch.float32
    else:
        acc_dtype = out_dtype

    src_c = src.to(acc_dtype)
    N = int(row_ptr.shape[0]) - 1
    E, C = src_c.shape
    device = src_c.device

    if N == 0:
        return torch.zeros((0, C), device=device, dtype=out_dtype).contiguous()

    ptr = row_ptr.to(torch.long)
    counts = ptr[1:] - ptr[:-1]
    if E == 0:
        return torch.zeros((N, C), device=device, dtype=out_dtype).contiguous()

    seg_id = torch.repeat_interleave(
        torch.arange(N, device=device, dtype=torch.long), counts
    )

    if reduce == "sum":
        out = torch.zeros((N, C), device=device, dtype=acc_dtype)
        out = out.index_add(0, seg_id, src_c)
    elif reduce == "mean":
        out = torch.zeros((N, C), device=device, dtype=acc_dtype)
        out = out.index_add(0, seg_id, src_c)
        denom = counts.clamp(min=1).to(acc_dtype).unsqueeze(-1)
        out = out / denom
    elif reduce == "max":
        out = torch.zeros((N, C), device=device, dtype=acc_dtype)
        idx = seg_id.unsqueeze(-1).expand(-1, C)
        out = out.scatter_reduce(0, idx, src_c, reduce="amax", include_self=False)
        out = torch.where((counts > 0).unsqueeze(-1), out, torch.zeros_like(out))
    else:
        raise ValueError(f"Unsupported reduce mode: {reduce}")

    return out.to(out_dtype).contiguous()


def segmented_scatter_reduce(
    src: torch.Tensor,
    row_ptr: torch.Tensor,
    reduce: str = "sum",
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(src, row_ptr, reduce, None)


def segmented_scatter_reduce_oracle(
    src: torch.Tensor,
    row_ptr: torch.Tensor,
    reduce: str = "sum",
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(src, row_ptr, reduce, None)


def _generate_row_ptr(
    N: int,
    avg_deg: int,
    pattern: str,
    g: torch.Generator,
) -> torch.Tensor:
    if N == 0:
        return torch.zeros((1,), dtype=torch.int32)
    if pattern == "uniform":
        hi = max(1, 2 * avg_deg)
        deg = torch.randint(max(1, avg_deg // 2), hi + 1, (N,), generator=g, dtype=torch.int64)
    elif pattern == "empty_heavy":
        deg = torch.randint(0, max(2, 2 * avg_deg), (N,), generator=g, dtype=torch.int64)
        mask_empty = torch.rand((N,), generator=g, dtype=torch.float64) < 0.35
        deg = torch.where(mask_empty, torch.zeros_like(deg), deg)
    elif pattern == "powerlaw":
        u = torch.rand((N,), generator=g, dtype=torch.float64).clamp(min=1e-4)
        raw = (u ** (-0.55) - 1.0)
        mean_raw = max(float(raw.mean().item()), 1e-6)
        deg = torch.round(raw * (avg_deg / mean_raw)).clamp(min=0, max=max(64, avg_deg * 12)).to(torch.int64)
        # Ensure at least one hub node and some empty nodes when N >= 4
        if N >= 4:
            deg[0] = 0
            deg[N // 2] = max(avg_deg * 6, 16)
    elif pattern == "single":
        deg = torch.ones((N,), dtype=torch.int64)
    else:
        raise ValueError(f"Unknown degree pattern: {pattern}")

    ptr = torch.zeros((N + 1,), dtype=torch.int64)
    ptr[1:] = torch.cumsum(deg, dim=0)
    return ptr.to(torch.int32)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))

    N = int(case_cfg["N"])
    avg_deg = int(case_cfg["avg_deg"])
    C = int(case_cfg["C"])
    reduce = str(case_cfg.get("reduce", "sum"))
    pattern = str(case_cfg.get("pattern", "uniform"))
    vr = case_cfg.get("value_range", [-1.0, 1.0])
    lo, hi = float(vr[0]), float(vr[1])

    row_ptr = _generate_row_ptr(N, avg_deg, pattern, g)
    E = int(row_ptr[-1].item())
    src = torch.rand((E, C), generator=g, dtype=torch.float64) * (hi - lo) + lo

    return {
        "src": src.to(device=device, dtype=dtype),
        "row_ptr": row_ptr.to(device=device, dtype=torch.int32),
        "reduce": reduce,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(
        inputs["src"],
        inputs["row_ptr"],
        str(inputs.get("reduce", "sum")),
        compute_dtype,
    )
    return {"out": out}


def self_test() -> None:
    # Build CSR with empty segments (d=0), singleton (d=1), medium, and hub segments
    row_ptr = torch.tensor([0, 0, 1, 4, 4, 15, 18, 18], dtype=torch.int32)
    N = row_ptr.shape[0] - 1
    E = int(row_ptr[-1].item())
    C = 5
    g = torch.Generator(device="cpu").manual_seed(123)
    # Distinct values so max is strictly smooth for gradcheck
    src = torch.randn((E, C), generator=g, dtype=torch.float64) + torch.arange(E, dtype=torch.float64).unsqueeze(-1) * 0.07

    for mode in ("sum", "mean", "max"):
        out = segmented_scatter_reduce_oracle(src, row_ptr, reduce=mode)
        ref = torch.zeros((N, C), dtype=torch.float64)
        for i in range(N):
            s0, s1 = int(row_ptr[i].item()), int(row_ptr[i + 1].item())
            if s1 > s0:
                seg = src[s0:s1]
                if mode == "sum":
                    ref[i] = seg.sum(dim=0)
                elif mode == "mean":
                    ref[i] = seg.mean(dim=0)
                else:
                    ref[i] = seg.max(dim=0).values
        err = (out - ref).abs().max().item()
        assert err < 1e-13, f"CSR mismatch for reduce={mode}: max_err={err}"
        # Verify empty segments are strictly zero
        assert out[0].abs().max().item() == 0.0
        assert out[3].abs().max().item() == 0.0
        assert out[6].abs().max().item() == 0.0

        if mode == "sum":
            # Global conservation: sum over segments == sum over all edges
            cons_err = (out.sum(dim=0) - src.sum(dim=0)).abs().max().item()
            assert cons_err < 1e-13, f"Sum conservation failed: {cons_err}"

        src_gc = src.clone().requires_grad_(True)
        assert torch.autograd.gradcheck(
            lambda x: segmented_scatter_reduce_oracle(x, row_ptr, reduce=mode),
            (src_gc,),
            eps=1e-6,
            atol=1e-6,
        )

    # Edge case: E == 0 (all segments empty)
    empty_ptr = torch.zeros((5,), dtype=torch.int32)
    empty_src = torch.zeros((0, 4), dtype=torch.float64)
    for mode in ("sum", "mean", "max"):
        z = segmented_scatter_reduce_oracle(empty_src, empty_ptr, reduce=mode)
        assert z.shape == (4, 4) and z.abs().max().item() == 0.0

    print("[PASS] M5-L2-03 segmented_scatter_reduce self_test")


if __name__ == "__main__":
    self_test()
