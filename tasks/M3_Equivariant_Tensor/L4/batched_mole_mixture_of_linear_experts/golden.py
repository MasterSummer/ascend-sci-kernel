"""Golden reference for M3-L4-05: batched_mole_mixture_of_linear_experts.

Source-grounded v1.1 golden extracted directly from `facebookresearch/fairchem`:
  `packages/fairchem-core/src/fairchem/core/models/uma/nn/mole.py`
  (`MOLE.forward`, `MOLEDGL.forward`, `_softmax`, `_pnorm`)
  commit 881a9a24c3c295fbe066d081055a9e3b43d88cc4 (fairchem#2305).

Computes per-system Mixture of Linear Experts (MoLE) weights:
    W_s = sum_{e=0}^{E-1} alpha_norm[s, e] * W[e]    (shape [B_sys, C_out, C_in])
and applies each system's merged weight matrix W_s (plus optional shared bias) to
variable-length batched atom features x[n] indexed by batch_idx[n] in 0..B_sys-1.

Pure PyTorch + stdlib only, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`batched_mole_mixture_of_linear_experts` /
`batched_mole_mixture_of_linear_experts_oracle`) and ASK standalone runner
(`get_inputs` / `golden_forward` / `self_test`).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


def _normalize_routing(alpha: torch.Tensor, routing_norm: str) -> torch.Tensor:
    if routing_norm == "none":
        return alpha
    if routing_norm == "softmax":
        # Exact fairchem/core/models/uma/nn/mole.py::_softmax
        return torch.softmax(alpha, dim=1) + 0.005
    if routing_norm == "pnorm":
        # Exact fairchem/core/models/uma/nn/mole.py::_pnorm
        return F.normalize(alpha.abs() + 2.0 / float(alpha.shape[0]), p=1.0, dim=1)
    raise ValueError(f"Unsupported routing_norm: {routing_norm!r}")


def _core(
    x: torch.Tensor,
    weights: torch.Tensor,
    alpha: torch.Tensor,
    batch_idx: torch.Tensor,
    bias: torch.Tensor,
    use_bias: bool,
    routing_norm: str,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    if x.ndim not in (2, 3):
        raise ValueError(f"x must have rank 2 or 3, got shape {tuple(x.shape)}")
    if weights.ndim != 3:
        raise ValueError(f"weights must have shape [E, C_out, C_in], got {tuple(weights.shape)}")
    if alpha.ndim != 2:
        raise ValueError(f"alpha must have shape [B_sys, E], got {tuple(alpha.shape)}")
    if batch_idx.ndim != 1 or batch_idx.shape[0] != x.shape[0]:
        raise ValueError(
            f"batch_idx shape {tuple(batch_idx.shape)} != (x.shape[0],) ({x.shape[0]},)"
        )

    E, C_out, C_in = weights.shape
    B_sys, E_alpha = alpha.shape
    if E != E_alpha:
        raise ValueError(f"weights experts ({E}) != alpha experts ({E_alpha})")
    if x.shape[-1] != C_in:
        raise ValueError(f"x.shape[-1] ({x.shape[-1]}) != C_in ({C_in})")
    if use_bias and bias.shape != (C_out,):
        raise ValueError(f"bias shape {tuple(bias.shape)} != ({C_out},)")

    out_dtype = x.dtype
    work_dtype = (
        compute_dtype
        if compute_dtype is not None
        else (torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype)
    )

    xc = x.to(work_dtype)
    wc = weights.to(work_dtype)
    ac = _normalize_routing(alpha.to(work_dtype), routing_norm)
    bc = bias.to(work_dtype) if use_bias else None
    bidx = batch_idx.to(torch.long)

    # Exact MOLE.forward weight mixing: weights = einsum("eoi, be->boi", self.weights, coeffs)
    merged_w = torch.einsum("eoi,be->boi", wc, ac)  # [B_sys, C_out, C_in]

    N_total = xc.shape[0]
    if N_total == 0:
        out_shape = (0, C_out) if xc.ndim == 2 else (0, xc.shape[1], C_out)
        return torch.empty(out_shape, device=x.device, dtype=out_dtype)

    if B_sys == 1:
        res = F.linear(xc, merged_w[0], bc)
        return res.to(out_dtype).contiguous()

    # Check if batch_idx is already non-decreasing (standard FairChem contiguous mole_sizes layout)
    is_sorted = bool((bidx[1:] >= bidx[:-1]).all().item()) if N_total > 1 else True
    if is_sorted:
        counts = torch.bincount(bidx, minlength=B_sys).tolist()
        chunks: list[torch.Tensor] = []
        offset = 0
        for s, cnt in enumerate(counts):
            if cnt > 0:
                chunks.append(F.linear(xc[offset : offset + cnt], merged_w[s], bc))
                offset += cnt
        res = torch.cat(chunks, dim=0)
    else:
        order = torch.argsort(bidx, stable=True)
        bidx_sorted = bidx.index_select(0, order)
        x_sorted = xc.index_select(0, order)
        counts = torch.bincount(bidx_sorted, minlength=B_sys).tolist()
        chunks = []
        offset = 0
        for s, cnt in enumerate(counts):
            if cnt > 0:
                chunks.append(F.linear(x_sorted[offset : offset + cnt], merged_w[s], bc))
                offset += cnt
        out_sorted = torch.cat(chunks, dim=0)
        inv_order = torch.empty_like(order)
        inv_order[order] = torch.arange(N_total, device=order.device, dtype=order.dtype)
        res = out_sorted.index_select(0, inv_order)

    return res.to(out_dtype).contiguous()


def batched_mole_mixture_of_linear_experts(
    x: torch.Tensor,
    weights: torch.Tensor,
    alpha: torch.Tensor,
    batch_idx: torch.Tensor,
    bias: torch.Tensor,
    use_bias: bool = True,
    routing_norm: str = "none",
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(x, weights, alpha, batch_idx, bias, use_bias, routing_norm, None)


def batched_mole_mixture_of_linear_experts_oracle(
    x: torch.Tensor,
    weights: torch.Tensor,
    alpha: torch.Tensor,
    batch_idx: torch.Tensor,
    bias: torch.Tensor,
    use_bias: bool = True,
    routing_norm: str = "none",
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(x, weights, alpha, batch_idx, bias, use_bias, routing_norm, None)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))

    N_total = int(case_cfg["N_total"])
    B_sys = int(case_cfg["B_sys"])
    E = int(case_cfg["E"])
    C_in = int(case_cfg["C_in"])
    C_out = int(case_cfg["C_out"])
    use_bias = bool(case_cfg.get("use_bias", True))
    routing_norm = str(case_cfg.get("routing_norm", "none"))
    unsorted_batch = bool(case_cfg.get("unsorted_batch", False))

    vr = case_cfg.get("value_range", [-1.0, 1.0])
    lo, hi = float(vr[0]), float(vr[1])

    # Variable-length system sizes summing to N_total (at least 1 atom/system when N_total >= B_sys)
    if B_sys == 1:
        sizes = torch.tensor([N_total], dtype=torch.int64)
    elif N_total >= B_sys:
        raw_w = torch.rand((B_sys,), generator=g, dtype=torch.float64) + 0.15
        extra = N_total - B_sys
        alloc = torch.floor(raw_w / raw_w.sum() * extra).to(torch.int64)
        rem = extra - int(alloc.sum().item())
        if rem > 0:
            alloc[:rem] += 1
        sizes = alloc + 1
    else:
        sizes = torch.zeros((B_sys,), dtype=torch.int64)
        chosen = torch.randint(0, B_sys, (N_total,), generator=g, dtype=torch.int64)
        sizes.scatter_add_(0, chosen, torch.ones((N_total,), dtype=torch.int64))

    batch_idx = torch.repeat_interleave(torch.arange(B_sys, dtype=torch.int64), sizes)
    if unsorted_batch and N_total > 1:
        perm = torch.randperm(N_total, generator=g)
        batch_idx = batch_idx[perm]

    x = torch.rand((N_total, C_in), generator=g, dtype=torch.float64) * (hi - lo) + lo
    # Match fairchem init_linear scaling k = sqrt(1 / C_in)
    k = math.sqrt(1.0 / float(C_in))
    weights = (torch.rand((E, C_out, C_in), generator=g, dtype=torch.float64) * (hi - lo) + lo) * k
    bias = (torch.rand((C_out,), generator=g, dtype=torch.float64) * (hi - lo) + lo) * k
    if routing_norm == "none":
        # Normalized convex-like routing weights (scaled by value_range if non-zero)
        if lo == 0.0 and hi == 0.0:
            alpha = torch.zeros((B_sys, E), dtype=torch.float64)
        else:
            raw_a = torch.rand((B_sys, E), generator=g, dtype=torch.float64) * (hi - lo) + lo
            alpha = torch.softmax(raw_a, dim=1)
    else:
        alpha = torch.rand((B_sys, E), generator=g, dtype=torch.float64) * (hi - lo) + lo

    return {
        "x": x.to(device=device, dtype=dtype),
        "weights": weights.to(device=device, dtype=dtype),
        "alpha": alpha.to(device=device, dtype=dtype),
        "batch_idx": batch_idx.to(device=device, dtype=torch.int64),
        "bias": bias.to(device=device, dtype=dtype),
        "use_bias": use_bias,
        "routing_norm": routing_norm,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(
        inputs["x"],
        inputs["weights"],
        inputs["alpha"],
        inputs["batch_idx"],
        inputs["bias"],
        bool(inputs.get("use_bias", True)),
        str(inputs.get("routing_norm", "none")),
        compute_dtype,
    )
    return {"out": out}


def self_test() -> None:
    # 1. Exact match against explicit per-atom dense einsum for contiguous & unsorted batch_idx
    for routing_norm in ("none", "softmax", "pnorm"):
        for use_bias in (True, False):
            for unsorted in (False, True):
                inp = get_inputs(
                    {
                        "N_total": 19,
                        "B_sys": 5,
                        "E": 4,
                        "C_in": 12,
                        "C_out": 9,
                        "use_bias": use_bias,
                        "routing_norm": routing_norm,
                        "unsorted_batch": unsorted,
                        "seed": 37,
                    },
                    dtype=torch.float64,
                )
                got = batched_mole_mixture_of_linear_experts_oracle(**inp)
                coeffs = _normalize_routing(inp["alpha"], routing_norm)
                W_sys = torch.einsum("eoi,be->boi", inp["weights"], coeffs)
                W_atom = W_sys[inp["batch_idx"]]
                ref = torch.einsum("noi,ni->no", W_atom, inp["x"])
                if use_bias:
                    ref = ref + inp["bias"]
                err = (got - ref).abs().max().item()
                assert err < 1e-13, f"MoLE mismatch ({routing_norm}, bias={use_bias}, unsorted={unsorted}): {err}"

    # 2. Exact linearity in alpha when routing_norm="none", use_bias=False
    inp1 = get_inputs(
        {"N_total": 11, "B_sys": 3, "E": 4, "C_in": 8, "C_out": 6, "use_bias": False, "seed": 51},
        dtype=torch.float64,
    )
    inp2 = dict(inp1)
    g = torch.Generator().manual_seed(52)
    inp2["alpha"] = torch.randn_like(inp1["alpha"])
    inp_sum = dict(inp1)
    inp_sum["alpha"] = inp1["alpha"] + inp2["alpha"]
    y1 = batched_mole_mixture_of_linear_experts_oracle(**inp1)
    y2 = batched_mole_mixture_of_linear_experts_oracle(**inp2)
    ys = batched_mole_mixture_of_linear_experts_oracle(**inp_sum)
    assert (ys - (y1 + y2)).abs().max().item() < 1e-13, "Linearity in alpha failed"

    # 3. Autograd gradcheck w.r.t. x, weights, alpha, bias
    inp_g = get_inputs(
        {"N_total": 7, "B_sys": 3, "E": 3, "C_in": 4, "C_out": 5, "use_bias": True, "routing_norm": "softmax", "seed": 61},
        dtype=torch.float64,
    )
    xg = inp_g["x"].clone().requires_grad_(True)
    wg = inp_g["weights"].clone().requires_grad_(True)
    ag = inp_g["alpha"].clone().requires_grad_(True)
    bg = inp_g["bias"].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda x_, w_, a_, b_: batched_mole_mixture_of_linear_experts_oracle(
            x_, w_, a_, inp_g["batch_idx"], b_, use_bias=True, routing_norm="softmax"
        ),
        (xg, wg, ag, bg),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M3-L4-05 batched_mole_mixture_of_linear_experts self_test")


if __name__ == "__main__":
    self_test()
