"""Golden reference for M5-L4-03: chunked_gno_integral_transform.

Source-grounded v1.1 golden extracted directly from `neuraloperator/neuraloperator`:
  `neuralop/layers/integral_transform.py` (`IntegralTransform.forward`)
  `neuralop/layers/gno_block.py` (`GNOBlock`)
  commit a6648eeeb60fe0837f2d7d021517a945a159a0c8 (MIT, issues #726 / #740).

Implements the exact Graph Neural Operator (GNO) integral kernel transform:
  gather [y_j, x_i] (+ optional f_y[j] for nonlinear modes) ->
  2-layer GELU channel MLP kernel -> optional multiplication by f_y[j] ->
  optional quadrature edge weighting -> CSR segmented sum/mean reduction,
chunked along the edge dimension (`chunk_size`) to prevent OOM on large graphs.

Pure PyTorch + stdlib only, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`chunked_gno_integral_transform` /
`chunked_gno_integral_transform_oracle`) and ASK standalone runner.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

_VALID_TRANSFORM_TYPES = {
    "linear",
    "linear_kernelonly",
    "nonlinear",
    "nonlinear_kernelonly",
}


def _core(
    y: torch.Tensor,
    x: torch.Tensor,
    f_y: torch.Tensor,
    neighbors_index: torch.Tensor,
    neighbors_row_splits: torch.Tensor,
    edge_weights: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    transform_type: str,
    reduction: str,
    use_weights: bool,
    chunk_size: int,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    if transform_type not in _VALID_TRANSFORM_TYPES:
        raise ValueError(f"Unsupported transform_type={transform_type!r}")
    if reduction not in ("sum", "mean"):
        raise ValueError(f"Unsupported reduction={reduction!r}")

    out_dtype = x.dtype
    if compute_dtype is not None:
        y = y.to(compute_dtype)
        x = x.to(compute_dtype)
        f_y = f_y.to(compute_dtype)
        edge_weights = edge_weights.to(compute_dtype)
        w1 = w1.to(compute_dtype)
        b1 = b1.to(compute_dtype)
        w2 = w2.to(compute_dtype)
        b2 = b2.to(compute_dtype)

    device = x.device
    dt = x.dtype
    M = x.shape[0]
    C_out = w2.shape[0]
    splits = neighbors_row_splits.to(torch.int64)
    nbr_idx = neighbors_index.to(torch.int64)
    num_reps = splits[1:] - splits[:-1]  # [M]
    E = int(nbr_idx.shape[0])

    out = torch.zeros((M, C_out), device=device, dtype=dt)
    if M == 0 or E == 0:
        return out.to(out_dtype).contiguous()

    # Map each edge e in [0, E) to its destination query node i in [0, M)
    dst_idx = torch.repeat_interleave(
        torch.arange(M, device=device, dtype=torch.int64), num_reps
    )

    is_nonlinear = transform_type in ("nonlinear", "nonlinear_kernelonly")
    mul_fy = transform_type in ("linear", "nonlinear")
    apply_w = bool(use_weights)
    step = max(1, int(chunk_size))

    for e0 in range(0, E, step):
        e1 = min(e0 + step, E)
        src_c = nbr_idx[e0:e1]
        dst_c = dst_idx[e0:e1]

        # Exact IntegralTransform.forward concatenation order: [y[src], x[dst], (f_y[src])]
        rep_c = y[src_c]
        self_c = x[dst_c]
        if is_nonlinear:
            in_c = f_y[src_c]
            agg = torch.cat((rep_c, self_c, in_c), dim=-1)
        else:
            agg = torch.cat((rep_c, self_c), dim=-1)

        # 2-layer LinearChannelMLP with GELU nonlinearity
        h = F.gelu(F.linear(agg, w1, b1))
        msg = F.linear(h, w2, b2)

        if mul_fy:
            msg = msg * (in_c if is_nonlinear else f_y[src_c])

        if apply_w:
            msg = msg * edge_weights[e0:e1].unsqueeze(-1)

        # Out-of-place index_add preserves autograd cleanly
        out = out.index_add(0, dst_c, msg)

    # Exact integral_transform.py line 213: weighted GNO forces sum reduction
    eff_reduction = "sum" if apply_w else reduction
    if eff_reduction == "mean":
        denom = num_reps.clamp_min(1).to(dt).unsqueeze(-1)
        out = out / denom

    return out.to(out_dtype).contiguous()


def chunked_gno_integral_transform(
    y: torch.Tensor,
    x: torch.Tensor,
    f_y: torch.Tensor,
    neighbors_index: torch.Tensor,
    neighbors_row_splits: torch.Tensor,
    edge_weights: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    transform_type: str = "linear",
    reduction: str = "sum",
    use_weights: bool = False,
    chunk_size: int = 4096,
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(
        y, x, f_y, neighbors_index, neighbors_row_splits, edge_weights,
        w1, b1, w2, b2, transform_type, reduction, use_weights, chunk_size, None,
    )


def chunked_gno_integral_transform_oracle(
    y: torch.Tensor,
    x: torch.Tensor,
    f_y: torch.Tensor,
    neighbors_index: torch.Tensor,
    neighbors_row_splits: torch.Tensor,
    edge_weights: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    transform_type: str = "linear",
    reduction: str = "sum",
    use_weights: bool = False,
    chunk_size: int = 4096,
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(
        y, x, f_y, neighbors_index, neighbors_row_splits, edge_weights,
        w1, b1, w2, b2, transform_type, reduction, use_weights, chunk_size, None,
    )


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))

    N = int(case_cfg["N"])
    M = int(case_cfg["M"])
    d_coord = int(case_cfg.get("d_coord", 3))
    C_in = int(case_cfg.get("C_in", 16))
    C_out = int(case_cfg.get("C_out", C_in))
    H = int(case_cfg.get("H", 32))
    avg_deg = int(case_cfg.get("avg_deg", 12))
    transform_type = str(case_cfg.get("transform_type", "linear"))
    reduction = str(case_cfg.get("reduction", "sum"))
    use_weights = bool(case_cfg.get("use_weights", False))
    chunk_size = int(case_cfg.get("chunk_size", 4096))
    allow_empty = bool(case_cfg.get("allow_empty", False))
    vr = case_cfg.get("value_range", [-1.0, 1.0])
    lo, hi = float(vr[0]), float(vr[1])

    if transform_type in ("linear", "nonlinear"):
        C_out = C_in

    y = torch.rand((N, d_coord), generator=g, dtype=torch.float64) * (hi - lo) + lo
    x = torch.rand((M, d_coord), generator=g, dtype=torch.float64) * (hi - lo) + lo
    f_y = torch.rand((N, C_in), generator=g, dtype=torch.float64) * (hi - lo) + lo

    # Fast CSR neighbor graph generation with variable degrees (and optional empty rows)
    min_d = 0 if allow_empty else 1
    max_d = max(min_d + 1, min(N, avg_deg * 2))
    degs = torch.randint(min_d, max_d + 1, (M,), generator=g, dtype=torch.int64)
    if allow_empty and M > 2:
        degs[0] = 0
        degs[M // 2] = 0
    splits = torch.zeros((M + 1,), dtype=torch.int64)
    splits[1:] = torch.cumsum(degs, dim=0)
    E = int(splits[-1].item())
    neighbors_index = torch.randint(0, max(N, 1), (E,), generator=g, dtype=torch.int64)
    edge_weights = (torch.rand((E,), generator=g, dtype=torch.float64) * 0.9 + 0.1) / max(float(avg_deg), 1.0)

    is_nonlinear = transform_type in ("nonlinear", "nonlinear_kernelonly")
    d_mlp_in = 2 * d_coord + (C_in if is_nonlinear else 0)
    w1 = torch.randn((H, d_mlp_in), generator=g, dtype=torch.float64) * (1.0 / math.sqrt(max(d_mlp_in, 1)))
    b1 = torch.randn((H,), generator=g, dtype=torch.float64) * 0.1
    w2 = torch.randn((C_out, H), generator=g, dtype=torch.float64) * (1.0 / math.sqrt(max(H, 1)))
    b2 = torch.randn((C_out,), generator=g, dtype=torch.float64) * 0.1

    return {
        "y": y.to(device=device, dtype=dtype),
        "x": x.to(device=device, dtype=dtype),
        "f_y": f_y.to(device=device, dtype=dtype),
        "neighbors_index": neighbors_index.to(device=device, dtype=torch.int64),
        "neighbors_row_splits": splits.to(device=device, dtype=torch.int64),
        "edge_weights": edge_weights.to(device=device, dtype=dtype),
        "w1": w1.to(device=device, dtype=dtype),
        "b1": b1.to(device=device, dtype=dtype),
        "w2": w2.to(device=device, dtype=dtype),
        "b2": b2.to(device=device, dtype=dtype),
        "transform_type": transform_type,
        "reduction": reduction,
        "use_weights": use_weights,
        "chunk_size": chunk_size,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(
        inputs["y"],
        inputs["x"],
        inputs["f_y"],
        inputs["neighbors_index"],
        inputs["neighbors_row_splits"],
        inputs["edge_weights"],
        inputs["w1"],
        inputs["b1"],
        inputs["w2"],
        inputs["b2"],
        str(inputs.get("transform_type", "linear")),
        str(inputs.get("reduction", "sum")),
        bool(inputs.get("use_weights", False)),
        int(inputs.get("chunk_size", 4096)),
        compute_dtype,
    )
    return {"out": out}


def self_test() -> None:
    # Exact unchunked neuraloperator `IntegralTransform.forward` reference
    def upstream_integral_transform_forward(
        y: torch.Tensor,
        x: torch.Tensor,
        f_y: torch.Tensor,
        nbr_index: torch.Tensor,
        row_splits: torch.Tensor,
        weights: torch.Tensor | None,
        w1: torch.Tensor,
        b1: torch.Tensor,
        w2: torch.Tensor,
        b2: torch.Tensor,
        transform_type: str,
        reduction: str,
    ) -> torch.Tensor:
        rep_features = y[nbr_index]
        in_features = f_y[nbr_index]
        num_reps = row_splits[1:] - row_splits[:-1]
        self_features = torch.repeat_interleave(x, num_reps, dim=0)
        agg_features = torch.cat([rep_features, self_features], dim=-1)
        if transform_type in ("nonlinear_kernelonly", "nonlinear"):
            agg_features = torch.cat([agg_features, in_features], dim=-1)
        rep_features = F.linear(F.gelu(F.linear(agg_features, w1, b1)), w2, b2)
        if transform_type != "nonlinear_kernelonly" and transform_type != "linear_kernelonly":
            rep_features = rep_features * in_features
        if weights is not None:
            rep_features = rep_features * weights.unsqueeze(-1)
            eff_red = "sum"
        else:
            eff_red = reduction
        # Exact CSR segment reduction per row
        M = row_splits.shape[0] - 1
        out_ref = torch.zeros((M, rep_features.shape[-1]), dtype=rep_features.dtype)
        for i in range(M):
            s0, s1 = int(row_splits[i].item()), int(row_splits[i + 1].item())
            if s1 > s0:
                seg = rep_features[s0:s1]
                out_ref[i] = seg.mean(dim=0) if eff_red == "mean" else seg.sum(dim=0)
        return out_ref

    max_err_all = 0.0
    for idx, (ttype, red, uw, csz) in enumerate([
        ("linear", "sum", False, 17),
        ("linear", "mean", False, 23),
        ("linear_kernelonly", "mean", False, 19),
        ("nonlinear", "sum", True, 13),
        ("nonlinear_kernelonly", "sum", False, 29),
        ("nonlinear", "mean", True, 11),  # use_weights=True forces sum reduction
    ]):
        cfg = {
            "N": 25,
            "M": 18,
            "d_coord": 3,
            "C_in": 8,
            "C_out": 6 if "kernelonly" in ttype else 8,
            "H": 12,
            "avg_deg": 7,
            "transform_type": ttype,
            "reduction": red,
            "use_weights": uw,
            "chunk_size": csz,
            "allow_empty": True,
            "seed": 50 + idx,
        }
        inp = get_inputs(cfg, device="cpu", dtype=torch.float64)
        out = chunked_gno_integral_transform_oracle(
            inp["y"], inp["x"], inp["f_y"],
            inp["neighbors_index"], inp["neighbors_row_splits"], inp["edge_weights"],
            inp["w1"], inp["b1"], inp["w2"], inp["b2"],
            transform_type=ttype, reduction=red, use_weights=uw, chunk_size=csz,
        )
        ref = upstream_integral_transform_forward(
            inp["y"], inp["x"], inp["f_y"],
            inp["neighbors_index"], inp["neighbors_row_splits"],
            inp["edge_weights"] if uw else None,
            inp["w1"], inp["b1"], inp["w2"], inp["b2"],
            transform_type=ttype, reduction=red,
        )
        err = (out - ref).abs().max().item()
        max_err_all = max(max_err_all, err)
        assert err < 1e-13, f"GNO 1:1 mismatch ({ttype}, {red}, uw={uw}): {err}"

        # Chunk-size invariance check
        out_big = chunked_gno_integral_transform_oracle(
            inp["y"], inp["x"], inp["f_y"],
            inp["neighbors_index"], inp["neighbors_row_splits"], inp["edge_weights"],
            inp["w1"], inp["b1"], inp["w2"], inp["b2"],
            transform_type=ttype, reduction=red, use_weights=uw, chunk_size=100000,
        )
        assert (out - out_big).abs().max().item() < 1e-13, "Chunk size changed output!"

    # Gradcheck
    inp_gc = get_inputs(
        {
            "N": 6, "M": 5, "d_coord": 2, "C_in": 4, "H": 6, "avg_deg": 3,
            "transform_type": "nonlinear", "reduction": "mean", "use_weights": False, "chunk_size": 5, "seed": 19,
        },
        dtype=torch.float64,
    )
    y_gc = inp_gc["y"].clone().requires_grad_(True)
    x_gc = inp_gc["x"].clone().requires_grad_(True)
    fy_gc = inp_gc["f_y"].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda y_in, x_in, f_in: chunked_gno_integral_transform_oracle(
            y_in, x_in, f_in,
            inp_gc["neighbors_index"], inp_gc["neighbors_row_splits"], inp_gc["edge_weights"],
            inp_gc["w1"], inp_gc["b1"], inp_gc["w2"], inp_gc["b2"],
            transform_type=inp_gc["transform_type"], reduction=inp_gc["reduction"],
            use_weights=inp_gc["use_weights"], chunk_size=inp_gc["chunk_size"],
        ),
        (y_gc, x_gc, fy_gc),
        eps=1e-6,
        atol=1e-6,
    )
    print(f"[PASS] M5-L4-03 chunked_gno_integral_transform self_test (max_err={max_err_all:.3e})")


if __name__ == "__main__":
    self_test()
