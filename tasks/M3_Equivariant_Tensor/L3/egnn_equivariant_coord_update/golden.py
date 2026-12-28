"""Golden reference for M3-L3-04: egnn_equivariant_coord_update.

Source-grounded v1.1 golden extracted directly from `vgsatorras/egnn`:
  `models/egnn_clean/egnn_clean.py` (`E_GCL.forward`, `coord2radial`, `edge_model`,
    `coord_model`, `node_model`, `unsorted_segment_sum`, `unsorted_segment_mean`)
  commit e9ca6c0c3e1d30a7598efbd66034121b4af8dccc.

Implements an exact E(n)-Equivariant Graph Convolutional Layer (`E_GCL`) with SiLU
activations, optional radial coordinate normalization, optional attention gating,
optional tanh coordinate clamping, residual node update, and segment sum/mean
aggregation.

Pure PyTorch + stdlib only, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`egnn_equivariant_coord_update` /
`egnn_equivariant_coord_update_oracle`) and ASK standalone runner
(`get_inputs` / `golden_forward` / `self_test`).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


def _unsorted_segment_sum(
    data: torch.Tensor,
    segment_ids: torch.Tensor,
    num_segments: int,
) -> torch.Tensor:
    result_shape = (num_segments, data.size(1))
    result = data.new_full(result_shape, 0)
    idx = segment_ids.unsqueeze(-1).expand(-1, data.size(1))
    result.scatter_add_(0, idx, data)
    return result


def _unsorted_segment_mean(
    data: torch.Tensor,
    segment_ids: torch.Tensor,
    num_segments: int,
) -> torch.Tensor:
    result_shape = (num_segments, data.size(1))
    idx = segment_ids.unsqueeze(-1).expand(-1, data.size(1))
    result = data.new_full(result_shape, 0)
    count = data.new_full(result_shape, 0)
    result.scatter_add_(0, idx, data)
    count.scatter_add_(0, idx, torch.ones_like(data))
    return result / count.clamp(min=1)


def _core(
    h: torch.Tensor,
    coord: torch.Tensor,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    w_edge1: torch.Tensor,
    b_edge1: torch.Tensor,
    w_edge2: torch.Tensor,
    b_edge2: torch.Tensor,
    w_coord1: torch.Tensor,
    b_coord1: torch.Tensor,
    w_coord2: torch.Tensor,
    w_node1: torch.Tensor,
    b_node1: torch.Tensor,
    w_node2: torch.Tensor,
    b_node2: torch.Tensor,
    w_att: torch.Tensor,
    b_att: torch.Tensor,
    coords_agg: str,
    normalize: bool,
    use_tanh: bool,
    residual: bool,
    use_attention: bool,
    epsilon: float,
    compute_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if coords_agg not in ("mean", "sum"):
        raise ValueError(f"Unsupported coords_agg: {coords_agg!r}")
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(f"edge_index must have shape [2, E], got {tuple(edge_index.shape)}")

    out_dtype = h.dtype
    work_dtype = (
        compute_dtype
        if compute_dtype is not None
        else (torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype)
    )

    hc = h.to(work_dtype)
    xc = coord.to(work_dtype)
    eac = edge_attr.to(work_dtype)
    row = edge_index[0].to(torch.long)
    col = edge_index[1].to(torch.long)

    we1, be1 = w_edge1.to(work_dtype), b_edge1.to(work_dtype)
    we2, be2 = w_edge2.to(work_dtype), b_edge2.to(work_dtype)
    wc1, bc1 = w_coord1.to(work_dtype), b_coord1.to(work_dtype)
    wc2 = w_coord2.to(work_dtype)
    wn1, bn1 = w_node1.to(work_dtype), b_node1.to(work_dtype)
    wn2, bn2 = w_node2.to(work_dtype), b_node2.to(work_dtype)

    N = hc.size(0)

    # 1. coord2radial (egnn_clean.py lines 80-89)
    coord_diff = xc[row] - xc[col]
    radial = torch.sum(coord_diff ** 2, dim=1).unsqueeze(1)
    if normalize:
        norm = torch.sqrt(radial).detach() + epsilon
        coord_diff = coord_diff / norm

    # 2. edge_model (egnn_clean.py lines 48-57)
    edge_in = torch.cat([hc[row], hc[col], radial, eac], dim=1)
    edge_feat = F.silu(F.linear(edge_in, we1, be1))
    edge_feat = F.silu(F.linear(edge_feat, we2, be2))
    if use_attention:
        att_val = torch.sigmoid(F.linear(edge_feat, w_att.to(work_dtype), b_att.to(work_dtype)))
        edge_feat = edge_feat * att_val

    # 3. coord_model (egnn_clean.py lines 70-78)
    coord_hidden = F.silu(F.linear(edge_feat, wc1, bc1))
    coord_weight = F.linear(coord_hidden, wc2, None)
    if use_tanh:
        coord_weight = torch.tanh(coord_weight)
    trans = coord_diff * coord_weight
    if coords_agg == "sum":
        coord_agg = _unsorted_segment_sum(trans, row, num_segments=N)
    else:
        coord_agg = _unsorted_segment_mean(trans, row, num_segments=N)
    coord_out = xc + coord_agg

    # 4. node_model (egnn_clean.py lines 59-68)
    node_agg = _unsorted_segment_sum(edge_feat, row, num_segments=N)
    node_in = torch.cat([hc, node_agg], dim=1)
    node_hidden = F.silu(F.linear(node_in, wn1, bn1))
    h_out = F.linear(node_hidden, wn2, bn2)
    if residual:
        if h_out.shape != hc.shape:
            raise ValueError(f"residual=True requires H_out==H_in, got {tuple(h_out.shape)} vs {tuple(hc.shape)}")
        h_out = hc + h_out

    return h_out.to(out_dtype).contiguous(), coord_out.to(out_dtype).contiguous()


def egnn_equivariant_coord_update(
    h: torch.Tensor,
    coord: torch.Tensor,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    w_edge1: torch.Tensor,
    b_edge1: torch.Tensor,
    w_edge2: torch.Tensor,
    b_edge2: torch.Tensor,
    w_coord1: torch.Tensor,
    b_coord1: torch.Tensor,
    w_coord2: torch.Tensor,
    w_node1: torch.Tensor,
    b_node1: torch.Tensor,
    w_node2: torch.Tensor,
    b_node2: torch.Tensor,
    w_att: torch.Tensor,
    b_att: torch.Tensor,
    coords_agg: str = "mean",
    normalize: bool = False,
    use_tanh: bool = False,
    residual: bool = True,
    use_attention: bool = False,
    epsilon: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Plain CANN-Bench golden."""
    return _core(
        h,
        coord,
        edge_index,
        edge_attr,
        w_edge1,
        b_edge1,
        w_edge2,
        b_edge2,
        w_coord1,
        b_coord1,
        w_coord2,
        w_node1,
        b_node1,
        w_node2,
        b_node2,
        w_att,
        b_att,
        coords_agg,
        normalize,
        use_tanh,
        residual,
        use_attention,
        epsilon,
        None,
    )


def egnn_equivariant_coord_update_oracle(
    h: torch.Tensor,
    coord: torch.Tensor,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    w_edge1: torch.Tensor,
    b_edge1: torch.Tensor,
    w_edge2: torch.Tensor,
    b_edge2: torch.Tensor,
    w_coord1: torch.Tensor,
    b_coord1: torch.Tensor,
    w_coord2: torch.Tensor,
    w_node1: torch.Tensor,
    b_node1: torch.Tensor,
    w_node2: torch.Tensor,
    b_node2: torch.Tensor,
    w_att: torch.Tensor,
    b_att: torch.Tensor,
    coords_agg: str = "mean",
    normalize: bool = False,
    use_tanh: bool = False,
    residual: bool = True,
    use_attention: bool = False,
    epsilon: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(
        h,
        coord,
        edge_index,
        edge_attr,
        w_edge1,
        b_edge1,
        w_edge2,
        b_edge2,
        w_coord1,
        b_coord1,
        w_coord2,
        w_node1,
        b_node1,
        w_node2,
        b_node2,
        w_att,
        b_att,
        coords_agg,
        normalize,
        use_tanh,
        residual,
        use_attention,
        epsilon,
        None,
    )


def _rand_in_range(
    shape: tuple[int, ...],
    g: torch.Generator,
    lo: float,
    hi: float,
    scale: float = 1.0,
) -> torch.Tensor:
    return (torch.rand(shape, generator=g, dtype=torch.float64) * (hi - lo) + lo) * scale


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))

    N = int(case_cfg["N"])
    E = int(case_cfg["E"])
    H_in = int(case_cfg["H_in"])
    H_hid = int(case_cfg["H_hid"])
    H_out = int(case_cfg.get("H_out", H_in))
    D_e = int(case_cfg.get("D_e", 1))
    D_x = int(case_cfg.get("D_x", 3))
    coords_agg = str(case_cfg.get("coords_agg", "mean"))
    normalize = bool(case_cfg.get("normalize", False))
    use_tanh = bool(case_cfg.get("use_tanh", False))
    residual = bool(case_cfg.get("residual", True))
    use_attention = bool(case_cfg.get("use_attention", False))
    epsilon = float(case_cfg.get("epsilon", 1e-8))

    vr = case_cfg.get("value_range", [-1.0, 1.0])
    lo, hi = float(vr[0]), float(vr[1])

    # Build directed graph edges without self-loops (when N > 1)
    row = torch.randint(0, N, (E,), generator=g, dtype=torch.int64)
    if N > 1:
        offset = torch.randint(1, N, (E,), generator=g, dtype=torch.int64)
        col = (row + offset) % N
    else:
        col = torch.zeros((E,), dtype=torch.int64)
    edge_index = torch.stack([row, col], dim=0)

    h = _rand_in_range((N, H_in), g, lo, hi, scale=0.5)
    coord = _rand_in_range((N, D_x), g, lo, hi, scale=1.0)
    edge_attr = _rand_in_range((E, D_e), g, lo, hi, scale=0.5)

    in_e = 2 * H_in + 1 + D_e
    in_n = H_in + H_hid
    # Fan-in scaled weights to prevent activation saturation/overflow in fp16/bf16
    w_edge1 = _rand_in_range((H_hid, in_e), g, -1.0, 1.0, scale=1.0 / math.sqrt(in_e))
    b_edge1 = _rand_in_range((H_hid,), g, -0.25, 0.25)
    w_edge2 = _rand_in_range((H_hid, H_hid), g, -1.0, 1.0, scale=1.0 / math.sqrt(H_hid))
    b_edge2 = _rand_in_range((H_hid,), g, -0.25, 0.25)

    w_coord1 = _rand_in_range((H_hid, H_hid), g, -1.0, 1.0, scale=1.0 / math.sqrt(H_hid))
    b_coord1 = _rand_in_range((H_hid,), g, -0.25, 0.25)
    # Match EGNN small coordinate update gain so coordinate updates remain well-conditioned
    w_coord2 = _rand_in_range((1, H_hid), g, -1.0, 1.0, scale=0.25 / math.sqrt(H_hid))

    w_node1 = _rand_in_range((H_hid, in_n), g, -1.0, 1.0, scale=1.0 / math.sqrt(in_n))
    b_node1 = _rand_in_range((H_hid,), g, -0.25, 0.25)
    w_node2 = _rand_in_range((H_out, H_hid), g, -1.0, 1.0, scale=1.0 / math.sqrt(H_hid))
    b_node2 = _rand_in_range((H_out,), g, -0.25, 0.25)

    w_att = _rand_in_range((1, H_hid), g, -1.0, 1.0, scale=1.0 / math.sqrt(H_hid))
    b_att = _rand_in_range((1,), g, -0.25, 0.25)

    if lo == 0.0 and hi == 0.0:
        for t in (b_edge1, b_edge2, b_coord1, b_node1, b_node2, b_att):
            t.zero_()

    return {
        "h": h.to(device=device, dtype=dtype),
        "coord": coord.to(device=device, dtype=dtype),
        "edge_index": edge_index.to(device=device, dtype=torch.int64),
        "edge_attr": edge_attr.to(device=device, dtype=dtype),
        "w_edge1": w_edge1.to(device=device, dtype=dtype),
        "b_edge1": b_edge1.to(device=device, dtype=dtype),
        "w_edge2": w_edge2.to(device=device, dtype=dtype),
        "b_edge2": b_edge2.to(device=device, dtype=dtype),
        "w_coord1": w_coord1.to(device=device, dtype=dtype),
        "b_coord1": b_coord1.to(device=device, dtype=dtype),
        "w_coord2": w_coord2.to(device=device, dtype=dtype),
        "w_node1": w_node1.to(device=device, dtype=dtype),
        "b_node1": b_node1.to(device=device, dtype=dtype),
        "w_node2": w_node2.to(device=device, dtype=dtype),
        "b_node2": b_node2.to(device=device, dtype=dtype),
        "w_att": w_att.to(device=device, dtype=dtype),
        "b_att": b_att.to(device=device, dtype=dtype),
        "coords_agg": coords_agg,
        "normalize": normalize,
        "use_tanh": use_tanh,
        "residual": residual,
        "use_attention": use_attention,
        "epsilon": epsilon,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    h_out, coord_out = _core(
        inputs["h"],
        inputs["coord"],
        inputs["edge_index"],
        inputs["edge_attr"],
        inputs["w_edge1"],
        inputs["b_edge1"],
        inputs["w_edge2"],
        inputs["b_edge2"],
        inputs["w_coord1"],
        inputs["b_coord1"],
        inputs["w_coord2"],
        inputs["w_node1"],
        inputs["b_node1"],
        inputs["w_node2"],
        inputs["b_node2"],
        inputs["w_att"],
        inputs["b_att"],
        str(inputs.get("coords_agg", "mean")),
        bool(inputs.get("normalize", False)),
        bool(inputs.get("use_tanh", False)),
        bool(inputs.get("residual", True)),
        bool(inputs.get("use_attention", False)),
        float(inputs.get("epsilon", 1e-8)),
        compute_dtype,
    )
    return {"h_out": h_out, "coord_out": coord_out}


def self_test() -> None:
    # 1. Exact E(n) equivariance across all flag combinations (including improper O(3) reflection + translation)
    g = torch.Generator().manual_seed(77)
    Q, _ = torch.linalg.qr(torch.randn(3, 3, generator=g, dtype=torch.float64))
    if torch.det(Q) > 0:
        Q[:, 0] = -Q[:, 0]
    shift = torch.tensor([3.1, -2.7, 5.4], dtype=torch.float64)

    for coords_agg, normalize, use_tanh, residual, use_attention in (
        ("mean", False, False, True, False),
        ("sum", True, True, True, True),
        ("mean", True, False, False, True),
    ):
        inp = get_inputs(
            {
                "N": 12,
                "E": 40,
                "H_in": 8,
                "H_hid": 12,
                "H_out": 8 if residual else 6,
                "D_e": 3,
                "D_x": 3,
                "coords_agg": coords_agg,
                "normalize": normalize,
                "use_tanh": use_tanh,
                "residual": residual,
                "use_attention": use_attention,
                "seed": 42,
            },
            dtype=torch.float64,
        )
        h_out, x_out = egnn_equivariant_coord_update_oracle(**inp)
        inp_e3 = dict(inp)
        inp_e3["coord"] = inp["coord"] @ Q.T + shift
        h_e3, x_e3 = egnn_equivariant_coord_update_oracle(**inp_e3)

        err_h = (h_e3 - h_out).abs().max().item()
        err_x = (x_e3 - (x_out @ Q.T + shift)).abs().max().item()
        assert err_h < 1e-12, f"E(3) node invariance failed: {err_h}"
        assert err_x < 1e-12, f"E(3) coord equivariance failed: {err_x}"

    # 2. Autograd gradcheck (normalize=False so radial norm is smooth without detach)
    inp_g = get_inputs(
        {
            "N": 5,
            "E": 10,
            "H_in": 4,
            "H_hid": 6,
            "H_out": 4,
            "D_e": 2,
            "D_x": 3,
            "coords_agg": "mean",
            "normalize": False,
            "use_tanh": True,
            "residual": True,
            "use_attention": True,
            "seed": 91,
        },
        dtype=torch.float64,
    )
    hg = inp_g["h"].clone().requires_grad_(True)
    xg = inp_g["coord"].clone().requires_grad_(True)
    eag = inp_g["edge_attr"].clone().requires_grad_(True)

    def fn(h_, x_, ea_):
        kw = dict(inp_g)
        kw["h"], kw["coord"], kw["edge_attr"] = h_, x_, ea_
        ho, xo = egnn_equivariant_coord_update_oracle(**kw)
        return ho.sum() + xo.sum()

    assert torch.autograd.gradcheck(fn, (hg, xg, eag), eps=1e-6, atol=1e-6)
    print("[PASS] M3-L3-04 egnn_equivariant_coord_update self_test")


if __name__ == "__main__":
    self_test()
