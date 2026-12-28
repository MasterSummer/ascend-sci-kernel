"""Golden reference for M3-L3-02: irreps_layout_transpose_linear.

Source-grounded v1.0 golden extracted directly from `e3nn/e3nn`:
  `e3nn/o3/_linear.py` (`Linear` / `_codegen_linear`)
  commit 2aa7f58440a06b15352a2cbce01fa4c26f824969.

Applies exact e3nn `Linear` element-wise path normalization `path_weight = C_in ** (-0.5)`
on every degree l=0..lmax and `path_weight = 1.0` scalar bias on l=0 (`0e`), fused with
bidirectional `mul_ir <-> ir_mul` packed layout transpose.

Pure PyTorch + stdlib only, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`irreps_layout_transpose_linear` / `irreps_layout_transpose_linear_oracle`)
and ASK standalone runner (`get_inputs` / `golden_forward` / `self_test`).
"""

from __future__ import annotations

import math
from typing import Any

import torch


def _core(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias_l0: torch.Tensor,
    lmax: int,
    layout_mode: str,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    if lmax < 0 or lmax > 4:
        raise ValueError(f"lmax must be in [0, 4], got {lmax}")
    if layout_mode not in ("mul_ir_to_ir_mul", "ir_mul_to_mul_ir"):
        raise ValueError(f"Unsupported layout_mode: {layout_mode}")

    out_dtype = x.dtype
    work_dtype = (
        compute_dtype
        if compute_dtype is not None
        else (torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype)
    )
    xc = x.to(work_dtype)
    wc = weight.to(work_dtype)
    bc = bias_l0.to(work_dtype)

    N = xc.shape[0]
    L_cnt, C_in, C_out = wc.shape
    if L_cnt != lmax + 1:
        raise ValueError(f"weight.shape[0]={L_cnt} != lmax+1={lmax + 1}")
    D = (lmax + 1) * (lmax + 1)
    if xc.shape[1] != C_in * D:
        raise ValueError(f"x.shape[1]={xc.shape[1]} != C_in*(lmax+1)^2={C_in * D}")

    # Exact e3nn.o3.Linear path_weight = alpha(ins) ** (-0.5) = C_in ** (-0.5)
    path_weight = 1.0 / math.sqrt(float(C_in)) if C_in > 0 else 1.0

    out_blocks: list[torch.Tensor] = []
    offset = 0
    for l in range(lmax + 1):
        dim_l = 2 * l + 1
        span = C_in * dim_l
        blk = xc[:, offset : offset + span]
        offset += span

        if layout_mode == "mul_ir_to_ir_mul":
            # Input block is [N, C_in, 2l+1] -> transpose to [N, 2l+1, C_in] -> GEMM * path_weight -> [N, 2l+1, C_out]
            x_ir_mul = blk.reshape(N, C_in, dim_l).transpose(1, 2)
            y_ir_mul = torch.matmul(x_ir_mul, wc[l]) * path_weight
            if l == 0:
                y_ir_mul = y_ir_mul + bc.view(1, 1, C_out)
            out_blocks.append(y_ir_mul.reshape(N, dim_l * C_out))
        else:
            # Input block is [N, 2l+1, C_in] -> GEMM * path_weight -> [N, 2l+1, C_out] -> transpose to [N, C_out, 2l+1]
            x_ir_mul = blk.reshape(N, dim_l, C_in)
            y_ir_mul = torch.matmul(x_ir_mul, wc[l]) * path_weight
            if l == 0:
                y_ir_mul = y_ir_mul + bc.view(1, 1, C_out)
            out_blocks.append(y_ir_mul.transpose(1, 2).reshape(N, C_out * dim_l))

    return torch.cat(out_blocks, dim=1).to(out_dtype).contiguous()


def irreps_layout_transpose_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias_l0: torch.Tensor,
    lmax: int = 3,
    layout_mode: str = "mul_ir_to_ir_mul",
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(x, weight, bias_l0, lmax, layout_mode, None)


def irreps_layout_transpose_linear_oracle(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias_l0: torch.Tensor,
    lmax: int = 3,
    layout_mode: str = "mul_ir_to_ir_mul",
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(x, weight, bias_l0, lmax, layout_mode, None)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))
    N = int(case_cfg["N"])
    C_in = int(case_cfg["C_in"])
    C_out = int(case_cfg["C_out"])
    lmax = int(case_cfg.get("lmax", 3))
    layout_mode = str(case_cfg.get("layout_mode", "mul_ir_to_ir_mul"))
    D = (lmax + 1) * (lmax + 1)

    vr = case_cfg.get("value_range")
    # e3nn.o3.Linear initializes weights at unit variance because path_weight=1/sqrt(C_in) is applied in forward
    if vr is not None:
        lo, hi = float(vr[0]), float(vr[1])
        x = torch.rand((N, C_in * D), generator=g, dtype=torch.float64) * (hi - lo) + lo
        weight = torch.rand((lmax + 1, C_in, C_out), generator=g, dtype=torch.float64) * (hi - lo) + lo
        bias_l0 = (torch.rand((C_out,), generator=g, dtype=torch.float64) * (hi - lo) + lo) * 0.25
    else:
        x = torch.randn((N, C_in * D), generator=g, dtype=torch.float64)
        weight = torch.randn((lmax + 1, C_in, C_out), generator=g, dtype=torch.float64)
        bias_l0 = torch.randn((C_out,), generator=g, dtype=torch.float64) * 0.25

    return {
        "x": x.to(device=device, dtype=dtype),
        "weight": weight.to(device=device, dtype=dtype),
        "bias_l0": bias_l0.to(device=device, dtype=dtype),
        "lmax": lmax,
        "layout_mode": layout_mode,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(
        inputs["x"],
        inputs["weight"],
        inputs["bias_l0"],
        int(inputs.get("lmax", 3)),
        str(inputs.get("layout_mode", "mul_ir_to_ir_mul")),
        compute_dtype,
    )
    return {"out": out}


def _e3nn_wigner_d_blocks(lmax: int, a: float, b: float, c: float) -> list[torch.Tensor]:
    blocks = []
    s2 = 1.0 / math.sqrt(2.0)
    for l in range(lmax + 1):
        m = torch.arange(-l, l, dtype=torch.float64)
        raising = torch.diag(-torch.sqrt(l * (l + 1) - m * (m + 1)), diagonal=-1)
        m2 = torch.arange(-l + 1, l + 1, dtype=torch.float64)
        lowering = torch.diag(torch.sqrt(l * (l + 1) - m2 * (m2 - 1)), diagonal=1)
        m3 = torch.arange(-l, l + 1, dtype=torch.float64)
        X_su2 = torch.stack(
            [
                (0.5 * (raising + lowering)).to(torch.complex128),
                torch.diag(1j * m3),
                -0.5j * (raising - lowering),
            ],
            dim=0,
        )
        Q = torch.zeros((2 * l + 1, 2 * l + 1), dtype=torch.complex128)
        for mv in range(-l, 0):
            Q[l + mv, l + abs(mv)] = s2
            Q[l + mv, l - abs(mv)] = -1j * s2
        Q[l, l] = 1.0
        for mv in range(1, l + 1):
            sign = (-1.0) ** mv
            Q[l + mv, l + abs(mv)] = sign * s2
            Q[l + mv, l - abs(mv)] = 1j * sign * s2
        Q = ((-1j) ** l) * Q
        X = (Q.conj().T @ X_su2 @ Q).real
        blocks.append(
            torch.linalg.matrix_exp(a * X[1])
            @ torch.linalg.matrix_exp(b * X[0])
            @ torch.linalg.matrix_exp(c * X[1])
        )
    return blocks


def _rotate_packed(t: torch.Tensor, Ds: list[torch.Tensor], C: int, layout: str) -> torch.Tensor:
    N = t.shape[0]
    parts = []
    offset = 0
    for l, D in enumerate(Ds):
        dim_l = 2 * l + 1
        span = C * dim_l
        blk = t[:, offset : offset + span]
        offset += span
        if layout == "mul_ir":
            b = blk.reshape(N, C, dim_l)
            b_rot = torch.einsum("ij,ncj->nci", D, b)
            parts.append(b_rot.reshape(N, span))
        else:
            b = blk.reshape(N, dim_l, C)
            b_rot = torch.einsum("ij,njc->nic", D, b)
            parts.append(b_rot.reshape(N, span))
    return torch.cat(parts, dim=1)


def self_test() -> None:
    lmax = 3
    N, C_in, C_out = 6, 5, 7
    Ds = _e3nn_wigner_d_blocks(lmax, 0.55, 1.12, -1.73)

    # 1. Exact SO(3) equivariance in both layout directions
    for mode, in_lay, out_lay in (
        ("mul_ir_to_ir_mul", "mul_ir", "ir_mul"),
        ("ir_mul_to_mul_ir", "ir_mul", "mul_ir"),
    ):
        inp = get_inputs(
            {"N": N, "C_in": C_in, "C_out": C_out, "lmax": lmax, "layout_mode": mode, "seed": 19},
            dtype=torch.float64,
        )
        x, w, b = inp["x"], inp["weight"], inp["bias_l0"]
        y = irreps_layout_transpose_linear_oracle(x, w, b, lmax=lmax, layout_mode=mode)
        x_rot = _rotate_packed(x, Ds, C_in, in_lay)
        y_from_rot = irreps_layout_transpose_linear_oracle(x_rot, w, b, lmax=lmax, layout_mode=mode)
        y_rot = _rotate_packed(y, Ds, C_out, out_lay)
        err = (y_from_rot - y_rot).abs().max().item()
        assert err < 1e-12, f"SO(3) equivariance failed for {mode}: err={err}"

    # 2. Exact match against explicit e3nn.o3.Linear einsum formula (with path_weight = C_in**-0.5)
    inp_cmp = get_inputs(
        {"N": N, "C_in": C_in, "C_out": C_out, "lmax": lmax, "layout_mode": "mul_ir_to_ir_mul", "seed": 29},
        dtype=torch.float64,
    )
    y_got = irreps_layout_transpose_linear_oracle(
        inp_cmp["x"], inp_cmp["weight"], inp_cmp["bias_l0"], lmax=lmax, layout_mode="mul_ir_to_ir_mul"
    )
    ref_parts = []
    off = 0
    for l in range(lmax + 1):
        dim_l = 2 * l + 1
        xi = inp_cmp["x"][:, off : off + C_in * dim_l].reshape(N, C_in, dim_l)
        off += C_in * dim_l
        # e3nn _codegen_linear: path_weight * einsum("uw,zui->zwi", w, x) + (b if l==0)
        yi = (C_in ** -0.5) * torch.einsum("uw,zui->zwi", inp_cmp["weight"][l], xi)
        if l == 0:
            yi = yi + inp_cmp["bias_l0"].view(1, C_out, 1)
        ref_parts.append(yi.transpose(1, 2).reshape(N, dim_l * C_out))
    assert (y_got - torch.cat(ref_parts, dim=1)).abs().max().item() < 1e-14

    # 3. Exact round-trip layout identity when W = sqrt(C_in) * I, b = 0
    inp_id = get_inputs({"N": N, "C_in": C_in, "C_out": C_in, "lmax": lmax, "seed": 31}, dtype=torch.float64)
    eye_w = (math.sqrt(C_in) * torch.eye(C_in, dtype=torch.float64)).unsqueeze(0).expand(lmax + 1, C_in, C_in).contiguous()
    zero_b = torch.zeros((C_in,), dtype=torch.float64)
    mid = irreps_layout_transpose_linear_oracle(inp_id["x"], eye_w, zero_b, lmax=lmax, layout_mode="mul_ir_to_ir_mul")
    rec = irreps_layout_transpose_linear_oracle(mid, eye_w, zero_b, lmax=lmax, layout_mode="ir_mul_to_mul_ir")
    assert (rec - inp_id["x"]).abs().max().item() < 1e-13, "Round-trip layout identity failed"

    # 4. Gradcheck
    inp_g = get_inputs({"N": 3, "C_in": 3, "C_out": 4, "lmax": 2, "seed": 41}, dtype=torch.float64)
    xg = inp_g["x"].clone().requires_grad_(True)
    wg = inp_g["weight"].clone().requires_grad_(True)
    bg = inp_g["bias_l0"].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda a, b_, c_: irreps_layout_transpose_linear_oracle(a, b_, c_, lmax=2, layout_mode="mul_ir_to_ir_mul"),
        (xg, wg, bg),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M3-L3-02 irreps_layout_transpose_linear self_test")


if __name__ == "__main__":
    self_test()
