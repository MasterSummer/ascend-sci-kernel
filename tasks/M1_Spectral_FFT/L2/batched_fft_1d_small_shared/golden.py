"""Golden reference for M1-L2-03: batched_fft_1d_small_shared.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`batched_fft_1d_small_shared` / `batched_fft_1d_small_shared_oracle`)
and ASK standalone runner (`get_inputs` / `golden_forward` / `self_test`).
"""

from __future__ import annotations

import math
from typing import Any

import torch


def _core(
    x: torch.Tensor,
    inverse: bool,
    norm: str,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    out_dtype = x.dtype
    xc = x.to(compute_dtype) if compute_dtype is not None else x
    if xc.dtype in (torch.float16, torch.bfloat16):
        xc = xc.to(torch.float32)
    z = torch.view_as_complex(xc.contiguous())
    if inverse:
        y_c = torch.fft.ifft(z, dim=-1, norm=norm)
    else:
        y_c = torch.fft.fft(z, dim=-1, norm=norm)
    return torch.view_as_real(y_c).to(out_dtype).contiguous()


def batched_fft_1d_small_shared(
    x: torch.Tensor,
    inverse: bool = False,
    norm: str = "ortho",
) -> torch.Tensor:
    """Plain CANN-Bench golden (executes in native/fp32 dtype)."""
    return _core(x, inverse, norm, None)


def batched_fft_1d_small_shared_oracle(
    x: torch.Tensor,
    inverse: bool = False,
    norm: str = "ortho",
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(x, inverse, norm, None)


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
    inverse = bool(case_cfg.get("inverse", False))
    norm = str(case_cfg.get("norm", "ortho"))
    vr = case_cfg.get("value_range")
    if vr is not None:
        lo, hi = float(vr[0]), float(vr[1])
        x = torch.rand((B, N, 2), generator=g, dtype=torch.float64) * (hi - lo) + lo
    else:
        x = torch.randn((B, N, 2), generator=g, dtype=torch.float64)
    return {"x": x.to(device=device, dtype=dtype), "inverse": inverse, "norm": norm}


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(
        inputs["x"],
        bool(inputs.get("inverse", False)),
        str(inputs.get("norm", "ortho")),
        compute_dtype,
    )
    return {"out": out}


def _manual_stockham_radix2_fp64(x: torch.Tensor, inverse: bool, norm: str) -> torch.Tensor:
    """Explicit Stockham auto-sort radix-2 FFT in pure real arithmetic for self_test cross-check."""
    B, N, _ = x.shape
    assert (N & (N - 1)) == 0 and N >= 2
    xr = x[..., 0].clone()
    xi = x[..., 1].clone()
    sign = 1.0 if inverse else -1.0
    m = 1
    half = N // 2
    while m < N:
        # Reshape into [B, half/m, 2, m] -> stockham ping-pong
        xr_v = xr.view(B, 2, half // m, m)
        xi_v = xi.view(B, 2, half // m, m)
        ar, ai = xr_v[:, 0], xi_v[:, 0]
        br, bi = xr_v[:, 1], xi_v[:, 1]
        k = torch.arange(m, dtype=torch.float64)
        angle = sign * math.pi * k / m
        wr = torch.cos(angle).view(1, 1, m)
        wi = torch.sin(angle).view(1, 1, m)
        # t = w * b
        tr = wr * br - wi * bi
        ti = wr * bi + wi * br
        out_r = torch.stack((ar + tr, ar - tr), dim=2).reshape(B, N)
        out_i = torch.stack((ai + ti, ai - ti), dim=2).reshape(B, N)
        xr, xi = out_r, out_i
        m *= 2
    if norm == "ortho":
        scale = 1.0 / math.sqrt(N)
    elif norm == "backward":
        scale = (1.0 / N) if inverse else 1.0
    elif norm == "forward":
        scale = 1.0 if inverse else (1.0 / N)
    else:
        raise ValueError(f"Unsupported norm: {norm}")
    return torch.stack((xr * scale, xi * scale), dim=-1)


def self_test() -> None:
    # 1. Analytical complex exponential -> Kronecker delta
    N, k0 = 64, 13
    n = torch.arange(N, dtype=torch.float64)
    ang = 2.0 * math.pi * k0 * n / N
    x_exp = torch.stack((torch.cos(ang), torch.sin(ang)), dim=-1).unsqueeze(0)
    y = batched_fft_1d_small_shared_oracle(x_exp, inverse=False, norm="ortho")[0]
    assert abs(y[k0, 0].item() - math.sqrt(N)) < 1e-12
    assert abs(y[k0, 1].item()) < 1e-12
    mask = torch.ones(N, dtype=torch.bool)
    mask[k0] = False
    assert y[mask].abs().max().item() < 1e-12

    # 2. Cross-check against explicit radix-2 Stockham butterfly in pure real arithmetic
    inp32 = get_inputs({"B": 3, "N": 32, "seed": 7}, dtype=torch.float64)["x"]
    for inv in (False, True):
        for nm in ("ortho", "backward", "forward"):
            ref = _manual_stockham_radix2_fp64(inp32, inverse=inv, norm=nm)
            got = batched_fft_1d_small_shared_oracle(inp32, inverse=inv, norm=nm)
            err = (got - ref).abs().max().item()
            assert err < 1e-12, f"Stockham mismatch inv={inv} norm={nm}: {err}"

    # 3. Parseval energy conservation & roundtrip identity
    for N_test in (16, 64, 256, 512):
        x = get_inputs({"B": 4, "N": N_test, "seed": N_test}, dtype=torch.float64)["x"]
        for nm in ("ortho", "backward", "forward"):
            y_fwd = batched_fft_1d_small_shared_oracle(x, inverse=False, norm=nm)
            if nm == "ortho":
                e_in = (x**2).sum(dim=(-2, -1))
                e_out = (y_fwd**2).sum(dim=(-2, -1))
                assert (e_in - e_out).abs().max().item() < 1e-10
            x_rec = batched_fft_1d_small_shared_oracle(y_fwd, inverse=True, norm=nm)
            assert (x_rec - x).abs().max().item() < 1e-12

    # 4. Autograd gradcheck
    xg = get_inputs({"B": 2, "N": 16, "seed": 19}, dtype=torch.float64)["x"].requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda t: batched_fft_1d_small_shared_oracle(t, inverse=False, norm="ortho"),
        (xg,),
        eps=1e-6,
        atol=1e-6,
    )
    assert torch.autograd.gradcheck(
        lambda t: batched_fft_1d_small_shared_oracle(t, inverse=True, norm="ortho"),
        (xg,),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M1-L2-03 batched_fft_1d_small_shared self_test")


if __name__ == "__main__":
    self_test()
