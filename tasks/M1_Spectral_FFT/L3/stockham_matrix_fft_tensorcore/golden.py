"""Golden reference for M1-L3-02: stockham_matrix_fft_tensorcore.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Implements Bailey 4-step matrix-factorized FFT using 4 real GEMMs per DFT stage
(zero complex bmm/matmul, 100% Ascend CANN 8.3 safe).
"""

from __future__ import annotations

import math
from typing import Any

import torch


def _choose_n1(N: int, n1: int) -> int:
    if n1 > 0:
        assert N % n1 == 0, f"N={N} must be divisible by n1={n1}"
        return n1
    r = int(math.isqrt(N))
    while r > 1 and N % r != 0:
        r -= 1
    return r


def _dft_matrix_real_imag(
    M: int,
    sign: float,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    idx = torch.arange(M, device=device, dtype=dtype)
    angle = (sign * 2.0 * math.pi / M) * torch.outer(idx, idx)
    return torch.cos(angle), torch.sin(angle)


def _core(
    x: torch.Tensor,
    n1: int,
    inverse: bool,
    norm: str,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    out_dtype = x.dtype
    if compute_dtype is not None:
        xc = x.to(compute_dtype)
    elif x.dtype in (torch.float16, torch.bfloat16):
        # FP32 internal accumulation matches Cube/TensorCore mixed-precision FFT kernels
        xc = x.to(torch.float32)
    else:
        xc = x

    B, N, _ = xc.shape
    N1 = _choose_n1(N, n1)
    N2 = N // N1
    sign = 1.0 if inverse else -1.0
    dt = xc.dtype
    dev = xc.device

    # Reshape [B, N1, N2] real/imag
    xr = xc[..., 0].reshape(B, N1, N2)
    xi = xc[..., 1].reshape(B, N1, N2)

    # Step 1: Column DFT along N1 via 4 real matmuls: F1 @ X
    f1r, f1i = _dft_matrix_real_imag(N1, sign, dev, dt)
    ar = torch.matmul(f1r, xr) - torch.matmul(f1i, xi)
    ai = torch.matmul(f1r, xi) + torch.matmul(f1i, xr)

    # Step 2: Twiddle multiplication exp(sign * 2*pi*i * k1 * n2 / N)
    k1 = torch.arange(N1, device=dev, dtype=dt)
    n2 = torch.arange(N2, device=dev, dtype=dt)
    tw_ang = (sign * 2.0 * math.pi / N) * torch.outer(k1, n2)
    twr = torch.cos(tw_ang).unsqueeze(0)
    twi = torch.sin(tw_ang).unsqueeze(0)
    br = ar * twr - ai * twi
    bi = ar * twi + ai * twr

    # Step 3: Row DFT along N2 via 4 real matmuls: B @ F2 (F2 is symmetric)
    f2r, f2i = _dft_matrix_real_imag(N2, sign, dev, dt)
    cr = torch.matmul(br, f2r) - torch.matmul(bi, f2i)
    ci = torch.matmul(br, f2i) + torch.matmul(bi, f2r)

    # Step 4: Transpose [B, N1, N2] -> [B, N2, N1] and flatten to [B, N]
    if norm == "ortho":
        scale = 1.0 / math.sqrt(N)
    elif norm == "backward":
        scale = (1.0 / N) if inverse else 1.0
    elif norm == "forward":
        scale = 1.0 if inverse else (1.0 / N)
    else:
        raise ValueError(f"Unsupported norm: {norm}")

    yr = cr.transpose(1, 2).reshape(B, N) * scale
    yi = ci.transpose(1, 2).reshape(B, N) * scale
    return torch.stack((yr, yi), dim=-1).to(out_dtype).contiguous()


def stockham_matrix_fft_tensorcore(
    x: torch.Tensor,
    n1: int = 0,
    inverse: bool = False,
    norm: str = "ortho",
) -> torch.Tensor:
    """Plain CANN-Bench golden (Bailey 4-step matrix FFT via 4 real GEMMs)."""
    return _core(x, n1, inverse, norm, None)


def stockham_matrix_fft_tensorcore_oracle(
    x: torch.Tensor,
    n1: int = 0,
    inverse: bool = False,
    norm: str = "ortho",
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(x, n1, inverse, norm, None)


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
    n1 = int(case_cfg.get("n1", 0))
    inverse = bool(case_cfg.get("inverse", False))
    norm = str(case_cfg.get("norm", "ortho"))
    vr = case_cfg.get("value_range")
    if vr is not None:
        lo, hi = float(vr[0]), float(vr[1])
        x = torch.rand((B, N, 2), generator=g, dtype=torch.float64) * (hi - lo) + lo
    else:
        x = torch.randn((B, N, 2), generator=g, dtype=torch.float64)
    return {
        "x": x.to(device=device, dtype=dtype),
        "n1": n1,
        "inverse": inverse,
        "norm": norm,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(
        inputs["x"],
        int(inputs.get("n1", 0)),
        bool(inputs.get("inverse", False)),
        str(inputs.get("norm", "ortho")),
        compute_dtype,
    )
    return {"out": out}


def self_test() -> None:
    # 1. Exact agreement with standard 1D FFT/IFFT across diverse factorizations
    for N, n1 in ((64, 8), (120, 10), (256, 16), (512, 16), (4096, 64), (1000, 0)):
        x = get_inputs({"B": 3, "N": N, "n1": n1, "seed": N}, dtype=torch.float64)["x"]
        zc = torch.view_as_complex(x.contiguous())
        for inv in (False, True):
            for nm in ("ortho", "backward", "forward"):
                got = stockham_matrix_fft_tensorcore_oracle(x, n1=n1, inverse=inv, norm=nm)
                ref_c = torch.fft.ifft(zc, dim=-1, norm=nm) if inv else torch.fft.fft(zc, dim=-1, norm=nm)
                ref = torch.view_as_real(ref_c)
                err = (got - ref).abs().max().item()
                assert err < 1e-11, f"Bailey 4-step mismatch N={N} n1={n1} inv={inv} norm={nm}: {err}"

    # 2. Parseval energy conservation & roundtrip
    x = get_inputs({"B": 4, "N": 1024, "n1": 32, "seed": 42}, dtype=torch.float64)["x"]
    y = stockham_matrix_fft_tensorcore_oracle(x, n1=32, inverse=False, norm="ortho")
    assert ((x**2).sum(dim=(-2, -1)) - (y**2).sum(dim=(-2, -1))).abs().max().item() < 1e-10
    x_rec = stockham_matrix_fft_tensorcore_oracle(y, n1=16, inverse=True, norm="ortho")
    assert (x_rec - x).abs().max().item() < 1e-11

    # 3. Autograd gradcheck
    xg = get_inputs({"B": 2, "N": 24, "n1": 4, "seed": 5}, dtype=torch.float64)["x"].requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda t: stockham_matrix_fft_tensorcore_oracle(t, n1=4, inverse=False, norm="ortho"),
        (xg,),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M1-L3-02 stockham_matrix_fft_tensorcore self_test")


if __name__ == "__main__":
    self_test()
