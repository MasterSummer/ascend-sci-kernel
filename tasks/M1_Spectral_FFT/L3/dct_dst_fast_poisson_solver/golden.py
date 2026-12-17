"""Golden reference for M1-L3-03: dct_dst_fast_poisson_solver.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Implements O(N log N) orthonormal DCT-II / IDCT-II (Neumann BC) and DST-I (Dirichlet BC)
via torch.fft, fused with exact discrete 5-point/7-point Laplacian eigenvalues.
"""

from __future__ import annotations

import math
from typing import Any

import torch


def _dct2_1d(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal 1D DCT-II along the last dimension via Makhoul's length-N FFT."""
    N = x.shape[-1]
    if N == 1:
        return x.clone()
    v = torch.cat((x[..., 0::2], x[..., 1::2].flip(-1)), dim=-1)
    V = torch.fft.fft(v, dim=-1)
    k = torch.arange(N, device=x.device, dtype=x.dtype)
    angle = -math.pi * k / (2.0 * N)
    cos_a = torch.cos(angle)
    sin_a = torch.sin(angle)
    # Re(V * exp(-i*pi*k/(2N))) = V.real * cos_a - V.imag * sin_a
    out = V.real * cos_a - V.imag * sin_a
    scale = torch.full((N,), math.sqrt(2.0 / N), device=x.device, dtype=x.dtype)
    scale[0] = math.sqrt(1.0 / N)
    return out * scale


def _idct2_1d(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal 1D IDCT-II (DCT-III) along the last dimension via length-N IFFT."""
    N = x.shape[-1]
    if N == 1:
        return x.clone()
    scale = torch.full((N,), math.sqrt(2.0 / N), device=x.device, dtype=x.dtype)
    scale[0] = math.sqrt(1.0 / N)
    xs = x / scale

    k = torch.arange(N, device=x.device, dtype=x.dtype)
    angle = math.pi * k / (2.0 * N)
    # Exact Makhoul inverse: V[k] = exp(i*pi*k/(2N)) * (C[k] - i * C[N - k]), C[N] := 0
    xs_rev = torch.cat((torch.zeros_like(xs[..., :1]), xs[..., 1:].flip(-1)), dim=-1)
    cos_a = torch.cos(angle)
    sin_a = torch.sin(angle)
    vr = cos_a * xs + sin_a * xs_rev
    vi = sin_a * xs - cos_a * xs_rev
    v = torch.fft.ifft(torch.view_as_complex(torch.stack((vr, vi), dim=-1).contiguous()), dim=-1).real
    out = torch.empty_like(x)
    n_even = (N + 1) // 2
    out[..., 0::2] = v[..., :n_even]
    out[..., 1::2] = v[..., n_even:].flip(-1)
    return out


def _dst1_1d(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal self-inverse 1D DST-I along the last dimension via length-2(N+1) RFFT."""
    N = x.shape[-1]
    zero = torch.zeros_like(x[..., :1])
    ext = torch.cat((zero, x, zero, -x.flip(-1)), dim=-1)
    spec = torch.fft.rfft(ext, dim=-1)
    return (-1.0 / math.sqrt(2.0 * (N + 1))) * spec.imag[..., 1 : N + 1]


def _apply_along_dim(x: torch.Tensor, dim: int, fn) -> torch.Tensor:
    if dim == -1 or dim == x.ndim - 1:
        return fn(x)
    xt = x.transpose(dim, -1).contiguous()
    yt = fn(xt)
    return yt.transpose(dim, -1)


def _core(
    rhs: torch.Tensor,
    bc_type: str,
    dx: float,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    assert rhs.ndim in (3, 4), f"Expected 3D [B,H,W] or 4D [B,D,H,W] rhs, got {tuple(rhs.shape)}"
    assert dx > 0.0, f"dx must be positive, got {dx}"
    out_dtype = rhs.dtype
    x = rhs.to(compute_dtype) if compute_dtype is not None else rhs
    if x.dtype in (torch.float16, torch.bfloat16):
        x = x.to(torch.float32)

    ndim = x.ndim - 1
    dims = tuple(range(1, x.ndim))
    inv_dx2 = 4.0 / (float(dx) * float(dx))

    if bc_type == "neumann":
        fwd_fn, inv_fn = _dct2_1d, _idct2_1d
    elif bc_type == "dirichlet":
        fwd_fn, inv_fn = _dst1_1d, _dst1_1d
    else:
        raise ValueError(f"Unsupported bc_type: {bc_type!r} (expected 'neumann' or 'dirichlet')")

    # Forward separable orthogonal transform
    f_hat = x
    for d in dims:
        f_hat = _apply_along_dim(f_hat, d, fwd_fn)

    # Construct separable discrete Laplacian eigenvalues
    eig = None
    for idx_pos, d in enumerate(dims):
        Nd = x.shape[d]
        k = torch.arange(Nd, device=x.device, dtype=x.dtype)
        if bc_type == "neumann":
            lam = inv_dx2 * (torch.sin(math.pi * k / (2.0 * Nd)) ** 2)
        else:
            lam = inv_dx2 * (torch.sin(math.pi * (k + 1.0) / (2.0 * (Nd + 1.0))) ** 2)
        view_shape = [1] * ndim
        view_shape[idx_pos] = Nd
        lam = lam.view(1, *view_shape)
        eig = lam if eig is None else (eig + lam)

    if bc_type == "neumann":
        # Zero-mean gauge for constant null-space mode k = (0, ..., 0)
        safe_eig = eig.clone()
        if ndim == 2:
            safe_eig[:, 0, 0] = 1.0
        else:
            safe_eig[:, 0, 0, 0] = 1.0
        phi_hat = f_hat / safe_eig
        if ndim == 2:
            phi_hat[:, 0, 0] = 0.0
        else:
            phi_hat[:, 0, 0, 0] = 0.0
    else:
        phi_hat = f_hat / eig

    # Inverse separable orthogonal transform
    phi = phi_hat
    for d in dims:
        phi = _apply_along_dim(phi, d, inv_fn)
    return phi.to(out_dtype).contiguous()


def dct_dst_fast_poisson_solver(
    rhs: torch.Tensor,
    bc_type: str = "neumann",
    dx: float = 1.0,
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(rhs, bc_type, dx, None)


def dct_dst_fast_poisson_solver_oracle(
    rhs: torch.Tensor,
    bc_type: str = "neumann",
    dx: float = 1.0,
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(rhs, bc_type, dx, None)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))
    B = int(case_cfg["B"])
    H = int(case_cfg["H"])
    W = int(case_cfg["W"])
    D = int(case_cfg.get("D", 0))
    bc_type = str(case_cfg.get("bc_type", "neumann"))
    dx = float(case_cfg.get("dx", 1.0))
    shape = (B, H, W) if D <= 0 else (B, D, H, W)
    vr = case_cfg.get("value_range")
    if vr is not None:
        lo, hi = float(vr[0]), float(vr[1])
        rhs = torch.rand(shape, generator=g, dtype=torch.float64) * (hi - lo) + lo
    else:
        rhs = torch.randn(shape, generator=g, dtype=torch.float64)
    return {"rhs": rhs.to(device=device, dtype=dtype), "bc_type": bc_type, "dx": dx}


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    phi = _core(
        inputs["rhs"],
        str(inputs.get("bc_type", "neumann")),
        float(inputs.get("dx", 1.0)),
        compute_dtype,
    )
    return {"phi": phi}


def _neg_laplacian_fd(phi: torch.Tensor, bc_type: str, dx: float) -> torch.Tensor:
    """Explicit 5-point (2D) or 7-point (3D) discrete -Delta_h for exact residual verification."""
    out = torch.zeros_like(phi)
    inv_dx2 = 1.0 / (dx * dx)
    for dim in range(1, phi.ndim):
        if bc_type == "neumann":
            left = torch.cat((phi.narrow(dim, 0, 1), phi.narrow(dim, 0, phi.shape[dim] - 1)), dim=dim)
            right = torch.cat((phi.narrow(dim, 1, phi.shape[dim] - 1), phi.narrow(dim, phi.shape[dim] - 1, 1)), dim=dim)
        else:
            zshape = list(phi.shape)
            zshape[dim] = 1
            z = torch.zeros(zshape, dtype=phi.dtype, device=phi.device)
            left = torch.cat((z, phi.narrow(dim, 0, phi.shape[dim] - 1)), dim=dim)
            right = torch.cat((phi.narrow(dim, 1, phi.shape[dim] - 1), z), dim=dim)
        out = out + (2.0 * phi - left - right) * inv_dx2
    return out


def self_test() -> None:
    # 1. Verify 1D DCT-II / IDCT-II and DST-I orthogonality on even & odd lengths
    for N in (7, 8, 15, 16):
        I = torch.eye(N, dtype=torch.float64)
        C = _dct2_1d(I)
        assert (C @ C.T - I).abs().max().item() < 1e-12, f"DCT-II not orthogonal for N={N}"
        assert (_idct2_1d(C) - I).abs().max().item() < 1e-12, f"IDCT-II inverse failed for N={N}"
        S = _dst1_1d(I)
        assert (S @ S.T - I).abs().max().item() < 1e-12, f"DST-I not orthogonal for N={N}"
        assert (_dst1_1d(S) - I).abs().max().item() < 1e-12, f"DST-I not involutive for N={N}"

    # 2. Verify exact discrete PDE residual -Delta_h phi == rhs in 2D and 3D
    for shape, dx in (((2, 12, 15), 0.25), ((2, 6, 7, 8), 0.5)):
        g = torch.Generator().manual_seed(123 + sum(shape))
        rhs = torch.randn(shape, generator=g, dtype=torch.float64)
        # Dirichlet: exact match on arbitrary rhs
        phi_d = dct_dst_fast_poisson_solver_oracle(rhs, bc_type="dirichlet", dx=dx)
        res_d = _neg_laplacian_fd(phi_d, "dirichlet", dx)
        assert (res_d - rhs).abs().max().item() < 1e-11, f"Dirichlet FD residual failed for {shape}"

        # Neumann: exact match on zero-mean rhs + zero-mean solution gauge
        rhs_zm = rhs - rhs.mean(dim=tuple(range(1, len(shape))), keepdim=True)
        phi_n = dct_dst_fast_poisson_solver_oracle(rhs_zm, bc_type="neumann", dx=dx)
        assert phi_n.mean(dim=tuple(range(1, len(shape)))).abs().max().item() < 1e-12
        res_n = _neg_laplacian_fd(phi_n, "neumann", dx)
        assert (res_n - rhs_zm).abs().max().item() < 1e-11, f"Neumann FD residual failed for {shape}"

    # 3. Autograd gradcheck
    for bc in ("neumann", "dirichlet"):
        x2 = torch.randn((1, 5, 6), dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda t: dct_dst_fast_poisson_solver_oracle(t, bc_type=bc, dx=0.5),
            (x2,),
            eps=1e-6,
            atol=1e-6,
        )
    print("[PASS] M1-L3-03 dct_dst_fast_poisson_solver self_test")


if __name__ == "__main__":
    self_test()
