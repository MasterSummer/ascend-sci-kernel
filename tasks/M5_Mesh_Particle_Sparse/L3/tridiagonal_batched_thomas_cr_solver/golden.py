"""Golden reference for M5-L3-05: tridiagonal_batched_thomas_cr_solver.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`tridiagonal_batched_thomas_cr_solver` / `tridiagonal_batched_thomas_cr_solver_oracle`)
and ASK standalone runner (`get_inputs` / `golden_forward` / `self_test`).
"""

from __future__ import annotations

from typing import Any

import torch


def _cr_solve(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    d: torch.Tensor,
) -> torch.Tensor:
    """Pure-functional Odd-Even Cyclic Reduction for arbitrary N >= 1 (differentiable)."""
    B, M = b.shape
    if M == 1:
        return d / b
    if M == 2:
        det = b[:, 0] * b[:, 1] - c[:, 0] * a[:, 1]
        x0 = (d[:, 0] * b[:, 1] - c[:, 0] * d[:, 1]) / det
        x1 = (b[:, 0] * d[:, 1] - a[:, 1] * d[:, 0]) / det
        return torch.stack((x0, x1), dim=1)

    a_e, b_e, c_e, d_e = a[:, 0::2], b[:, 0::2], c[:, 0::2], d[:, 0::2]
    a_o, b_o, c_o, d_o = a[:, 1::2], b[:, 1::2], c[:, 1::2], d[:, 1::2]
    M_e = b_e.shape[1]
    M_o = b_o.shape[1]
    zero_col = torch.zeros((B, 1), device=b.device, dtype=b.dtype)

    # Left odd neighbor elimination for even rows k = 1 .. M_e - 1
    alpha_nz = a_e[:, 1:] / b_o[:, : M_e - 1]
    a_new = torch.cat((zero_col, -alpha_nz * a_o[:, : M_e - 1]), dim=1)
    b_left = torch.cat((zero_col, alpha_nz * c_o[:, : M_e - 1]), dim=1)
    d_left = torch.cat((zero_col, alpha_nz * d_o[:, : M_e - 1]), dim=1)

    # Right odd neighbor elimination for even rows k = 0 .. M_o - 1
    if M_o == M_e:
        gamma = c_e / b_o
        c_new = -gamma * c_o
        b_right = gamma * a_o
        d_right = gamma * d_o
    else:
        gamma_nz = c_e[:, :M_o] / b_o
        c_new = torch.cat((-gamma_nz * c_o, zero_col), dim=1)
        b_right = torch.cat((gamma_nz * a_o, zero_col), dim=1)
        d_right = torch.cat((gamma_nz * d_o, zero_col), dim=1)

    b_new = b_e - b_left - b_right
    d_new = d_e - d_left - d_right

    x_e = _cr_solve(a_new, b_new, c_new, d_new)

    # Parallel back-substitution for odd indices
    if M_e == M_o + 1:
        x_e_right = x_e[:, 1:]
    else:
        x_e_right = torch.cat((x_e[:, 1:], zero_col), dim=1)
    x_o = (d_o - a_o * x_e[:, :M_o] - c_o * x_e_right) / b_o

    if M_e == M_o:
        return torch.stack((x_e, x_o), dim=2).reshape(B, M)
    inter = torch.stack((x_e[:, :-1], x_o), dim=2).reshape(B, 2 * M_o)
    return torch.cat((inter, x_e[:, -1:]), dim=1)


def _core(
    lower: torch.Tensor,
    diag: torch.Tensor,
    upper: torch.Tensor,
    rhs: torch.Tensor,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    out_dtype = rhs.dtype
    if compute_dtype is not None:
        lower = lower.to(compute_dtype)
        diag = diag.to(compute_dtype)
        upper = upper.to(compute_dtype)
        rhs = rhs.to(compute_dtype)

    B, N = diag.shape
    if B == 0 or N == 0:
        return torch.zeros((B, N), device=rhs.device, dtype=out_dtype).contiguous()

    # Enforce zero boundary sub/super-diagonals functionally
    zero_col = torch.zeros((B, 1), device=diag.device, dtype=diag.dtype)
    if N == 1:
        a = zero_col
        c = zero_col
    else:
        a = torch.cat((zero_col, lower[:, 1:]), dim=1)
        c = torch.cat((upper[:, :-1], zero_col), dim=1)

    x = _cr_solve(a, diag, c, rhs)
    return x.to(out_dtype).contiguous()


def tridiagonal_batched_thomas_cr_solver(
    lower: torch.Tensor,
    diag: torch.Tensor,
    upper: torch.Tensor,
    rhs: torch.Tensor,
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(lower, diag, upper, rhs, None)


def tridiagonal_batched_thomas_cr_solver_oracle(
    lower: torch.Tensor,
    diag: torch.Tensor,
    upper: torch.Tensor,
    rhs: torch.Tensor,
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(lower, diag, upper, rhs, None)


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
    system_type = str(case_cfg.get("system_type", "general_dd"))
    vr = case_cfg.get("value_range", [-1.0, 1.0])
    lo, hi = float(vr[0]), float(vr[1])

    if system_type == "adi_spd":
        # Implicit diffusion / ADI stencil: diag = 1 + 2*lam, lower = upper = -lam
        lam = 0.25 + 1.25 * torch.rand((B, 1), generator=g, dtype=torch.float64)
        lower = -lam.expand(B, N).clone()
        upper = -lam.expand(B, N).clone()
        diag = (1.0 + 2.0 * lam).expand(B, N).clone()
    elif system_type == "signed_dd":
        # General strictly diagonally dominant with mixed-sign diagonal
        lower = torch.rand((B, N), generator=g, dtype=torch.float64) * 2.0 - 1.0
        upper = torch.rand((B, N), generator=g, dtype=torch.float64) * 2.0 - 1.0
        sign = torch.where(
            torch.rand((B, N), generator=g, dtype=torch.float64) < 0.5,
            -torch.ones((B, N), dtype=torch.float64),
            torch.ones((B, N), dtype=torch.float64),
        )
        margin = 0.8 + 1.2 * torch.rand((B, N), generator=g, dtype=torch.float64)
        diag = sign * (lower.abs() + upper.abs() + margin)
    else:
        # General strictly diagonally dominant positive diagonal
        lower = torch.rand((B, N), generator=g, dtype=torch.float64) * 2.0 - 1.0
        upper = torch.rand((B, N), generator=g, dtype=torch.float64) * 2.0 - 1.0
        margin = 0.6 + 1.4 * torch.rand((B, N), generator=g, dtype=torch.float64)
        diag = lower.abs() + upper.abs() + margin

    if N > 0:
        lower[:, 0] = 0.0
        upper[:, -1] = 0.0

    rhs = torch.rand((B, N), generator=g, dtype=torch.float64) * (hi - lo) + lo

    return {
        "lower": lower.to(device=device, dtype=dtype),
        "diag": diag.to(device=device, dtype=dtype),
        "upper": upper.to(device=device, dtype=dtype),
        "rhs": rhs.to(device=device, dtype=dtype),
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    x = _core(
        inputs["lower"],
        inputs["diag"],
        inputs["upper"],
        inputs["rhs"],
        compute_dtype,
    )
    return {"x": x}


def _tridiag_matvec(
    lower: torch.Tensor,
    diag: torch.Tensor,
    upper: torch.Tensor,
    x: torch.Tensor,
) -> torch.Tensor:
    y = diag * x
    if x.shape[1] > 1:
        y = y.clone()
        y[:, 1:] = y[:, 1:] + lower[:, 1:] * x[:, :-1]
        y[:, :-1] = y[:, :-1] + upper[:, :-1] * x[:, 1:]
    return y


def _thomas_ref(
    lower: torch.Tensor,
    diag: torch.Tensor,
    upper: torch.Tensor,
    rhs: torch.Tensor,
) -> torch.Tensor:
    B, N = diag.shape
    c_p = torch.zeros((B, N), dtype=diag.dtype)
    d_p = torch.zeros((B, N), dtype=diag.dtype)
    c_p[:, 0] = upper[:, 0] / diag[:, 0] if N > 1 else 0.0
    d_p[:, 0] = rhs[:, 0] / diag[:, 0]
    for i in range(1, N):
        denom = diag[:, i] - lower[:, i] * c_p[:, i - 1]
        if i < N - 1:
            c_p[:, i] = upper[:, i] / denom
        d_p[:, i] = (rhs[:, i] - lower[:, i] * d_p[:, i - 1]) / denom
    x = torch.zeros((B, N), dtype=diag.dtype)
    x[:, -1] = d_p[:, -1]
    for i in range(N - 2, -1, -1):
        x[:, i] = d_p[:, i] - c_p[:, i] * x[:, i + 1]
    return x


def self_test() -> None:
    # 1. Verify residual ||A x - b||_inf < 1e-12 across odd, even, prime, tiny, and pow2 sizes
    for N_test in (1, 2, 3, 4, 7, 16, 63, 64, 127, 256):
        for stype in ("general_dd", "adi_spd", "signed_dd"):
            inp = get_inputs(
                {"B": 5, "N": N_test, "system_type": stype, "seed": 100 + N_test},
                dtype=torch.float64,
            )
            x = tridiagonal_batched_thomas_cr_solver_oracle(
                inp["lower"], inp["diag"], inp["upper"], inp["rhs"]
            )
            ax = _tridiag_matvec(inp["lower"], inp["diag"], inp["upper"], x)
            res_inf = (ax - inp["rhs"]).abs().max().item()
            assert res_inf < 1e-12, f"Residual failed for N={N_test}, {stype}: {res_inf}"

            # Cross-check against sequential Thomas algorithm
            x_th = _thomas_ref(inp["lower"], inp["diag"], inp["upper"], inp["rhs"])
            assert (x - x_th).abs().max().item() < 1e-12, f"CR vs Thomas mismatch for N={N_test}"

            # Cross-check against dense torch.linalg.solve for moderate N
            if N_test <= 64:
                B = inp["diag"].shape[0]
                A = torch.diag_embed(inp["diag"])
                if N_test > 1:
                    A = A + torch.diag_embed(inp["lower"][:, 1:], offset=-1)
                    A = A + torch.diag_embed(inp["upper"][:, :-1], offset=1)
                x_dense = torch.linalg.solve(A, inp["rhs"].unsqueeze(-1)).squeeze(-1)
                assert (x - x_dense).abs().max().item() < 1e-12, f"CR vs dense mismatch for N={N_test}"

    # 2. Gradcheck on both odd and even N
    for N_gc in (5, 6):
        inp_gc = get_inputs({"B": 2, "N": N_gc, "system_type": "general_dd", "seed": 19}, dtype=torch.float64)
        lo_g = inp_gc["lower"].clone().requires_grad_(True)
        dg_g = inp_gc["diag"].clone().requires_grad_(True)
        up_g = inp_gc["upper"].clone().requires_grad_(True)
        rh_g = inp_gc["rhs"].clone().requires_grad_(True)
        assert torch.autograd.gradcheck(
            tridiagonal_batched_thomas_cr_solver_oracle,
            (lo_g, dg_g, up_g, rh_g),
            eps=1e-6,
            atol=1e-6,
        )
    print("[PASS] M5-L3-05 tridiagonal_batched_thomas_cr_solver self_test")


if __name__ == "__main__":
    self_test()
