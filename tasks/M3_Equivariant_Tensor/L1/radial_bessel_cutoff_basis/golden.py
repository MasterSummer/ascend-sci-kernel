"""Golden reference for M3-L1-01: radial_bessel_cutoff_basis.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`radial_bessel_cutoff_basis` / `radial_bessel_cutoff_basis_oracle`)
and ASK standalone runner (`get_inputs` / `golden_forward` / `self_test`).
"""

from __future__ import annotations

import math
from typing import Any

import torch


def _polynomial_cutoff(r: torch.Tensor, r_cutoff: float, p: int) -> torch.Tensor:
    rc = float(r_cutoff)
    pf = float(p)
    x = torch.clamp(r / rc, min=0.0, max=1.0)
    xp = torch.pow(x, pf)
    c0 = 0.5 * (pf + 1.0) * (pf + 2.0)
    c1 = pf * (pf + 2.0)
    c2 = 0.5 * pf * (pf + 1.0)
    env = 1.0 - c0 * xp + c1 * (xp * x) - c2 * (xp * x * x)
    return torch.where(r < rc, env, torch.zeros_like(env))


def _core(
    r: torch.Tensor,
    basis_params: torch.Tensor,
    r_cutoff: float,
    p: int,
    basis_type: str,
    gamma: float,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    out_dtype = r.dtype
    work_dtype = compute_dtype if compute_dtype is not None else (torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype)
    rc_t = r.to(work_dtype)
    bp_t = basis_params.to(work_dtype)

    env = _polynomial_cutoff(rc_t, r_cutoff, p)  # [E]
    r_col = rc_t.unsqueeze(-1)  # [E, 1]
    bp_row = bp_t.unsqueeze(0)  # [1, K]

    if basis_type == "bessel":
        pref = math.sqrt(2.0 / float(r_cutoff))
        # torch.sinc(u) = sin(pi * u) / (pi * u), smooth and finite at u = 0
        basis = pref * bp_row * torch.sinc(r_col * bp_row / math.pi)
    elif basis_type == "gaussian":
        diff = r_col - bp_row
        basis = torch.exp(-float(gamma) * diff * diff)
    else:
        raise ValueError(f"Unsupported basis_type: {basis_type}")

    out = basis * env.unsqueeze(-1)
    return out.to(out_dtype).contiguous()


def radial_bessel_cutoff_basis(
    r: torch.Tensor,
    basis_params: torch.Tensor,
    r_cutoff: float = 5.0,
    p: int = 6,
    basis_type: str = "bessel",
    gamma: float = 1.0,
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(r, basis_params, r_cutoff, p, basis_type, gamma, None)


def radial_bessel_cutoff_basis_oracle(
    r: torch.Tensor,
    basis_params: torch.Tensor,
    r_cutoff: float = 5.0,
    p: int = 6,
    basis_type: str = "bessel",
    gamma: float = 1.0,
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(r, basis_params, r_cutoff, p, basis_type, gamma, None)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))
    E = int(case_cfg["E"])
    K = int(case_cfg["K"])
    r_cutoff = float(case_cfg.get("r_cutoff", 5.0))
    p = int(case_cfg.get("p", 6))
    basis_type = str(case_cfg.get("basis_type", "bessel"))
    gamma = float(case_cfg.get("gamma", 1.0))

    vr = case_cfg.get("value_range")
    if vr is not None:
        lo, hi = float(vr[0]), float(vr[1])
        r = torch.rand((E,), generator=g, dtype=torch.float64) * (hi - lo) + lo
    else:
        r = torch.rand((E,), generator=g, dtype=torch.float64) * (1.1 * r_cutoff)
    r = r.clamp_min(0.0)

    if basis_type == "bessel":
        n = torch.arange(1, K + 1, dtype=torch.float64)
        # Standard Bessel frequencies n*pi/r_c with small deterministic perturbation
        jitter = 1.0 + 0.05 * (torch.rand((K,), generator=g, dtype=torch.float64) - 0.5)
        basis_params = (n * math.pi / r_cutoff) * jitter
    else:
        basis_params = torch.linspace(0.0, r_cutoff, K, dtype=torch.float64)

    return {
        "r": r.to(device=device, dtype=dtype),
        "basis_params": basis_params.to(device=device, dtype=dtype),
        "r_cutoff": r_cutoff,
        "p": p,
        "basis_type": basis_type,
        "gamma": gamma,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(
        inputs["r"],
        inputs["basis_params"],
        float(inputs.get("r_cutoff", 5.0)),
        int(inputs.get("p", 6)),
        str(inputs.get("basis_type", "bessel")),
        float(inputs.get("gamma", 1.0)),
        compute_dtype,
    )
    return {"out": out}


def self_test() -> None:
    rc = 5.0
    p = 6
    K = 8
    freqs = torch.arange(1, K + 1, dtype=torch.float64) * math.pi / rc

    # 1. C2 smoothness at r = r_cutoff and exact zero for r >= r_cutoff
    eps = 1e-5
    r_test = torch.tensor([0.0, rc - 2 * eps, rc - eps, rc, rc + 0.5, 2.0 * rc], dtype=torch.float64)
    out = radial_bessel_cutoff_basis_oracle(r_test, freqs, r_cutoff=rc, p=p, basis_type="bessel")
    assert torch.isfinite(out).all(), "Non-finite output near r=0 or r=rc"
    # At r = 0, env = 1 and B_k(0) = sqrt(2/rc) * b_k
    expected_r0 = math.sqrt(2.0 / rc) * freqs
    assert (out[0] - expected_r0).abs().max().item() < 1e-13, "r=0 Bessel limit mismatch"
    # At r >= rc, output is identically 0
    assert out[3:].abs().max().item() == 0.0, "Cutoff not zero for r >= r_cutoff"
    # Envelope 0th, 1st, 2nd derivatives vanish at r -> rc-
    r_near = torch.tensor([rc - 1e-6], dtype=torch.float64, requires_grad=True)
    env_val = _polynomial_cutoff(r_near, rc, p)
    (denv,) = torch.autograd.grad(env_val.sum(), r_near, create_graph=True)
    (d2env,) = torch.autograd.grad(denv.sum(), r_near)
    assert env_val.abs().item() < 1e-14, f"env(rc-) too large: {env_val.item()}"
    assert denv.abs().item() < 1e-11, f"env'(rc-) too large: {denv.item()}"
    assert d2env.abs().item() < 1e-5, f"env''(rc-) too large: {d2env.item()}"

    # 2. Orthonormality of un-enveloped spherical Bessel basis on [0, rc] with weight r^2 dr
    # int_0^{rc} B_j(r) B_k(r) r^2 dr = delta_{jk}
    M = 4096
    u = (torch.arange(M, dtype=torch.float64) + 0.5) / M
    r_quad = u * rc
    dr = rc / M
    B = math.sqrt(2.0 / rc) * freqs.unsqueeze(0) * torch.sinc(r_quad.unsqueeze(-1) * freqs.unsqueeze(0) / math.pi)
    gram = (B * r_quad.unsqueeze(-1)).T @ (B * r_quad.unsqueeze(-1)) * dr
    ortho_err = (gram - torch.eye(K, dtype=torch.float64)).abs().max().item()
    assert ortho_err < 1e-6, f"Bessel orthogonality check failed: err={ortho_err}"

    # 3. Autograd gradcheck for both bessel and gaussian
    for btype in ("bessel", "gaussian"):
        inp = get_inputs(
            {"E": 6, "K": 4, "r_cutoff": 5.0, "p": 6, "basis_type": btype, "gamma": 1.2, "value_range": [0.3, 4.5], "seed": 9},
            dtype=torch.float64,
        )
        r_g = inp["r"].clone().requires_grad_(True)
        bp_g = inp["basis_params"].clone().requires_grad_(True)
        assert torch.autograd.gradcheck(
            lambda rv, bp: radial_bessel_cutoff_basis_oracle(rv, bp, 5.0, 6, btype, 1.2),
            (r_g, bp_g),
            eps=1e-6,
            atol=1e-6,
        )
    print("[PASS] M3-L1-01 radial_bessel_cutoff_basis self_test")


if __name__ == "__main__":
    self_test()
