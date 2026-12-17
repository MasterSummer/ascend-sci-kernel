"""Golden reference for M2-L1-01: pinn_activation_deriv_fused.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`pinn_activation_deriv_fused` / `pinn_activation_deriv_fused_oracle`)
and ASK standalone runner (`get_inputs` / `golden_forward` / `self_test`).
"""

from __future__ import annotations

from typing import Any

import torch


def _core(
    x: torch.Tensor,
    activation: str,
    omega0: float,
    compute_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out_dtype = x.dtype
    xc = x.to(compute_dtype) if compute_dtype is not None else x
    if activation == "tanh":
        y = torch.tanh(xc)
        dy = 1.0 - y * y
        d2y = -2.0 * y * dy
    elif activation == "sin":
        wx = float(omega0) * xc
        y = torch.sin(wx)
        dy = float(omega0) * torch.cos(wx)
        d2y = -(float(omega0) * float(omega0)) * y
    elif activation == "silu":
        s = torch.sigmoid(xc)
        s1 = s * (1.0 - s)
        y = xc * s
        dy = s + xc * s1
        d2y = s1 * (2.0 + xc * (1.0 - 2.0 * s))
    else:
        raise ValueError(f"Unsupported activation: {activation}")
    return (
        y.to(out_dtype).contiguous(),
        dy.to(out_dtype).contiguous(),
        d2y.to(out_dtype).contiguous(),
    )


def pinn_activation_deriv_fused(
    x: torch.Tensor,
    activation: str = "tanh",
    omega0: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Plain CANN-Bench golden."""
    return _core(x, activation, omega0, None)


def pinn_activation_deriv_fused_oracle(
    x: torch.Tensor,
    activation: str = "tanh",
    omega0: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(x, activation, omega0, None)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))
    N = int(case_cfg["N"])
    H = int(case_cfg["H"])
    activation = str(case_cfg.get("activation", "tanh"))
    omega0 = float(case_cfg.get("omega0", 1.0))
    vr = case_cfg.get("value_range")
    if vr is not None:
        lo, hi = float(vr[0]), float(vr[1])
        x = torch.rand((N, H), generator=g, dtype=torch.float64) * (hi - lo) + lo
    else:
        x = torch.randn((N, H), generator=g, dtype=torch.float64) * 1.5
    return {"x": x.to(device=device, dtype=dtype), "activation": activation, "omega0": omega0}


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    y, dy, d2y = _core(
        inputs["x"],
        str(inputs.get("activation", "tanh")),
        float(inputs.get("omega0", 1.0)),
        compute_dtype,
    )
    return {"y": y, "dy": dy, "d2y": d2y}


def self_test() -> None:
    for act, omega0 in (("tanh", 1.0), ("sin", 7.5), ("silu", 1.0)):
        x = get_inputs({"N": 8, "H": 6, "activation": act, "omega0": omega0, "seed": 11}, dtype=torch.float64)["x"]
        y, dy, d2y = pinn_activation_deriv_fused_oracle(x, activation=act, omega0=omega0)

        xr = x.clone().requires_grad_(True)
        yr = torch.tanh(xr) if act == "tanh" else (torch.sin(omega0 * xr) if act == "sin" else torch.nn.functional.silu(xr))
        (dyr,) = torch.autograd.grad(yr.sum(), xr, create_graph=True)
        (d2yr,) = torch.autograd.grad(dyr.sum(), xr)

        assert (y - yr).abs().max().item() < 1e-13, f"{act} y mismatch"
        assert (dy - dyr).abs().max().item() < 1e-13, f"{act} dy mismatch"
        assert (d2y - d2yr).abs().max().item() < 1e-12, f"{act} d2y mismatch"

        xg = x[:3, :3].clone().requires_grad_(True)
        assert torch.autograd.gradcheck(
            lambda t: pinn_activation_deriv_fused_oracle(t, activation=act, omega0=omega0),
            (xg,),
            eps=1e-6,
            atol=1e-6,
        )
    print("[PASS] M2-L1-01 pinn_activation_deriv_fused self_test")


if __name__ == "__main__":
    self_test()
