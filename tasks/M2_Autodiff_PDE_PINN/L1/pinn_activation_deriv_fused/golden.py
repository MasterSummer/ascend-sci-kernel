"""Golden reference for M2-L1-01: pinn_activation_deriv_fused.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
"""

from __future__ import annotations

from typing import Any

import torch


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
    x: torch.Tensor = inputs["x"]
    activation: str = inputs.get("activation", "tanh")
    omega0: float = float(inputs.get("omega0", 1.0))
    out_dtype = x.dtype

    xc = x.to(compute_dtype) if compute_dtype is not None else x
    if activation == "tanh":
        y = torch.tanh(xc)
        dy = 1.0 - y * y
        d2y = -2.0 * y * dy
    elif activation == "sin":
        wx = omega0 * xc
        y = torch.sin(wx)
        dy = omega0 * torch.cos(wx)
        d2y = -(omega0 * omega0) * y
    elif activation == "silu":
        s = torch.sigmoid(xc)
        s1 = s * (1.0 - s)
        y = xc * s
        dy = s + xc * s1
        d2y = s1 * (2.0 + xc * (1.0 - 2.0 * s))
    else:
        raise ValueError(f"Unsupported activation: {activation}")

    return {"y": y.to(out_dtype), "dy": dy.to(out_dtype), "d2y": d2y.to(out_dtype)}


def self_test() -> None:
    # 1. Cross-check closed-form (y, dy, d2y) against PyTorch double autograd for all 3 activations
    for act, omega0 in (("tanh", 1.0), ("sin", 7.5), ("silu", 1.0)):
        x = get_inputs({"N": 8, "H": 6, "activation": act, "omega0": omega0, "seed": 11}, dtype=torch.float64)["x"]
        out = golden_forward({"x": x, "activation": act, "omega0": omega0}, compute_dtype=torch.float64)

        xr = x.clone().requires_grad_(True)
        if act == "tanh":
            yr = torch.tanh(xr)
        elif act == "sin":
            yr = torch.sin(omega0 * xr)
        else:
            yr = torch.nn.functional.silu(xr)
        (dyr,) = torch.autograd.grad(yr.sum(), xr, create_graph=True)
        (d2yr,) = torch.autograd.grad(dyr.sum(), xr)

        assert (out["y"] - yr).abs().max().item() < 1e-13, f"{act} y mismatch"
        assert (out["dy"] - dyr).abs().max().item() < 1e-13, f"{act} dy mismatch"
        assert (out["d2y"] - d2yr).abs().max().item() < 1e-12, f"{act} d2y mismatch"

        # 2. Gradcheck on fused output w.r.t. x
        xg = x[:3, :3].clone().requires_grad_(True)
        assert torch.autograd.gradcheck(
            lambda t: tuple(
                golden_forward({"x": t, "activation": act, "omega0": omega0}, compute_dtype=torch.float64).values()
            ),
            (xg,),
            eps=1e-6,
            atol=1e-6,
        )
    print("[PASS] M2-L1-01 pinn_activation_deriv_fused self_test")


if __name__ == "__main__":
    self_test()
