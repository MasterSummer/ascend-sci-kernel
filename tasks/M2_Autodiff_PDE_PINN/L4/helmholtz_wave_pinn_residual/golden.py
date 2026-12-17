"""Golden reference for M2-L4-04: helmholtz_wave_pinn_residual.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


def _siren_mlp_packed(
    x: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    omega0: float,
    activation: str,
) -> torch.Tensor:
    if activation == "sin":
        h = torch.sin(float(omega0) * F.linear(x, w_in, b_in))
        for idx in range(w_hid.shape[0]):
            h = torch.sin(F.linear(h, w_hid[idx], b_hid[idx]))
    else:
        h = torch.tanh(F.linear(x, w_in, b_in))
        for idx in range(w_hid.shape[0]):
            h = torch.tanh(F.linear(h, w_hid[idx], b_hid[idx]))
    return F.linear(h, w_out, b_out)


def _core(
    x_in: torch.Tensor,
    source_in: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    wavenumber: float,
    damping: float,
    omega0: float,
    activation: str,
    compute_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_dtype = x_in.dtype
    if compute_dtype is not None:
        x = x_in.to(compute_dtype)
        source = source_in.to(compute_dtype)
        w_in, b_in = w_in.to(compute_dtype), b_in.to(compute_dtype)
        w_hid, b_hid = w_hid.to(compute_dtype), b_hid.to(compute_dtype)
        w_out, b_out = w_out.to(compute_dtype), b_out.to(compute_dtype)
    else:
        x = x_in
        source = source_in

    need_graph = any(p.requires_grad for p in (w_in, b_in, w_hid, b_hid, w_out, b_out)) or x_in.requires_grad
    k2 = float(wavenumber) * float(wavenumber)
    gam = float(damping)
    dim = x.shape[1]

    with torch.enable_grad():
        x_req = x if x.requires_grad else x.detach().requires_grad_(True)
        u = _siren_mlp_packed(x_req, w_in, b_in, w_hid, b_hid, w_out, b_out, omega0, activation)

        lap_channels = []
        for c in range(2):
            (du_c,) = torch.autograd.grad(u[:, c].sum(), x_req, create_graph=True, retain_graph=True)
            lap_c = torch.zeros_like(u[:, c])
            for d in range(dim):
                (d2u,) = torch.autograd.grad(
                    du_c[:, d].sum(),
                    x_req,
                    create_graph=need_graph,
                    retain_graph=True,
                )
                lap_c = lap_c + d2u[:, d]
            lap_channels.append(lap_c)

        r_r = lap_channels[0] + k2 * u[:, 0] - gam * u[:, 1] - source[:, 0]
        r_i = lap_channels[1] + k2 * u[:, 1] + gam * u[:, 0] - source[:, 1]
        residual = torch.stack((r_r, r_i), dim=1)

    return u.to(out_dtype).contiguous(), residual.to(out_dtype).contiguous()


def helmholtz_wave_pinn_residual(
    x: torch.Tensor,
    source: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    wavenumber: float = 10.0,
    damping: float = 0.0,
    omega0: float = 10.0,
    activation: str = "sin",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Plain CANN-Bench golden."""
    return _core(
        x, source, w_in, b_in, w_hid, b_hid, w_out, b_out,
        wavenumber, damping, omega0, activation, None,
    )


def helmholtz_wave_pinn_residual_oracle(
    x: torch.Tensor,
    source: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    wavenumber: float = 10.0,
    damping: float = 0.0,
    omega0: float = 10.0,
    activation: str = "sin",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(
        x, source, w_in, b_in, w_hid, b_hid, w_out, b_out,
        wavenumber, damping, omega0, activation, None,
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
    D = int(case_cfg["D"])
    H = int(case_cfg["H"])
    num_hidden = int(case_cfg.get("num_hidden", 2))
    wavenumber = float(case_cfg.get("wavenumber", 10.0))
    damping = float(case_cfg.get("damping", 0.0))
    omega0 = float(case_cfg.get("omega0", 10.0))
    activation = str(case_cfg.get("activation", "sin"))
    vr = case_cfg.get("value_range", [-1.0, 1.0])
    lo, hi = float(vr[0]), float(vr[1])

    x = (torch.rand((N, D), generator=g, dtype=torch.float64) * (hi - lo) + lo).to(device=device, dtype=dtype)
    source = (torch.randn((N, 2), generator=g, dtype=torch.float64) * 0.5).to(device=device, dtype=dtype)

    w_in = (torch.randn((H, D), generator=g, dtype=torch.float64) / math.sqrt(D)).to(device=device, dtype=dtype)
    b_in = (torch.randn((H,), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)
    L_hid = max(0, num_hidden - 1)
    if L_hid > 0:
        w_hid = (torch.randn((L_hid, H, H), generator=g, dtype=torch.float64) / math.sqrt(H)).to(device=device, dtype=dtype)
        b_hid = (torch.randn((L_hid, H), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)
    else:
        w_hid = torch.empty((0, H, H), device=device, dtype=dtype)
        b_hid = torch.empty((0, H), device=device, dtype=dtype)
    w_out = (torch.randn((2, H), generator=g, dtype=torch.float64) / math.sqrt(H)).to(device=device, dtype=dtype)
    b_out = (torch.randn((2,), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)
    return {
        "x": x,
        "source": source,
        "w_in": w_in,
        "b_in": b_in,
        "w_hid": w_hid,
        "b_hid": b_hid,
        "w_out": w_out,
        "b_out": b_out,
        "wavenumber": wavenumber,
        "damping": damping,
        "omega0": omega0,
        "activation": activation,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    u, residual = _core(
        inputs["x"],
        inputs["source"],
        inputs["w_in"],
        inputs["b_in"],
        inputs["w_hid"],
        inputs["b_hid"],
        inputs["w_out"],
        inputs["b_out"],
        float(inputs.get("wavenumber", 10.0)),
        float(inputs.get("damping", 0.0)),
        float(inputs.get("omega0", 10.0)),
        str(inputs.get("activation", "sin")),
        compute_dtype,
    )
    return {"u": u, "residual": residual}


def self_test() -> None:
    # Exact complex plane wave u(x) = exp(i k . x) = [cos(k.x), sin(k.x)]
    # With k = (3, 4) -> |k| = 5, omega0 = 5, w_in = [[3/5, 4/5], [3/5, 4/5]], b_in = [pi/(2*omega0), 0]
    omega0 = 5.0
    k_val = 5.0
    w_in = torch.tensor([[0.6, 0.8], [0.6, 0.8]], dtype=torch.float64)
    b_in = torch.tensor([math.pi / (2.0 * omega0), 0.0], dtype=torch.float64)
    w_hid = torch.empty((0, 2, 2), dtype=torch.float64)
    b_hid = torch.empty((0, 2), dtype=torch.float64)
    w_out = torch.eye(2, dtype=torch.float64)
    b_out = torch.zeros((2,), dtype=torch.float64)

    g = torch.Generator(device="cpu").manual_seed(71)
    x = torch.rand((32, 2), generator=g, dtype=torch.float64) * 2.0 - 1.0
    source_zero = torch.zeros((32, 2), dtype=torch.float64)
    u, res = helmholtz_wave_pinn_residual_oracle(
        x, source_zero, w_in, b_in, w_hid, b_hid, w_out, b_out,
        wavenumber=k_val, damping=0.0, omega0=omega0, activation="sin",
    )
    assert res.abs().max().item() < 1e-11, f"Exact Helmholtz plane-wave residual non-zero: {res.abs().max().item()}"

    # Damped check: with damping = gamma, exact residual for exp(i k.x) is [-gamma*sin(k.x), +gamma*cos(k.x)]
    gamma = 2.5
    _, res_damped = helmholtz_wave_pinn_residual_oracle(
        x, source_zero, w_in, b_in, w_hid, b_hid, w_out, b_out,
        wavenumber=k_val, damping=gamma, omega0=omega0, activation="sin",
    )
    expected_damped = torch.stack((-gamma * u[:, 1], gamma * u[:, 0]), dim=1)
    assert (res_damped - expected_damped).abs().max().item() < 1e-11

    # Gradcheck wrt weights
    cfg_gc = {"N": 4, "D": 2, "H": 4, "num_hidden": 2, "wavenumber": 4.0, "damping": 0.5, "omega0": 3.0, "activation": "sin", "seed": 72}
    inp_gc = get_inputs(cfg_gc, dtype=torch.float64)
    params = tuple(inp_gc[k].clone().requires_grad_(True) for k in ("w_in", "b_in", "w_hid", "b_hid", "w_out", "b_out"))
    assert torch.autograd.gradcheck(
        lambda *ps: helmholtz_wave_pinn_residual_oracle(
            inp_gc["x"], inp_gc["source"], *ps, wavenumber=4.0, damping=0.5, omega0=3.0, activation="sin"
        )[1],
        params,
        eps=1e-6,
        atol=1e-5,
    )
    print("[PASS] M2-L4-04 helmholtz_wave_pinn_residual self_test")


if __name__ == "__main__":
    self_test()
