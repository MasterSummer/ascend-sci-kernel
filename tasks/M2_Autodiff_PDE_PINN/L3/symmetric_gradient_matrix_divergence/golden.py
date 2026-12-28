"""Golden reference for M2-L3-04: symmetric_gradient_matrix_divergence (v1.0 source-grounded).

Upstream provenance:
  - Repo:   Qewton-Labs/torchphysics
  - Commit: fc2219419686ed717a3e2840c505012f65394ad6
  - File:   src/torchphysics/utils/differentialoperators/differentialoperators.py
  - Symbol: sym_grad, matrix_div
  - License: Apache-2.0

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


def _mlp_packed(
    x: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    activation: str,
) -> torch.Tensor:
    act_fn = torch.tanh if activation == "tanh" else torch.sin
    h = act_fn(F.linear(x, w_in, b_in))
    for idx in range(w_hid.shape[0]):
        h = act_fn(F.linear(h, w_hid[idx], b_hid[idx]))
    return F.linear(h, w_out, b_out)


def _tp_jac(
    model_out: torch.Tensor,
    vari: torch.Tensor,
    create_graph: bool,
) -> torch.Tensor:
    """Faithful extraction of Qewton-Labs/torchphysics differentialoperators.jac."""
    du_rows = []
    for i in range(model_out.shape[-1]):
        du_i = torch.autograd.grad(
            model_out[..., i].sum(),
            vari,
            create_graph=create_graph,
            retain_graph=True,
        )[0]
        du_rows.append(du_i)
    return torch.stack(du_rows, dim=-2)


def _tp_sym_grad(
    model_out: torch.Tensor,
    vari: torch.Tensor,
    create_graph: bool,
) -> torch.Tensor:
    """Faithful extraction of Qewton-Labs/torchphysics differentialoperators.sym_grad."""
    jac_matrix = _tp_jac(model_out, vari, create_graph=create_graph)
    return 0.5 * (jac_matrix + torch.transpose(jac_matrix, -2, -1))


def _tp_div(
    model_out: torch.Tensor,
    vari: torch.Tensor,
    create_graph: bool,
) -> torch.Tensor:
    """Faithful extraction of Qewton-Labs/torchphysics differentialoperators.div."""
    divergence = torch.zeros((*vari.shape[:-1], 1), device=vari.device, dtype=model_out.dtype)
    if model_out.grad_fn is None:
        return divergence
    for i in range(vari.shape[-1]):
        du = torch.autograd.grad(
            model_out.narrow(-1, i, 1).sum(),
            vari,
            create_graph=create_graph,
            retain_graph=True,
        )[0]
        divergence = divergence + du.narrow(-1, i, 1)
    return divergence


def _tp_matrix_div(
    model_out: torch.Tensor,
    vari: torch.Tensor,
    create_graph: bool,
) -> torch.Tensor:
    """Faithful extraction of Qewton-Labs/torchphysics differentialoperators.matrix_div.

    Preserves model_out.dtype and autograd graph via torch.cat (fixing upstream
    torch.zeros default-dtype truncation in FP64).
    """
    div_cols = []
    for i in range(model_out.shape[1]):
        current_row = model_out.narrow(1, i, 1).squeeze(1)
        div_cols.append(_tp_div(current_row, vari, create_graph=create_graph))
    return torch.cat(div_cols, dim=1)


def _core(
    x_in: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    lam: float,
    mu: float,
    activation: str,
    compute_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_dtype = x_in.dtype
    if compute_dtype is not None:
        x = x_in.to(compute_dtype)
        w_in, b_in = w_in.to(compute_dtype), b_in.to(compute_dtype)
        w_hid, b_hid = w_hid.to(compute_dtype), b_hid.to(compute_dtype)
        w_out, b_out = w_out.to(compute_dtype), b_out.to(compute_dtype)
    else:
        x = x_in

    need_graph = any(p.requires_grad for p in (w_in, b_in, w_hid, b_hid, w_out, b_out)) or x_in.requires_grad
    with torch.enable_grad():
        x_req = x if x.requires_grad else x.detach().requires_grad_(True)
        u = _mlp_packed(x_req, w_in, b_in, w_hid, b_hid, w_out, b_out, activation)
        dim = x_req.shape[1]
        strain = _tp_sym_grad(u, x_req, create_graph=True)
        tr_eps = torch.diagonal(strain, dim1=-2, dim2=-1).sum(dim=-1)  # [N]
        eye = torch.eye(dim, device=x_req.device, dtype=x_req.dtype).unsqueeze(0)
        sigma = float(lam) * tr_eps[:, None, None] * eye + 2.0 * float(mu) * strain
        div_sigma = _tp_matrix_div(sigma, x_req, create_graph=need_graph)

    return strain.to(out_dtype).contiguous(), div_sigma.to(out_dtype).contiguous()


def symmetric_gradient_matrix_divergence(
    x: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    lam: float = 1.0,
    mu: float = 1.0,
    activation: str = "tanh",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Plain CANN-Bench golden."""
    return _core(x, w_in, b_in, w_hid, b_hid, w_out, b_out, lam, mu, activation, None)


def symmetric_gradient_matrix_divergence_oracle(
    x: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_hid: torch.Tensor,
    b_hid: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    lam: float = 1.0,
    mu: float = 1.0,
    activation: str = "tanh",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(x, w_in, b_in, w_hid, b_hid, w_out, b_out, lam, mu, activation, None)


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
    lam = float(case_cfg.get("lam", 1.0))
    mu = float(case_cfg.get("mu", 1.0))
    activation = str(case_cfg.get("activation", "tanh"))
    vr = case_cfg.get("value_range", [-1.0, 1.0])
    lo, hi = float(vr[0]), float(vr[1])

    x = (torch.rand((N, D), generator=g, dtype=torch.float64) * (hi - lo) + lo).to(device=device, dtype=dtype)
    w_in = (torch.randn((H, D), generator=g, dtype=torch.float64) / math.sqrt(D)).to(device=device, dtype=dtype)
    b_in = (torch.randn((H,), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)
    L_hid = max(0, num_hidden - 1)
    if L_hid > 0:
        w_hid = (torch.randn((L_hid, H, H), generator=g, dtype=torch.float64) / math.sqrt(H)).to(device=device, dtype=dtype)
        b_hid = (torch.randn((L_hid, H), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)
    else:
        w_hid = torch.empty((0, H, H), device=device, dtype=dtype)
        b_hid = torch.empty((0, H), device=device, dtype=dtype)
    w_out = (torch.randn((D, H), generator=g, dtype=torch.float64) / math.sqrt(H)).to(device=device, dtype=dtype)
    b_out = (torch.randn((D,), generator=g, dtype=torch.float64) * 0.1).to(device=device, dtype=dtype)
    return {
        "x": x,
        "w_in": w_in,
        "b_in": b_in,
        "w_hid": w_hid,
        "b_hid": b_hid,
        "w_out": w_out,
        "b_out": b_out,
        "lam": lam,
        "mu": mu,
        "activation": activation,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    strain, div_sigma = _core(
        inputs["x"],
        inputs["w_in"],
        inputs["b_in"],
        inputs["w_hid"],
        inputs["b_hid"],
        inputs["w_out"],
        inputs["b_out"],
        float(inputs.get("lam", 1.0)),
        float(inputs.get("mu", 1.0)),
        str(inputs.get("activation", "tanh")),
        compute_dtype,
    )
    return {"strain": strain, "div_sigma": div_sigma}


def self_test() -> None:
    # Verify Navier-Cauchy identity: div(sigma) == mu * lap(u) + (lam + mu) * grad(div(u))
    for act in ("tanh", "sin"):
        cfg = {"N": 12, "D": 3, "H": 8, "num_hidden": 1, "lam": 1.7, "mu": 0.8, "activation": act, "seed": 24}
        inp = get_inputs(cfg, dtype=torch.float64)
        strain, div_sigma = symmetric_gradient_matrix_divergence_oracle(
            inp["x"], inp["w_in"], inp["b_in"], inp["w_hid"], inp["b_hid"], inp["w_out"], inp["b_out"],
            lam=inp["lam"], mu=inp["mu"], activation=act,
        )
        # Symmetry check
        assert (strain - strain.transpose(1, 2)).abs().max().item() < 1e-15

        # Closed-form 1-hidden-layer Navier-Cauchy formula
        z = F.linear(inp["x"], inp["w_in"], inp["b_in"])
        if act == "tanh":
            y = torch.tanh(z)
            d2y = -2.0 * y * (1.0 - y * y)
        else:
            d2y = -torch.sin(z)
        # H_{i, j, k} = d^2 u_i / (dx_j dx_k) = sum_h w_out[i, h] * d2y[:, h] * w_in[h, j] * w_in[h, k]
        w_in, w_out = inp["w_in"], inp["w_out"]
        w_norm2 = (w_in * w_in).sum(dim=1)  # [H]
        lap_u = torch.einsum("ih,nh,h->ni", w_out, d2y, w_norm2)
        # grad(div u)_i = sum_k d^2 u_k / (dx_k dx_i)
        wk_dot_wo = (w_out * w_in.T).sum(dim=0)  # sum_k w_out[k, h] * w_in[h, k], [H]
        grad_div_u = torch.einsum("h,nh,hi->ni", wk_dot_wo, d2y, w_in)
        div_ref = inp["mu"] * lap_u + (inp["lam"] + inp["mu"]) * grad_div_u
        err = (div_sigma - div_ref).abs().max().item()
        assert err < 1e-12, f"Navier-Cauchy mismatch for {act}: max_err={err}"

    cfg_gc = {"N": 4, "D": 2, "H": 4, "num_hidden": 2, "lam": 1.2, "mu": 0.9, "activation": "tanh", "seed": 36}
    inp_gc = get_inputs(cfg_gc, dtype=torch.float64)
    params = tuple(inp_gc[k].clone().requires_grad_(True) for k in ("w_in", "b_in", "w_hid", "b_hid", "w_out", "b_out"))
    assert torch.autograd.gradcheck(
        lambda *ps: symmetric_gradient_matrix_divergence_oracle(
            inp_gc["x"], *ps, lam=inp_gc["lam"], mu=inp_gc["mu"], activation="tanh"
        )[1],
        params,
        eps=1e-6,
        atol=1e-5,
    )
    print("[PASS] M2-L3-04 symmetric_gradient_matrix_divergence self_test")


if __name__ == "__main__":
    self_test()
