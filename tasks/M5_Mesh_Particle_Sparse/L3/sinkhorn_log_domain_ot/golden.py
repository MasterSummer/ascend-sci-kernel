"""Golden reference for M5-L3-07: sinkhorn_log_domain_ot.

Source-grounded v1.1 golden extracted directly from `jeanfeydy/geomloss`:
  `src/geomloss/_legacy/sinkhorn_samples.py` (`softmin_tensorized`, `cost_routines`)
  `src/geomloss/ot/_abstract_solvers/sinkhorn_ot.py` (`sinkhorn_loop` symmetric dual updates & debiasing)
  commit 00e493f36bd6cc8471526e59afc07193a1926e47.

Computes stabilized log-domain symmetric Sinkhorn dual potentials (`f_aa`, `g_bb`,
`f_ba`, `g_ab`) via `logsumexp` soft-C-transforms and returns the (debiased)
Sinkhorn divergence `S_eps(alpha, beta)` along with dual potentials `(f, g)`.

Pure PyTorch + stdlib only, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`sinkhorn_log_domain_ot` /
`sinkhorn_log_domain_ot_oracle`) and ASK standalone runner.
"""

from __future__ import annotations

from typing import Any

import torch


def _cost_matrix(x: torch.Tensor, y: torch.Tensor, p: int) -> torch.Tensor:
    """Exact GeomLoss cost_routines: p=2 -> 0.5*||x-y||^2, p=1 -> ||x-y||."""
    diff = x.unsqueeze(2) - y.unsqueeze(1)  # [B, N, M, D]
    sq = (diff * diff).sum(dim=-1)  # [B, N, M]
    if p == 2:
        return 0.5 * sq
    if p == 1:
        pos = sq > 0.0
        return torch.where(pos, torch.sqrt(torch.where(pos, sq, torch.ones_like(sq))), torch.zeros_like(sq))
    raise ValueError(f"Unsupported p={p}; expected 1 or 2.")


def _softmin_tensorized(eps: float, C_xy: torch.Tensor, h_y: torch.Tensor) -> torch.Tensor:
    """Exact `geomloss._legacy.sinkhorn_samples.softmin_tensorized`."""
    B = C_xy.shape[0]
    return -eps * (h_y.view(B, 1, -1) - C_xy / eps).logsumexp(dim=2).view(B, -1)


def _log_weights(w: torch.Tensor) -> torch.Tensor:
    """Exact GeomLoss `log_weights`: log(w) with -100000.0 floor for w <= 0."""
    pos = w > 0.0
    safe_w = torch.where(pos, w, torch.ones_like(w))
    return torch.where(pos, torch.log(safe_w), torch.full_like(w, -100000.0))


def _core(
    a: torch.Tensor,
    x: torch.Tensor,
    b: torch.Tensor,
    y: torch.Tensor,
    eps: float,
    n_iters: int,
    p: int,
    debias: bool,
    compute_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out_dtype = x.dtype
    if compute_dtype is not None:
        a = a.to(compute_dtype)
        x = x.to(compute_dtype)
        b = b.to(compute_dtype)
        y = y.to(compute_dtype)

    eps_val = float(eps)
    p_val = int(p)
    iters = int(n_iters)
    use_debias = bool(debias)

    a_log = _log_weights(a)  # [B, N]
    b_log = _log_weights(b)  # [B, M]

    C_xy = _cost_matrix(x, y, p_val)  # [B, N, M]
    C_yx = C_xy.transpose(1, 2).contiguous()  # [B, M, N]

    if use_debias:
        C_xx = _cost_matrix(x, x, p_val)  # [B, N, N]
        C_yy = _cost_matrix(y, y, p_val)  # [B, M, M]
    else:
        C_xx = None
        C_yy = None

    # Initialization (exact GeomLoss balanced Sinkhorn starting potentials)
    f_ba = _softmin_tensorized(eps_val, C_xy, b_log)
    g_ab = _softmin_tensorized(eps_val, C_yx, a_log)
    if use_debias:
        assert C_xx is not None and C_yy is not None
        f_aa = _softmin_tensorized(eps_val, C_xx, a_log)
        g_bb = _softmin_tensorized(eps_val, C_yy, b_log)
    else:
        f_aa = None
        g_bb = None

    # Symmetrized log-domain Sinkhorn iterations (GeomLoss Algorithm 3.5)
    for _ in range(iters):
        ft_ba = _softmin_tensorized(eps_val, C_xy, b_log + g_ab / eps_val)
        gt_ab = _softmin_tensorized(eps_val, C_yx, a_log + f_ba / eps_val)
        f_ba = 0.5 * (f_ba + ft_ba)
        g_ab = 0.5 * (g_ab + gt_ab)

        if use_debias:
            assert C_xx is not None and C_yy is not None and f_aa is not None and g_bb is not None
            ft_aa = _softmin_tensorized(eps_val, C_xx, a_log + f_aa / eps_val)
            gt_bb = _softmin_tensorized(eps_val, C_yy, b_log + g_bb / eps_val)
            f_aa = 0.5 * (f_aa + ft_aa)
            g_bb = 0.5 * (g_bb + gt_bb)

    # Final parallel extrapolation step (GeomLoss `last_extrapolation=True`)
    f_ba_fin = _softmin_tensorized(eps_val, C_xy, b_log + g_ab / eps_val)
    g_ab_fin = _softmin_tensorized(eps_val, C_yx, a_log + f_ba / eps_val)
    f_ba, g_ab = f_ba_fin, g_ab_fin

    if use_debias:
        assert C_xx is not None and C_yy is not None and f_aa is not None and g_bb is not None
        f_aa = _softmin_tensorized(eps_val, C_xx, a_log + f_aa / eps_val)
        g_bb = _softmin_tensorized(eps_val, C_yy, b_log + g_bb / eps_val)
        f_out = f_ba - f_aa
        g_out = g_ab - g_bb
        mass_diff = a.sum(dim=-1) - b.sum(dim=-1)
        cost = (a * f_out).sum(dim=-1) + (b * g_out).sum(dim=-1) + 0.5 * eps_val * (mass_diff * mass_diff)
    else:
        f_out = f_ba
        g_out = g_ab
        cost = (a * f_out).sum(dim=-1) + (b * g_out).sum(dim=-1)

    return (
        cost.to(out_dtype).contiguous(),
        f_out.to(out_dtype).contiguous(),
        g_out.to(out_dtype).contiguous(),
    )


def sinkhorn_log_domain_ot(
    a: torch.Tensor,
    x: torch.Tensor,
    b: torch.Tensor,
    y: torch.Tensor,
    eps: float = 0.05,
    n_iters: int = 20,
    p: int = 2,
    debias: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Plain CANN-Bench golden."""
    return _core(a, x, b, y, eps, n_iters, p, debias, None)


def sinkhorn_log_domain_ot_oracle(
    a: torch.Tensor,
    x: torch.Tensor,
    b: torch.Tensor,
    y: torch.Tensor,
    eps: float = 0.05,
    n_iters: int = 20,
    p: int = 2,
    debias: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(a, x, b, y, eps, n_iters, p, debias, None)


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
    M = int(case_cfg["M"])
    D = int(case_cfg["D"])
    eps = float(case_cfg.get("eps", 0.05))
    n_iters = int(case_cfg.get("n_iters", 20))
    p = int(case_cfg.get("p", 2))
    debias = bool(case_cfg.get("debias", True))
    uniform_weights = bool(case_cfg.get("uniform_weights", False))
    vr = case_cfg.get("value_range", [-1.0, 1.0])
    lo, hi = float(vr[0]), float(vr[1])

    x = torch.rand((B, N, D), generator=g, dtype=torch.float64) * (hi - lo) + lo
    y = torch.rand((B, M, D), generator=g, dtype=torch.float64) * (hi - lo) + lo
    if uniform_weights:
        a = torch.full((B, N), 1.0 / max(N, 1), dtype=torch.float64)
        b = torch.full((B, M), 1.0 / max(M, 1), dtype=torch.float64)
    else:
        a_raw = torch.rand((B, N), generator=g, dtype=torch.float64) + 0.1
        b_raw = torch.rand((B, M), generator=g, dtype=torch.float64) + 0.1
        a = a_raw / a_raw.sum(dim=-1, keepdim=True)
        b = b_raw / b_raw.sum(dim=-1, keepdim=True)

    return {
        "a": a.to(device=device, dtype=dtype),
        "x": x.to(device=device, dtype=dtype),
        "b": b.to(device=device, dtype=dtype),
        "y": y.to(device=device, dtype=dtype),
        "eps": eps,
        "n_iters": n_iters,
        "p": p,
        "debias": debias,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    cost, f, g = _core(
        inputs["a"],
        inputs["x"],
        inputs["b"],
        inputs["y"],
        float(inputs.get("eps", 0.05)),
        int(inputs.get("n_iters", 20)),
        int(inputs.get("p", 2)),
        bool(inputs.get("debias", True)),
        compute_dtype,
    )
    return {"cost": cost, "f": f, "g": g}


def self_test() -> None:
    cfg = {"B": 2, "N": 18, "M": 22, "D": 3, "eps": 0.1, "n_iters": 30, "p": 2, "debias": True, "seed": 42}
    inp = get_inputs(cfg, device="cpu", dtype=torch.float64)
    cost, f, g = sinkhorn_log_domain_ot_oracle(
        inp["a"], inp["x"], inp["b"], inp["y"],
        eps=inp["eps"], n_iters=inp["n_iters"], p=inp["p"], debias=inp["debias"],
    )

    # 1. Exact 1:1 match against geomloss softmin_tensorized + sinkhorn_loop
    def upstream_softmin(eps_u: float, C: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        B_u = C.shape[0]
        return -eps_u * (h.view(B_u, 1, -1) - C / eps_u).logsumexp(2).view(B_u, -1)

    a, x, b, y = inp["a"], inp["x"], inp["b"], inp["y"]
    eps = inp["eps"]
    a_log, b_log = torch.log(a), torch.log(b)
    C_xy = ((x[:, :, None, :] - y[:, None, :, :]) ** 2).sum(-1) / 2.0
    C_yx = ((y[:, :, None, :] - x[:, None, :, :]) ** 2).sum(-1) / 2.0
    C_xx = ((x[:, :, None, :] - x[:, None, :, :]) ** 2).sum(-1) / 2.0
    C_yy = ((y[:, :, None, :] - y[:, None, :, :]) ** 2).sum(-1) / 2.0
    f_ba = upstream_softmin(eps, C_xy, b_log)
    g_ab = upstream_softmin(eps, C_yx, a_log)
    f_aa = upstream_softmin(eps, C_xx, a_log)
    g_bb = upstream_softmin(eps, C_yy, b_log)
    for _ in range(inp["n_iters"]):
        ft_ba = upstream_softmin(eps, C_xy, b_log + g_ab / eps)
        gt_ab = upstream_softmin(eps, C_yx, a_log + f_ba / eps)
        ft_aa = upstream_softmin(eps, C_xx, a_log + f_aa / eps)
        gt_bb = upstream_softmin(eps, C_yy, b_log + g_bb / eps)
        f_ba, g_ab = 0.5 * (f_ba + ft_ba), 0.5 * (g_ab + gt_ab)
        f_aa, g_bb = 0.5 * (f_aa + ft_aa), 0.5 * (g_bb + gt_bb)
    f_ba, g_ab = (
        upstream_softmin(eps, C_xy, b_log + g_ab / eps),
        upstream_softmin(eps, C_yx, a_log + f_ba / eps),
    )
    f_aa = upstream_softmin(eps, C_xx, a_log + f_aa / eps)
    g_bb = upstream_softmin(eps, C_yy, b_log + g_bb / eps)
    f_ref = f_ba - f_aa
    g_ref = g_ab - g_bb
    cost_ref = (a * f_ref).sum(-1) + (b * g_ref).sum(-1)

    max_err = max(
        (cost - cost_ref).abs().max().item(),
        (f - f_ref).abs().max().item(),
        (g - g_ref).abs().max().item(),
    )
    assert max_err < 1e-13, f"GeomLoss 1:1 mismatch: {max_err}"

    # 2. Debiased identity S_eps(alpha, alpha) == 0 and non-negativity S_eps(alpha, beta) >= 0
    cost_self, f_self, g_self = sinkhorn_log_domain_ot_oracle(
        a, x, a, x, eps=eps, n_iters=20, p=2, debias=True
    )
    assert cost_self.abs().max().item() < 1e-14, f"S_eps(a, a) != 0: {cost_self}"
    assert f_self.abs().max().item() < 1e-14 and g_self.abs().max().item() < 1e-14
    assert (cost >= -1e-12).all(), f"Negative Sinkhorn divergence: {cost}"

    # 3. Symmetry S_eps(alpha, beta) == S_eps(beta, alpha)
    cost_sw, f_sw, g_sw = sinkhorn_log_domain_ot_oracle(
        b, y, a, x, eps=eps, n_iters=inp["n_iters"], p=2, debias=True
    )
    assert (cost - cost_sw).abs().max().item() < 1e-13
    assert (f - g_sw).abs().max().item() < 1e-13
    assert (g - f_sw).abs().max().item() < 1e-13

    # 4. Marginal conservation of converged transport plan P_ij = a_i b_j exp((f_ba + g_ab - C_xy)/eps)
    _, f_raw, g_raw = sinkhorn_log_domain_ot_oracle(
        a, x, b, y, eps=0.2, n_iters=150, p=2, debias=False
    )
    P = a.unsqueeze(-1) * b.unsqueeze(-2) * torch.exp((f_raw.unsqueeze(-1) + g_raw.unsqueeze(-2) - C_xy) / 0.2)
    row_err = (P.sum(dim=-1) - a).abs().max().item()
    col_err = (P.sum(dim=-2) - b).abs().max().item()
    assert row_err < 1e-6 and col_err < 1e-6, f"Transport marginals failed: row={row_err}, col={col_err}"

    # 5. Gradcheck
    inp_gc = get_inputs({"B": 1, "N": 5, "M": 6, "D": 2, "eps": 0.2, "n_iters": 6, "p": 2, "debias": True, "seed": 7}, dtype=torch.float64)
    x_gc = inp_gc["x"].clone().requires_grad_(True)
    y_gc = inp_gc["y"].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda x_in, y_in: sinkhorn_log_domain_ot_oracle(
            inp_gc["a"], x_in, inp_gc["b"], y_in,
            eps=inp_gc["eps"], n_iters=inp_gc["n_iters"], p=inp_gc["p"], debias=inp_gc["debias"],
        )[0],
        (x_gc, y_gc),
        eps=1e-6,
        atol=1e-6,
    )
    print(f"[PASS] M5-L3-07 sinkhorn_log_domain_ot self_test (max_err={max_err:.3e})")


if __name__ == "__main__":
    self_test()
