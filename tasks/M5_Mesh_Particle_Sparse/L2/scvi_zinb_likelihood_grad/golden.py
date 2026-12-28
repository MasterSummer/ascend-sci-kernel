"""Golden reference for M5-L2-05: scvi_zinb_likelihood_grad.

Source-grounded v1.1 golden extracted directly from `scverse/scvi-tools`:
  `src/scvi/distributions/_negative_binomial.py` (`_log_nb_rates`, `log_zinb_positive`)
  commit 71fb046aa292ac4082c9cea752fee95e8176f5d1.

Computes the stabilized Zero-Inflated Negative Binomial (ZINB) elementwise
log-likelihood `log_zinb_positive(x, mu, theta, pi, eps)` and its exact
analytical partial derivatives `(grad_mu, grad_theta, grad_pi)`.

Pure PyTorch + stdlib only, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`scvi_zinb_likelihood_grad` /
`scvi_zinb_likelihood_grad_oracle`) and ASK standalone runner.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def _core(
    x: torch.Tensor,
    mu: torch.Tensor,
    theta: torch.Tensor,
    pi: torch.Tensor,
    eps: float,
    compute_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out_dtype = x.dtype
    if compute_dtype is not None:
        x = x.to(compute_dtype)
        mu = mu.to(compute_dtype)
        theta = theta.to(compute_dtype)
        pi = pi.to(compute_dtype)

    # Support 1D shared per-gene theta as in scvi-tools log_zinb_positive
    if theta.ndim == 1:
        theta = theta.view(1, theta.size(0)).expand_as(x)

    eps_val = float(eps)

    # Exact scvi-tools `_log_nb_rates(mu, theta, eps)`
    theta_eps = theta + eps_val
    mu_eps = mu + eps_val
    log_theta_rate = -torch.log1p(mu / theta_eps)
    log_mu_rate = -torch.log1p(theta / mu_eps)

    # Exact scvi-tools `log_zinb_positive`
    softplus_pi = F.softplus(-pi)
    pi_theta_log = -pi + theta * log_theta_rate

    case_zero = F.softplus(pi_theta_log) - softplus_pi
    case_non_zero = (
        -softplus_pi
        + pi_theta_log
        + x * log_mu_rate
        + torch.lgamma(x + theta)
        - torch.lgamma(theta)
        - torch.lgamma(x + 1.0)
    )

    is_zero = x < eps_val
    log_prob = torch.where(is_zero, case_zero, case_non_zero)

    # Exact analytical partial derivatives d(log_prob)/d(mu, theta, pi)
    denom_t = theta_eps + mu
    denom_m = mu_eps + theta
    dz_dmu = -theta / denom_t
    dz_dtheta = log_theta_rate + (theta * mu) / (theta_eps * denom_t)

    p0 = torch.sigmoid(pi_theta_log)

    grad_mu_zero = p0 * dz_dmu
    grad_mu_pos = dz_dmu + (x * theta) / (mu_eps * denom_m)
    grad_mu = torch.where(is_zero, grad_mu_zero, grad_mu_pos)

    grad_theta_zero = p0 * dz_dtheta
    grad_theta_pos = (
        dz_dtheta
        - x / denom_m
        + torch.digamma(x + theta)
        - torch.digamma(theta)
    )
    grad_theta = torch.where(is_zero, grad_theta_zero, grad_theta_pos)

    # Cancellation-free sigmoid(-pi) - sigmoid(pi_theta_log) for both signs of pi
    grad_pi_zero = torch.where(
        pi < 0.0,
        torch.sigmoid(-pi_theta_log) - torch.sigmoid(pi),
        torch.sigmoid(-pi) - p0,
    )
    grad_pi_pos = -torch.sigmoid(pi)
    grad_pi = torch.where(is_zero, grad_pi_zero, grad_pi_pos)

    return (
        log_prob.to(out_dtype).contiguous(),
        grad_mu.to(out_dtype).contiguous(),
        grad_theta.to(out_dtype).contiguous(),
        grad_pi.to(out_dtype).contiguous(),
    )


def scvi_zinb_likelihood_grad(
    x: torch.Tensor,
    mu: torch.Tensor,
    theta: torch.Tensor,
    pi: torch.Tensor,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Plain CANN-Bench golden."""
    return _core(x, mu, theta, pi, eps, None)


def scvi_zinb_likelihood_grad_oracle(
    x: torch.Tensor,
    mu: torch.Tensor,
    theta: torch.Tensor,
    pi: torch.Tensor,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(x, mu, theta, pi, eps, None)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))

    N = int(case_cfg["N"])
    G = int(case_cfg["G"])
    eps = float(case_cfg.get("eps", 1e-8))
    zero_frac = float(case_cfg.get("zero_frac", 0.55))
    mu_scale = float(case_cfg.get("mu_scale", 5.0))
    theta_scale = float(case_cfg.get("theta_scale", 2.0))
    pi_range = float(case_cfg.get("pi_range", 3.0))
    vr = case_cfg.get("value_range", [0.0, 50.0])
    lo, hi = float(vr[0]), float(vr[1])

    # Generate realistic sparse scRNA-seq non-negative counts
    u = torch.rand((N, G), generator=g, dtype=torch.float64)
    # Exponential-like discrete positive counts clamped to [max(1, lo), max(1, hi)]
    raw_counts = torch.floor(-torch.log(torch.rand((N, G), generator=g, dtype=torch.float64).clamp_min(1e-6)) * mu_scale) + 1.0
    if hi > 0.0:
        raw_counts = raw_counts.clamp(min=max(1.0, lo), max=max(1.0, hi))
    else:
        raw_counts = torch.zeros((N, G), dtype=torch.float64)
    x = torch.where(u < zero_frac, torch.zeros_like(raw_counts), raw_counts)

    # Positive NB mean mu and inverse dispersion theta
    mu = torch.exp(torch.randn((N, G), generator=g, dtype=torch.float64) * 0.7) * mu_scale
    mu = mu.clamp(min=1e-3, max=max(1e4, hi * 2.0))
    theta = torch.exp(torch.randn((N, G), generator=g, dtype=torch.float64) * 0.5) * theta_scale
    theta = theta.clamp(min=1e-2, max=1e3)
    pi = (torch.rand((N, G), generator=g, dtype=torch.float64) * 2.0 - 1.0) * pi_range

    return {
        "x": x.to(device=device, dtype=dtype),
        "mu": mu.to(device=device, dtype=dtype),
        "theta": theta.to(device=device, dtype=dtype),
        "pi": pi.to(device=device, dtype=dtype),
        "eps": eps,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    log_prob, grad_mu, grad_theta, grad_pi = _core(
        inputs["x"],
        inputs["mu"],
        inputs["theta"],
        inputs["pi"],
        float(inputs.get("eps", 1e-8)),
        compute_dtype,
    )
    return {
        "log_prob": log_prob,
        "grad_mu": grad_mu,
        "grad_theta": grad_theta,
        "grad_pi": grad_pi,
    }


def self_test() -> None:
    cfg = {"N": 32, "G": 48, "zero_frac": 0.5, "mu_scale": 8.0, "theta_scale": 2.5, "pi_range": 4.0, "seed": 42}
    inp = get_inputs(cfg, device="cpu", dtype=torch.float64)
    x = inp["x"]
    mu = inp["mu"].clone().requires_grad_(True)
    theta = inp["theta"].clone().requires_grad_(True)
    pi = inp["pi"].clone().requires_grad_(True)
    eps = inp["eps"]

    lp, g_mu, g_th, g_pi = scvi_zinb_likelihood_grad_oracle(x, mu, theta, pi, eps=eps)

    # 1. Exact 1:1 match against scvi-tools `_negative_binomial.py:log_zinb_positive` + autograd
    log_theta_rate = -torch.log1p(mu / (theta + eps))
    log_mu_rate = -torch.log1p(theta / (mu + eps))
    softplus_pi = F.softplus(-pi)
    pi_theta_log = -pi + theta * log_theta_rate
    case_zero = F.softplus(pi_theta_log) - softplus_pi
    case_non_zero = (
        -softplus_pi
        + pi_theta_log
        + x * log_mu_rate
        + torch.lgamma(x + theta)
        - torch.lgamma(theta)
        - torch.lgamma(x + 1)
    )
    lp_ref = torch.where(x < eps, case_zero, case_non_zero)
    ref_g_mu, ref_g_th, ref_g_pi = torch.autograd.grad(lp_ref.sum(), (mu, theta, pi))

    err_lp = (lp.detach() - lp_ref.detach()).abs().max().item()
    err_mu = (g_mu.detach() - ref_g_mu.detach()).abs().max().item()
    err_th = (g_th.detach() - ref_g_th.detach()).abs().max().item()
    err_pi = (g_pi.detach() - ref_g_pi.detach()).abs().max().item()
    max_err = max(err_lp, err_mu, err_th, err_pi)
    assert max_err < 1e-13, f"Upstream ZINB mismatch: lp={err_lp}, mu={err_mu}, th={err_th}, pi={err_pi}"

    # 2. Normalization check: sum_{k=0}^{200} exp(log_prob(k)) == 1
    k = torch.arange(0, 200, dtype=torch.float64).unsqueeze(1)
    mu_t = torch.full((200, 1), 3.5, dtype=torch.float64)
    th_t = torch.full((200, 1), 2.0, dtype=torch.float64)
    pi_t = torch.full((200, 1), -0.7, dtype=torch.float64)
    lp_k, _, _, _ = scvi_zinb_likelihood_grad_oracle(k, mu_t, th_t, pi_t, eps=1e-12)
    prob_sum = torch.exp(lp_k).sum().item()
    assert abs(prob_sum - 1.0) < 1e-9, f"ZINB probabilities do not sum to 1: {prob_sum}"

    # 3. Gradcheck on log_prob
    inp_gc = get_inputs({"N": 4, "G": 5, "seed": 7}, dtype=torch.float64)
    mu_gc = inp_gc["mu"].clone().requires_grad_(True)
    th_gc = inp_gc["theta"].clone().requires_grad_(True)
    pi_gc = inp_gc["pi"].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda m, t, p: scvi_zinb_likelihood_grad_oracle(inp_gc["x"], m, t, p, eps=inp_gc["eps"])[0],
        (mu_gc, th_gc, pi_gc),
        eps=1e-6,
        atol=1e-6,
    )
    print(f"[PASS] M5-L2-05 scvi_zinb_likelihood_grad self_test (max_err={max_err:.3e})")


if __name__ == "__main__":
    self_test()
