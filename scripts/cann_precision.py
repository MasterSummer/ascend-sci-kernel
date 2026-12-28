#!/usr/bin/env python3
"""Huawei CANN-Bench official three-region precision checker (benchmark_spec §4.4 / Table 4, 6, 7).

Evaluates candidate tensor output against:
  - golden_fp64: IEEE-754 FP64 oracle truth on CPU
  - cpu_native:  same-precision CPU execution of plain golden (for small-value & cancellation fallback)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

# Table 4: default mean-RE bound tau_d (max-RE bound is 10 * tau_d)
DEFAULT_TAU: dict[str, float] = {
    "float16": 2.0**-10,   # 9.77e-4
    "bfloat16": 2.0**-7,   # 7.81e-3
    "float32": 2.0**-13,   # 1.22e-4
    "float64": 2.0**-26,
}

# Table 6: small-value region thresholds (tau_sv, eps_sv)
SMALL_VALUE_SPEC: dict[str, tuple[float, float]] = {
    "float16": (2.0**-11, 2.0**-16),
    "bfloat16": (2.0**-8, 2.0**-16),
    "float32": (2.0**-14, 2.0**-30),
    "float64": (2.0**-26, 2.0**-45),
}

# Table 7: cancellation region thresholds (tau_cb, tau_cz)
CANCEL_SPEC: dict[str, tuple[float, float]] = {
    "float16": (2.0**-5, 2.0**-5),
    "bfloat16": (2.0**-3, 2.0**-3),
    "float32": (2.0**-8, 2.0**-8),
    "float64": (2.0**-16, 2.0**-16),
}

EPS_RE = 1e-7


@dataclass
class Verdict:
    passed: bool
    reason: str
    mere: float
    mare: float
    max_abs: float
    tau: float
    details: dict[str, Any]


def dtype_name(dt: torch.dtype) -> str:
    return str(dt).removeprefix("torch.")


def check_tensor_cann(
    cand: torch.Tensor,
    golden_fp64: torch.Tensor,
    cpu_native: torch.Tensor | None = None,
    precision_thresholds: dict[str, float] | None = None,
    require_contiguous: bool = True,
) -> Verdict:
    """Apply CANN-Bench mean/max-RE + three-region verdict."""
    if require_contiguous and not cand.is_contiguous():
        return Verdict(False, "non_contiguous_output", float("inf"), float("inf"), float("inf"), 0.0, {})

    if cand.shape != golden_fp64.shape:
        return Verdict(
            False,
            f"shape_mismatch:{tuple(cand.shape)}!={tuple(golden_fp64.shape)}",
            float("inf"),
            float("inf"),
            float("inf"),
            0.0,
            {},
        )

    target_dt = cand.dtype
    dname = dtype_name(target_dt)

    # Integer / boolean exact match
    if not target_dt.is_floating_point:
        eq = torch.equal(cand.cpu(), golden_fp64.cpu().to(target_dt))
        return Verdict(eq, "ok" if eq else "int_mismatch", 0.0 if eq else 1.0, 0.0 if eq else 1.0, 0.0 if eq else 1.0, 0.0, {})

    tau = (precision_thresholds or {}).get(dname, DEFAULT_TAU.get(dname, 2.0**-13))
    max_re_bound = 10.0 * tau

    a = cand.to(device="cpu", dtype=torch.float64)
    g_raw = golden_fp64.to(device="cpu", dtype=torch.float64)
    # Truncated golden: best value representable at target_dt
    g_trunc = g_raw.to(target_dt).to(torch.float64)

    # Special value checks: NaN and +-Inf
    nan_a = torch.isnan(a)
    nan_g = torch.isnan(g_trunc)
    if not torch.equal(nan_a, nan_g):
        return Verdict(False, "nan_mismatch", float("inf"), float("inf"), float("inf"), tau, {})

    inf_a = torch.isinf(a)
    inf_g = torch.isinf(g_trunc)
    both_inf = inf_a & inf_g
    if both_inf.any() and not torch.equal(torch.sign(a[both_inf]), torch.sign(g_trunc[both_inf])):
        return Verdict(False, "inf_sign_mismatch", float("inf"), float("inf"), float("inf"), tau, {})

    # Handle one-sided Inf saturation by clamping to max finite of target_dt
    finfo = torch.finfo(target_dt)
    a_eval = torch.where(inf_a & ~inf_g, torch.sign(a) * float(finfo.max), a)
    g_eval = torch.where(inf_g & ~inf_a, torch.sign(g_trunc) * float(finfo.max), g_trunc)

    valid = ~nan_g & ~both_inf
    if not valid.any():
        return Verdict(True, "all_special_matched", 0.0, 0.0, 0.0, tau, {})

    diff = (a_eval[valid] - g_eval[valid]).abs()
    g_abs = g_eval[valid].abs()
    re = diff / (g_abs + EPS_RE)
    mere = float(re.mean().item())
    mare = float(re.max().item())
    max_abs = float(diff.max().item())

    # Screen 1: direct whole-tensor mean-RE & max-RE pass
    if mere < tau and mare < max_re_bound:
        return Verdict(True, "pass_screen1", mere, mare, max_abs, tau, {})

    # Screen 2: CANN-Bench three-region verdict (normal region vs small-value vs cancellation)
    tau_sv, eps_sv = SMALL_VALUE_SPEC.get(dname, (2.0**-14, 2.0**-30))
    tau_cb, tau_cz = CANCEL_SPEC.get(dname, (2.0**-8, 2.0**-8))

    fail_mask = re >= max_re_bound
    sv_mask = g_abs < tau_sv
    # Cancellation region: small output within cancel boundary OR tiny relative to tensor dynamic range
    cancel_mask = (~sv_mask) & (g_abs < tau_cb) & (a_eval[valid].abs() < tau_cz)
    g_scale = float(g_abs.max().item())
    if g_scale > 1.0:
        rel_floor = g_scale * tau_cb
        cancel_mask = cancel_mask | ((~sv_mask) & (g_abs < rel_floor) & (diff < g_scale * max_re_bound))

    normal_mask = ~sv_mask & ~cancel_mask
    if normal_mask.any():
        normal_re_cand = re[normal_mask]
        normal_mere = float(normal_re_cand.mean().item())
        normal_mare = float(normal_re_cand.max().item())
        normal_fail = fail_mask & normal_mask
        direct_normal_ok = (normal_mere < tau) and (not normal_fail.any())
        if not direct_normal_ok:
            if cpu_native is None:
                if normal_mere >= tau:
                    return Verdict(
                        False,
                        f"normal_mere_exceeded:{normal_mere:.3e}>={tau:.3e}",
                        normal_mere,
                        normal_mare,
                        max_abs,
                        tau,
                        {"normal_mere": normal_mere},
                    )
                return Verdict(
                    False,
                    f"normal_region_mare_fail:{int(normal_fail.sum().item())}_elems",
                    normal_mere,
                    normal_mare,
                    max_abs,
                    tau,
                    {"normal_fail_count": int(normal_fail.sum().item())},
                )

            # Official CANN-Bench §4.4 three-way ratio fallback on normal finite points
            c_all = cpu_native.to(device="cpu", dtype=torch.float64)[valid]
            c_norm = c_all[normal_mask]
            c_finite = torch.isfinite(c_norm)
            if c_finite.any():
                c_re_norm = (c_norm[c_finite] - g_eval[valid][normal_mask][c_finite]).abs() / (
                    g_abs[normal_mask][c_finite] + EPS_RE
                )
                cand_re_fin = normal_re_cand[c_finite]
                mere_npu_fin = float(cand_re_fin.mean().item())
                mare_npu_fin = float(cand_re_fin.max().item())
                mere_nat_fin = float(c_re_norm.mean().item())
                mare_nat_fin = float(c_re_norm.max().item())

                t_default = DEFAULT_TAU.get(dname, 2.0**-13)
                s_ratio = tau_sv * min(1.0, tau / t_default) if t_default > 0 else tau_sv
                mere_ratio = mere_npu_fin / max(mere_nat_fin, s_ratio)
                mare_ratio = mare_npu_fin / max(mare_nat_fin, s_ratio)
                if mere_ratio > 1.5 + 1e-9 or mare_ratio > 5.0 + 1e-9:
                    return Verdict(
                        False,
                        f"normal_ratio_fail:mere_r={mere_ratio:.2f}(<=1.5),mare_r={mare_ratio:.2f}(<=5.0)",
                        mere_npu_fin,
                        mare_npu_fin,
                        max_abs,
                        tau,
                        {
                            "mere_npu": mere_npu_fin,
                            "mere_native": mere_nat_fin,
                            "mere_ratio": mere_ratio,
                            "mare_npu": mare_npu_fin,
                            "mare_native": mare_nat_fin,
                            "mare_ratio": mare_ratio,
                            "s_ratio": s_ratio,
                        },
                    )

    # Compare against CPU same-precision reference if provided
    if cpu_native is None:
        return Verdict(True, "pass_fallback_no_cpu_ref", mere, mare, max_abs, tau, {})

    c = cpu_native.to(device="cpu", dtype=torch.float64)[valid]
    c_diff = (c - g_eval[valid]).abs()
    c_re = c_diff / (g_abs + EPS_RE)

    sv_err_cand = int((sv_mask & (diff > eps_sv)).sum().item())
    sv_err_cpu = int((sv_mask & (c_diff > eps_sv)).sum().item())
    if sv_err_cand > 2 * max(sv_err_cpu, 1):
        return Verdict(
            False,
            f"small_value_ratio_fail:{sv_err_cand}/{max(sv_err_cpu, 1)}",
            mere,
            mare,
            max_abs,
            tau,
            {"sv_err_cand": sv_err_cand, "sv_err_cpu": sv_err_cpu},
        )

    cb_err_cand = int((cancel_mask & fail_mask).sum().item())
    cb_err_cpu = int((cancel_mask & (c_re >= max_re_bound)).sum().item())
    if cb_err_cand > 2 * max(cb_err_cpu, 1):
        return Verdict(
            False,
            f"cancel_ratio_fail:{cb_err_cand}/{max(cb_err_cpu, 1)}",
            mere,
            mare,
            max_abs,
            tau,
            {"cb_err_cand": cb_err_cand, "cb_err_cpu": cb_err_cpu},
        )

    return Verdict(
        True,
        "pass_three_region_fallback",
        mere,
        mare,
        max_abs,
        tau,
        {"sv_err_cand": sv_err_cand, "sv_err_cpu": sv_err_cpu, "cb_err_cand": cb_err_cand, "cb_err_cpu": cb_err_cpu},
    )
