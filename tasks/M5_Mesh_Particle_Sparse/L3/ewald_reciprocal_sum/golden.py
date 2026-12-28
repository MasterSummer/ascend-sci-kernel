"""Golden reference for M5-L3-04: ewald_reciprocal_sum.

Source-grounded v1.0 golden extracted directly from `lab-cosmo/torch-pme`:
  `src/torchpme/calculators/ewald.py` (`EwaldCalculator._compute_kspace`)
  commit 944cf7097155fd7d1241059a26bd4c3e32c4c160.

Implements the exact reciprocal k-space Poisson summation core of `EwaldCalculator._compute_kspace`
with `smearing = 1 / (sqrt(2) * alpha)` (so `0.5 * smearing^2 * |k|^2 = |k|^2 / (4 * alpha^2)`),
`G(k) = (4*pi*k_coulomb) * exp(-0.5 * smearing^2 * |k|^2) / |k|^2` (`G(0) = 0`), per-atom
electrostatic potential `potentials = (1/V) * sum_k G(k) * (C_k cos(k.r) + D_k sin(k.r))`
(corresponding to `2 * EwaldCalculator._compute_kspace` pure k-space potential before pair
double-counting `/ 2`), total reciprocal energy `energy = 0.5 * sum_i q_i * potentials_i`,
and exact analytical conservative forces `forces = -grad_pos(energy)`.

Pure PyTorch + stdlib only, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`ewald_reciprocal_sum` / `ewald_reciprocal_sum_oracle`)
and ASK standalone runner (`get_inputs` / `golden_forward` / `self_test`).
"""

from __future__ import annotations

import math
from typing import Any

import torch


def _core(
    pos: torch.Tensor,
    charges: torch.Tensor,
    k_vecs: torch.Tensor,
    alpha: float,
    volume: float,
    k_coulomb: float,
    compute_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out_dtype = pos.dtype
    if compute_dtype is not None:
        pos = pos.to(compute_dtype)
        charges = charges.to(compute_dtype)
        k_vecs = k_vecs.to(compute_dtype)

    N = pos.shape[0]
    Nk = k_vecs.shape[0]
    device = pos.device
    dt = pos.dtype

    if N == 0 or Nk == 0:
        return (
            torch.zeros((1,), device=device, dtype=out_dtype).contiguous(),
            torch.zeros((N, 3), device=device, dtype=out_dtype).contiguous(),
            torch.zeros((N,), device=device, dtype=out_dtype).contiguous(),
        )

    # Exact torch-pme EwaldCalculator._compute_kspace k-space Green's function:
    # smearing = 1 / (sqrt(2) * alpha) => 0.5 * smearing^2 = 1 / (4 * alpha^2)
    prefactor = 4.0 * math.pi * float(k_coulomb)
    inv_vol = 1.0 / float(volume)
    half_smearing_sq = 1.0 / (4.0 * float(alpha) * float(alpha))

    # Chunk over k-vectors to avoid materializing huge [Nk, N] phase matrices
    chunk_k = max(1, min(Nk, max(1, 524288 // max(N, 1))))
    energy_acc = torch.zeros((), device=device, dtype=dt)
    forces_acc = torch.zeros((N, 3), device=device, dtype=dt)
    pot_acc = torch.zeros((N,), device=device, dtype=dt)

    for k0 in range(0, Nk, chunk_k):
        k1 = min(k0 + chunk_k, Nk)
        kc = k_vecs[k0:k1]  # [M, 3]
        knorm_sq = torch.sum(kc * kc, dim=-1)  # [M]
        nz = knorm_sq > 0.0
        safe_k2 = torch.where(nz, knorm_sq, torch.ones_like(knorm_sq))
        G = torch.where(
            nz,
            prefactor * torch.exp(-half_smearing_sq * safe_k2) / safe_k2,
            torch.zeros_like(knorm_sq),
        )  # [M]

        # torch-pme: trig_args = kvectors @ positions.T  [M, N]
        trig_args = kc @ pos.transpose(0, 1)  # [M, N]
        c = torch.cos(trig_args)  # [M, N]
        s = torch.sin(trig_args)  # [M, N]

        # Structure factors: C_m = sum_j q_j cos(k_m . r_j), D_m = sum_j q_j sin(k_m . r_j)
        C = c @ charges  # [M]
        D = s @ charges  # [M]

        g_over_v = G * inv_vol  # [M]
        gC = g_over_v * C  # [M]
        gD = g_over_v * D  # [M]

        # Potential phi_i = (1/V) * sum_m G_m * (C_m cos + D_m sin)
        pot_acc = pot_acc + (c.transpose(0, 1) @ gC + s.transpose(0, 1) @ gD)

        # Total reciprocal energy E = 0.5 * sum_m (G_m / V) * (C_m^2 + D_m^2) = 0.5 * sum_i q_i * phi_i
        energy_acc = energy_acc + 0.5 * (g_over_v * (C * C + D * D)).sum()

        # Analytical conservative force F_j = -dE/dr_j = q_j * sum_m (G_m / V) * (C_m sin - D_m cos) * k_m
        gCk = gC.unsqueeze(-1) * kc  # [M, 3]
        gDk = gD.unsqueeze(-1) * kc  # [M, 3]
        forces_acc = forces_acc + charges.unsqueeze(-1) * (
            s.transpose(0, 1) @ gCk - c.transpose(0, 1) @ gDk
        )

    energy = energy_acc.unsqueeze(0)
    return (
        energy.to(out_dtype).contiguous(),
        forces_acc.to(out_dtype).contiguous(),
        pot_acc.to(out_dtype).contiguous(),
    )


def ewald_reciprocal_sum(
    pos: torch.Tensor,
    charges: torch.Tensor,
    k_vecs: torch.Tensor,
    alpha: float = 0.3,
    volume: float = 1000.0,
    k_coulomb: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Plain CANN-Bench golden."""
    return _core(pos, charges, k_vecs, alpha, volume, k_coulomb, None)


def ewald_reciprocal_sum_oracle(
    pos: torch.Tensor,
    charges: torch.Tensor,
    k_vecs: torch.Tensor,
    alpha: float = 0.3,
    volume: float = 1000.0,
    k_coulomb: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(pos, charges, k_vecs, alpha, volume, k_coulomb, None)


def _generate_k_lattice(Nk: int, box_len: float) -> torch.Tensor:
    """Generate Nk shortest non-zero reciprocal lattice vectors k = (2*pi/L) * (nx, ny, nz)."""
    n_max = max(1, int(math.ceil((Nk / 4.0) ** (1.0 / 3.0))) + 1)
    while (2 * n_max + 1) ** 3 - 1 < Nk:
        n_max += 1
    rng = torch.arange(-n_max, n_max + 1, dtype=torch.int64)
    nx, ny, nz = torch.meshgrid(rng, rng, rng, indexing="ij")
    grid = torch.stack((nx.reshape(-1), ny.reshape(-1), nz.reshape(-1)), dim=-1)
    n2 = (grid * grid).sum(dim=-1)
    nz_mask = n2 > 0
    grid = grid[nz_mask]
    n2 = n2[nz_mask]
    order = torch.argsort(n2, stable=True)
    selected = grid[order[:Nk]].to(torch.float64)
    return selected * (2.0 * math.pi / box_len)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))

    N = int(case_cfg["N"])
    Nk = int(case_cfg["Nk"])
    alpha = float(case_cfg.get("alpha", 0.35))
    box_len = float(case_cfg.get("box_len", 10.0))
    k_coulomb = float(case_cfg.get("k_coulomb", 1.0))
    neutral = bool(case_cfg.get("neutral", True))
    vr = case_cfg.get("value_range", [-1.0, 1.0])
    lo, hi = float(vr[0]), float(vr[1])

    volume = box_len ** 3
    pos = torch.rand((N, 3), generator=g, dtype=torch.float64) * box_len
    charges = torch.rand((N,), generator=g, dtype=torch.float64) * (hi - lo) + lo
    if neutral and N > 1 and not (lo == 0.0 and hi == 0.0):
        charges = charges - charges.mean()
    k_vecs = _generate_k_lattice(Nk, box_len)

    return {
        "pos": pos.to(device=device, dtype=dtype),
        "charges": charges.to(device=device, dtype=dtype),
        "k_vecs": k_vecs.to(device=device, dtype=dtype),
        "alpha": alpha,
        "volume": volume,
        "k_coulomb": k_coulomb,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    energy, forces, potentials = _core(
        inputs["pos"],
        inputs["charges"],
        inputs["k_vecs"],
        float(inputs.get("alpha", 0.3)),
        float(inputs.get("volume", 1000.0)),
        float(inputs.get("k_coulomb", 1.0)),
        compute_dtype,
    )
    return {"energy": energy, "forces": forces, "potentials": potentials}


def self_test() -> None:
    cfg = {"N": 20, "Nk": 92, "alpha": 0.4, "box_len": 8.0, "k_coulomb": 1.25, "seed": 55}
    inp = get_inputs(cfg, device="cpu", dtype=torch.float64)
    pos = inp["pos"].clone().requires_grad_(True)
    charges = inp["charges"].clone().requires_grad_(True)
    k_vecs = inp["k_vecs"]

    energy, forces, potentials = ewald_reciprocal_sum_oracle(
        pos, charges, k_vecs, alpha=inp["alpha"], volume=inp["volume"], k_coulomb=inp["k_coulomb"]
    )

    # 1. Exact 1:1 match against torch-pme EwaldCalculator._compute_kspace einsum core
    smearing = 1.0 / (math.sqrt(2.0) * inp["alpha"])
    knorm_sq = torch.sum(k_vecs ** 2, dim=-1)
    G = torch.where(
        knorm_sq == 0,
        torch.zeros_like(knorm_sq),
        4.0 * math.pi * inp["k_coulomb"] * torch.exp(-0.5 * (smearing ** 2) * knorm_sq) / knorm_sq,
    )
    trig = k_vecs @ pos.detach().T
    sc = torch.stack([torch.cos(trig), torch.sin(trig)], dim=0)
    sc_summed_G = torch.einsum("fki,ic,k->fkc", sc, charges.detach().unsqueeze(-1), G)
    pot_ref = (torch.einsum("fkc,fki->ic", sc_summed_G, sc) / inp["volume"]).squeeze(-1)
    e_ref = (charges.detach() * (pot_ref / 2.0)).sum()
    assert (potentials.detach() - pot_ref).abs().max().item() < 1e-13
    assert abs(energy.item() - e_ref.item()) < 1e-13

    # 2. Newton's 3rd Law: sum(forces) == 0 identically
    net_f = forces.sum(dim=0).abs().max().item()
    assert net_f < 1e-12, f"Newton's 3rd law violated: net_f={net_f}"

    # 3. Analytical forces == -grad_pos(E) and potentials == grad_charges(E) via autograd
    grad_pos, grad_q = torch.autograd.grad(energy.sum(), (pos, charges))
    assert (forces + grad_pos).abs().max().item() < 1e-12, "Autograd force mismatch"
    assert (potentials - grad_q).abs().max().item() < 1e-12, "Autograd potential mismatch"

    # 4. Euler homogeneous relation: E = 0.5 * sum(q_j * phi_j)
    euler_err = abs(energy.item() - 0.5 * (charges.detach() * potentials.detach()).sum().item())
    assert euler_err < 1e-12, f"Euler relation failed: err={euler_err}"

    # 5. Central finite differences of energy w.r.t. pos
    eps_fd = 1e-6
    pos_base = inp["pos"].detach().clone()
    fd_forces = torch.zeros_like(pos_base)
    for i in range(pos_base.shape[0]):
        for d in range(3):
            p_p = pos_base.clone()
            p_m = pos_base.clone()
            p_p[i, d] += eps_fd
            p_m[i, d] -= eps_fd
            e_p, _, _ = ewald_reciprocal_sum_oracle(
                p_p, inp["charges"], k_vecs, alpha=inp["alpha"], volume=inp["volume"], k_coulomb=inp["k_coulomb"]
            )
            e_m, _, _ = ewald_reciprocal_sum_oracle(
                p_m, inp["charges"], k_vecs, alpha=inp["alpha"], volume=inp["volume"], k_coulomb=inp["k_coulomb"]
            )
            fd_forces[i, d] = -(e_p.item() - e_m.item()) / (2.0 * eps_fd)
    fd_err = (forces.detach() - fd_forces).abs().max().item()
    assert fd_err < 1e-8, f"Finite-diff force mismatch: err={fd_err}"

    # 6. Translational invariance
    shift = torch.tensor([1.73, -2.41, 0.89], dtype=torch.float64)
    e_s, f_s, phi_s = ewald_reciprocal_sum_oracle(
        pos_base + shift, inp["charges"], k_vecs, alpha=inp["alpha"], volume=inp["volume"], k_coulomb=inp["k_coulomb"]
    )
    assert (e_s - energy.detach()).abs().max().item() < 1e-12
    assert (f_s - forces.detach()).abs().max().item() < 1e-12
    assert (phi_s - potentials.detach()).abs().max().item() < 1e-12

    # 7. Gradcheck
    inp_gc = get_inputs({"N": 5, "Nk": 14, "alpha": 0.4, "box_len": 6.0, "seed": 9}, dtype=torch.float64)
    p_gc = inp_gc["pos"].clone().requires_grad_(True)
    q_gc = inp_gc["charges"].clone().requires_grad_(True)
    k_gc = inp_gc["k_vecs"].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda p, q, k: ewald_reciprocal_sum_oracle(
            p, q, k, alpha=inp_gc["alpha"], volume=inp_gc["volume"], k_coulomb=inp_gc["k_coulomb"]
        ),
        (p_gc, q_gc, k_gc),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M5-L3-04 ewald_reciprocal_sum self_test")


if __name__ == "__main__":
    self_test()
