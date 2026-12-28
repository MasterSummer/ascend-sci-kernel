"""Golden reference for M5-L2-02: dft_d3_bj_dispersion_correction.

Source-grounded v1.1 golden extracted directly from `dftd3/tad-dftd3`:
  `src/tad_dftd3/damping/rational.py` (`rational_damping`)
  `src/tad_dftd3/disp.py` (`_dispersion2`)
  commit d74ed3541fa07173cf1d607a11c33f8c1771e056.

Computes pairwise Becke-Johnson rational-damped DFT-D3(BJ) atom-resolved
dispersion energies and exact singularity-free analytical conservative forces:
  qq = c8 / c6,  r0 = sqrt(qq),  R_bj = a1 * r0 + a2
  t_n(r) = f_damp(r, n) / r^n = 1 / (r^n + R_bj^n)    for n in {6, 8}
  atom_energy_i = -0.5 * sum_{j != i, r_ij <= cutoff} (s6 * c6_ij * t6 + s8 * c8_ij * t8)
  forces_i = -grad_{r_i} sum_k atom_energy_k

Pure PyTorch + stdlib only, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`dft_d3_bj_dispersion_correction` /
`dft_d3_bj_dispersion_correction_oracle`) and ASK standalone runner.
"""

from __future__ import annotations

import math
from typing import Any

import torch


def _core(
    pos: torch.Tensor,
    c6: torch.Tensor,
    c8: torch.Tensor,
    s6: float,
    s8: float,
    a1: float,
    a2: float,
    cutoff: float,
    compute_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_dtype = pos.dtype
    if compute_dtype is not None:
        pos = pos.to(compute_dtype)
        c6 = c6.to(compute_dtype)
        c8 = c8.to(compute_dtype)

    B, N, _ = pos.shape
    device = pos.device
    dt = pos.dtype

    if B == 0 or N == 0:
        return (
            torch.zeros((B, N), device=device, dtype=out_dtype).contiguous(),
            torch.zeros((B, N, 3), device=device, dtype=out_dtype).contiguous(),
        )

    # Pairwise displacement vectors diff[b, i, j, :] = r_i - r_j
    diff = pos.unsqueeze(-2) - pos.unsqueeze(-3)  # [B, N, N, 3]
    r2 = (diff * diff).sum(dim=-1)  # [B, N, N]

    eye = torch.eye(N, device=device, dtype=torch.bool).unsqueeze(0)  # [1, N, N]
    valid_pair = (~eye) & (c6 > 0.0)

    # Guard diagonal before sqrt so autograd never encounters 1 / sqrt(0)
    r = torch.sqrt(torch.where(valid_pair, r2, torch.ones_like(r2)))
    keep = valid_pair & (r <= float(cutoff))

    safe_c6 = torch.where(keep, c6, torch.ones_like(c6))
    qq = torch.where(keep, (c8 / safe_c6).clamp_min(0.0), torch.ones_like(c6))

    # Exact tad_dftd3/damping/rational.py: rational_damping(order, distances, qq, param)
    # t_n = f_damp(r, n) / r^n = 1.0 / (r^n + (a1 * sqrt(qq) + a2)^n)
    rbj = float(a1) * torch.sqrt(qq) + float(a2)
    zero = torch.zeros((), device=device, dtype=dt)
    t6 = torch.where(keep, 1.0 / (r.pow(6) + rbj.pow(6)), zero)
    t8 = torch.where(keep, 1.0 / (r.pow(8) + rbj.pow(8)), zero)

    # Exact tad_dftd3/disp.py: _dispersion2
    e6 = -0.5 * torch.sum(c6 * t6, dim=-1)  # [B, N]
    e8 = -0.5 * torch.sum(c8 * t8, dim=-1)  # [B, N]
    atom_energy = float(s6) * e6 + float(s8) * e8  # [B, N]

    # Exact analytical conservative forces F_i = -dE_tot / dr_i:
    # dt_n/dr = -n * r^(n-1) * t_n^2  =>  (1/r) * dt_n/dr = -n * r^(n-2) * t_n^2
    # Symmetrizing w ensures exact -grad_pos(sum(atom_energy)) even for asymmetric inputs.
    w = torch.where(
        keep,
        6.0 * float(s6) * c6 * r.pow(4) * (t6 * t6)
        + 8.0 * float(s8) * c8 * r.pow(6) * (t8 * t8),
        zero,
    )
    w_sym = 0.5 * (w + w.transpose(-1, -2))
    forces = -torch.sum(w_sym.unsqueeze(-1) * diff, dim=-2)  # [B, N, 3]

    return (
        atom_energy.to(out_dtype).contiguous(),
        forces.to(out_dtype).contiguous(),
    )


def dft_d3_bj_dispersion_correction(
    pos: torch.Tensor,
    c6: torch.Tensor,
    c8: torch.Tensor,
    s6: float = 1.0,
    s8: float = 0.78981345,
    a1: float = 0.49484001,
    a2: float = 5.73083694,
    cutoff: float = 60.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Plain CANN-Bench golden."""
    return _core(pos, c6, c8, s6, s8, a1, a2, cutoff, None)


def dft_d3_bj_dispersion_correction_oracle(
    pos: torch.Tensor,
    c6: torch.Tensor,
    c8: torch.Tensor,
    s6: float = 1.0,
    s8: float = 0.78981345,
    a1: float = 0.49484001,
    a2: float = 5.73083694,
    cutoff: float = 60.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(pos, c6, c8, s6, s8, a1, a2, cutoff, None)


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
    s6 = float(case_cfg.get("s6", 1.0))
    s8 = float(case_cfg.get("s8", 0.78981345))
    a1 = float(case_cfg.get("a1", 0.49484001))
    a2 = float(case_cfg.get("a2", 5.73083694))
    cutoff = float(case_cfg.get("cutoff", 60.0))
    box_len = float(case_cfg.get("box_len", 15.0))
    vr = case_cfg.get("value_range", [2.0, 50.0])
    lo, hi = float(vr[0]), float(vr[1])

    # Atomic coordinates in Bohr
    pos = (torch.rand((B, N, 3), generator=g, dtype=torch.float64) - 0.5) * box_len

    # Realistic symmetric atomic C6 (Hartree * Bohr^6) and r4r2 expectation values
    c6_atom = torch.rand((B, N), generator=g, dtype=torch.float64) * (hi - lo) + lo
    c6 = torch.sqrt(c6_atom.unsqueeze(-1) * c6_atom.unsqueeze(-2))
    r4r2_atom = torch.rand((B, N), generator=g, dtype=torch.float64) * 5.0 + 2.0
    qq = 3.0 * r4r2_atom.unsqueeze(-1) * r4r2_atom.unsqueeze(-2)
    c8 = c6 * qq

    return {
        "pos": pos.to(device=device, dtype=dtype),
        "c6": c6.to(device=device, dtype=dtype),
        "c8": c8.to(device=device, dtype=dtype),
        "s6": s6,
        "s8": s8,
        "a1": a1,
        "a2": a2,
        "cutoff": cutoff,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    atom_energy, forces = _core(
        inputs["pos"],
        inputs["c6"],
        inputs["c8"],
        float(inputs.get("s6", 1.0)),
        float(inputs.get("s8", 0.78981345)),
        float(inputs.get("a1", 0.49484001)),
        float(inputs.get("a2", 5.73083694)),
        float(inputs.get("cutoff", 60.0)),
        compute_dtype,
    )
    return {"atom_energy": atom_energy, "forces": forces}


def self_test() -> None:
    cfg = {
        "B": 2,
        "N": 12,
        "s6": 1.0,
        "s8": 0.78981345,
        "a1": 0.49484001,
        "a2": 5.73083694,
        "cutoff": 60.0,
        "box_len": 12.0,
        "seed": 42,
    }
    inp = get_inputs(cfg, device="cpu", dtype=torch.float64)
    pos = inp["pos"].clone().requires_grad_(True)
    c6 = inp["c6"]
    c8 = inp["c8"]

    atom_e, forces = dft_d3_bj_dispersion_correction_oracle(
        pos, c6, c8,
        s6=inp["s6"], s8=inp["s8"], a1=inp["a1"], a2=inp["a2"], cutoff=inp["cutoff"],
    )

    # 1. Exact 1:1 match against tad-dftd3 rational.py + disp.py (_dispersion2)
    def upstream_rational_damping(order: int, distances: torch.Tensor, qq: torch.Tensor, a1: float, a2: float) -> torch.Tensor:
        return 1.0 / (distances.pow(order) + (a1 * torch.sqrt(qq) + a2).pow(order))

    N = pos.shape[1]
    mask = ~torch.eye(N, dtype=torch.bool).unsqueeze(0).expand(pos.shape[0], -1, -1)
    # Use cdist as in tad_dftd3/_molecular_distances
    dist = torch.where(
        mask,
        torch.cdist(pos, pos, p=2),
        torch.tensor(torch.finfo(pos.dtype).eps, dtype=pos.dtype),
    )
    keep = mask & (dist <= inp["cutoff"])
    qq_ref = c8 / c6
    zero = torch.tensor(0.0, dtype=pos.dtype)
    t6_ref = torch.where(keep, upstream_rational_damping(6, dist, qq_ref, inp["a1"], inp["a2"]), zero)
    t8_ref = torch.where(keep, upstream_rational_damping(8, dist, qq_ref, inp["a1"], inp["a2"]), zero)
    e6_ref = -0.5 * torch.sum(c6 * t6_ref, dim=-1)
    e8_ref = -0.5 * torch.sum(c8 * t8_ref, dim=-1)
    e_ref = inp["s6"] * e6_ref + inp["s8"] * e8_ref
    (grad_pos_ref,) = torch.autograd.grad(e_ref.sum(), (pos,))
    forces_ref = -grad_pos_ref

    err_e = (atom_e.detach() - e_ref.detach()).abs().max().item()
    err_f = (forces.detach() - forces_ref.detach()).abs().max().item()
    assert err_e < 1e-13, f"Upstream energy mismatch: {err_e}"
    assert err_f < 1e-13, f"Upstream force mismatch: {err_f}"

    # 2. Newton's 3rd law: sum_i F_i == 0
    net_f = forces.detach().sum(dim=1).abs().max().item()
    assert net_f < 1e-13, f"Newton's 3rd law violated: {net_f}"

    # 3. Rigid translation & rotation invariance/equivariance
    shift = torch.tensor([[[3.1, -1.7, 2.5]]], dtype=torch.float64)
    e_s, f_s = dft_d3_bj_dispersion_correction_oracle(
        pos.detach() + shift, c6, c8,
        s6=inp["s6"], s8=inp["s8"], a1=inp["a1"], a2=inp["a2"], cutoff=inp["cutoff"],
    )
    assert (e_s - atom_e.detach()).abs().max().item() < 1e-13
    assert (f_s - forces.detach()).abs().max().item() < 1e-13

    # Random SO(3) rotation via QR
    g = torch.Generator(device="cpu").manual_seed(7)
    q, _ = torch.linalg.qr(torch.randn((3, 3), generator=g, dtype=torch.float64))
    if torch.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    e_r, f_r = dft_d3_bj_dispersion_correction_oracle(
        pos.detach() @ q, c6, c8,
        s6=inp["s6"], s8=inp["s8"], a1=inp["a1"], a2=inp["a2"], cutoff=inp["cutoff"],
    )
    assert (e_r - atom_e.detach()).abs().max().item() < 1e-13
    assert (f_r - forces.detach() @ q).abs().max().item() < 1e-13

    # 4. Gradcheck (including 2nd-order through analytical forces)
    inp_gc = get_inputs({"B": 1, "N": 5, "box_len": 8.0, "seed": 11}, dtype=torch.float64)
    p_gc = inp_gc["pos"].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda p: dft_d3_bj_dispersion_correction_oracle(
            p, inp_gc["c6"], inp_gc["c8"],
            s6=inp_gc["s6"], s8=inp_gc["s8"], a1=inp_gc["a1"], a2=inp_gc["a2"], cutoff=inp_gc["cutoff"],
        ),
        (p_gc,),
        eps=1e-6,
        atol=1e-6,
    )
    print(f"[PASS] M5-L2-02 dft_d3_bj_dispersion_correction self_test (err_e={err_e:.3e}, err_f={err_f:.3e})")


if __name__ == "__main__":
    self_test()
