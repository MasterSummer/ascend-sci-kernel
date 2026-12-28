"""Golden reference for M3-L3-03: ani_aev_radial_angular_symmetry.

Source-grounded v1.1 golden extracted directly from `aiqm/torchani`:
  `torchani/aev/_computer.py` (`AEVComputer._pyaev_compute_from_neighbors`,
    `_collect_radial`, `_collect_angular`, `_calculate_triu_index`)
  `torchani/aev/_terms.py` (`ANIRadial`, `ANIAngular`, `_BaseRadial`, `_BaseAngular`)
  commit eaea59d00271346e81e06dd23d2c4dc64f0d1e41.

Implements exact Behler-Parrinello / ANI modified radial + 3-body angular AEV symmetry
functions with cosine cutoff, NeuroChem 0.25 radial scaling, 0.95 acos angle clamp,
and upper-triangular species-pair channel aggregation.

Pure PyTorch + stdlib only, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`ani_aev_radial_angular_symmetry` /
`ani_aev_radial_angular_symmetry_oracle`) and ASK standalone runner
(`get_inputs` / `golden_forward` / `self_test`).
"""

from __future__ import annotations

import math
from typing import Any

import torch


def _calculate_triu_index(num_species: int, device: torch.device) -> torch.Tensor:
    s1, s2 = torch.triu_indices(num_species, num_species, device=device)
    pair_index = torch.arange(s1.shape[0], dtype=torch.long, device=device)
    ret = torch.zeros((num_species, num_species), dtype=torch.long, device=device)
    ret[s1, s2] = pair_index
    ret[s2, s1] = pair_index
    return ret


def _cosine_cutoff(distances: torch.Tensor, cutoff: float) -> torch.Tensor:
    return 0.5 * (torch.cos(math.pi * distances / cutoff) + 1.0)


def _core(
    coords: torch.Tensor,
    species: torch.Tensor,
    radial_shifts: torch.Tensor,
    angular_shifts: torch.Tensor,
    angular_sections: torch.Tensor,
    num_species: int,
    radial_cutoff: float,
    angular_cutoff: float,
    radial_eta: float,
    angular_eta: float,
    angular_zeta: float,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    if coords.ndim != 3 or coords.shape[-1] != 3:
        raise ValueError(f"coords must have shape [B, A, 3], got {tuple(coords.shape)}")
    if species.ndim != 2 or species.shape != coords.shape[:2]:
        raise ValueError(f"species shape {tuple(species.shape)} != coords[:2] {tuple(coords.shape[:2])}")
    if angular_cutoff > radial_cutoff:
        raise ValueError(f"angular_cutoff ({angular_cutoff}) > radial_cutoff ({radial_cutoff})")
    if num_species <= 0:
        raise ValueError(f"num_species must be positive, got {num_species}")

    out_dtype = coords.dtype
    work_dtype = (
        compute_dtype
        if compute_dtype is not None
        else (torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype)
    )
    device = coords.device

    c = coords.to(work_dtype)
    sp = species.to(torch.long)
    r_shifts = radial_shifts.to(work_dtype).reshape(-1)
    a_shifts = angular_shifts.to(work_dtype).reshape(-1)
    a_sections = angular_sections.to(work_dtype).reshape(-1)

    B, A, _ = c.shape
    num_rad = int(r_shifts.shape[0])
    num_ang_r = int(a_shifts.shape[0])
    num_ang_t = int(a_sections.shape[0])
    num_ang = num_ang_r * num_ang_t
    num_species_pairs = num_species * (num_species + 1) // 2

    radial_len = num_species * num_rad
    angular_len = num_species_pairs * num_ang

    radial_aev = torch.zeros((B * A * num_species, num_rad), dtype=work_dtype, device=device)
    angular_aev = torch.zeros((B * A * num_species_pairs, num_ang), dtype=work_dtype, device=device)

    if A < 2 or B == 0:
        out = torch.cat(
            [
                radial_aev.reshape(B, A, radial_len),
                angular_aev.reshape(B, A, angular_len),
            ],
            dim=-1,
        )
        return out.to(out_dtype).contiguous()

    c_flat = c.reshape(B * A, 3)
    sp_flat = sp.reshape(B * A)

    # Half neighborlist: all unique atom pairs (i < j) within each molecule
    tri_i, tri_j = torch.triu_indices(A, A, offset=1, device=device)
    valid_sp = (sp[:, tri_i] >= 0) & (sp[:, tri_j] >= 0)
    with torch.no_grad():
        diff_all = c[:, tri_j] - c[:, tri_i]
        dist2_all = (diff_all * diff_all).sum(dim=-1)
        mask_r = valid_sp & (dist2_all < (radial_cutoff * radial_cutoff))
        b_r, p_r = torch.nonzero(mask_r, as_tuple=True)

    if b_r.numel() > 0:
        idx_i = b_r * A + tri_i[p_r]
        idx_j = b_r * A + tri_j[p_r]
        vec_r = c_flat[idx_j] - c_flat[idx_i]
        dist_r = torch.linalg.norm(vec_r, dim=-1)

        # Exact ANIRadial.compute + _BaseRadial.forward (with NeuroChem 0.25 factor)
        fc_r = _cosine_cutoff(dist_r, radial_cutoff)
        rad_terms = (
            0.25
            * torch.exp(-radial_eta * (dist_r.unsqueeze(1) - r_shifts.unsqueeze(0)) ** 2)
            * fc_r.unsqueeze(1)
        )

        # Exact AEVComputer._collect_radial
        sp_i = sp_flat[idx_i]
        sp_j = sp_flat[idx_j]
        radial_aev.index_add_(0, idx_i * num_species + sp_j, rad_terms)
        radial_aev.index_add_(0, idx_j * num_species + sp_i, rad_terms)

        # Discard neighbors outside angular cutoff
        mask_a = dist_r < angular_cutoff
        if mask_a.any():
            idx_ia = idx_i[mask_a]
            idx_ja = idx_j[mask_a]
            vec_a = vec_r[mask_a]
            dist_a = dist_r[mask_a]

            # Build directed neighbor edges centered on each atom: vec points center -> side
            central_dir = torch.cat([idx_ia, idx_ja], dim=0)
            side_dir = torch.cat([idx_ja, idx_ia], dim=0)
            vec_dir = torch.cat([vec_a, -vec_a], dim=0)
            dist_dir = torch.cat([dist_a, dist_a], dim=0)

            # Group directed edges by central atom
            order = torch.argsort(central_dir, stable=True)
            central_sorted = central_dir[order]
            side_sorted = side_dir[order]
            vec_sorted = vec_dir[order]
            dist_sorted = dist_dir[order]

            uniq_c, counts = torch.unique_consecutive(central_sorted, return_counts=True)
            active_mask = counts >= 2
            if active_mask.any():
                # Offsets of every unique central atom in sorted directed-edge array
                ends = torch.cumsum(counts, dim=0)
                starts = ends - counts

                active_c = uniq_c[active_mask]
                active_counts = counts[active_mask]
                active_starts = starts[active_mask]
                n_active = int(active_c.shape[0])
                max_deg = int(active_counts.max().item())

                # Enumerate all unordered neighbor pairs (u < v) per active central atom
                u_idx, v_idx = torch.triu_indices(max_deg, max_deg, offset=1, device=device)
                # valid[k, p] iff v_idx[p] < active_counts[k]
                valid_tri = v_idx.unsqueeze(0) < active_counts.unsqueeze(1)
                k_tri, p_tri = torch.nonzero(valid_tri, as_tuple=True)

                e1 = active_starts[k_tri] + u_idx[p_tri]
                e2 = active_starts[k_tri] + v_idx[p_tri]
                c_tri = active_c[k_tri]

                d1 = dist_sorted[e1]
                d2 = dist_sorted[e2]
                v1 = vec_sorted[e1]
                v2 = vec_sorted[e2]
                s1 = sp_flat[side_sorted[e1]]
                s2 = sp_flat[side_sorted[e2]]

                # Exact _BaseAngular.forward + ANIAngular.compute_cos_angles + compute_radial
                fc1 = _cosine_cutoff(d1, angular_cutoff)
                fc2 = _cosine_cutoff(d2, angular_cutoff)
                cos_angles = (v1 * v2).sum(dim=-1, keepdim=True) / torch.clamp(
                    (d1 * d2).unsqueeze(-1), min=1e-10
                )
                # TorchANI 0.95 scaling prevents NaNs outside [-1, 1]
                angles = torch.acos(0.95 * cos_angles)
                angle_deviations = angles - a_sections.view(1, -1)
                ang_part = 2.0 * ((1.0 + torch.cos(angle_deviations)) / 2.0) ** angular_zeta

                mean_dists = (d1 + d2).unsqueeze(-1) / 2.0
                rad_part = torch.exp(-angular_eta * (mean_dists - a_shifts.view(1, -1)) ** 2)

                ang_terms = (rad_part.unsqueeze(2) * ang_part.unsqueeze(1)).reshape(-1, num_ang)
                ang_terms = ang_terms * (fc1 * fc2).unsqueeze(-1)

                # Exact AEVComputer._collect_angular
                triu_index = _calculate_triu_index(num_species, device)
                ang_index = c_tri * num_species_pairs + triu_index[s1, s2]
                angular_aev.index_add_(0, ang_index, ang_terms)

    out = torch.cat(
        [
            radial_aev.reshape(B, A, radial_len),
            angular_aev.reshape(B, A, angular_len),
        ],
        dim=-1,
    )
    return out.to(out_dtype).contiguous()


def ani_aev_radial_angular_symmetry(
    coords: torch.Tensor,
    species: torch.Tensor,
    radial_shifts: torch.Tensor,
    angular_shifts: torch.Tensor,
    angular_sections: torch.Tensor,
    num_species: int = 4,
    radial_cutoff: float = 5.2,
    angular_cutoff: float = 3.5,
    radial_eta: float = 16.0,
    angular_eta: float = 8.0,
    angular_zeta: float = 32.0,
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(
        coords,
        species,
        radial_shifts,
        angular_shifts,
        angular_sections,
        num_species,
        radial_cutoff,
        angular_cutoff,
        radial_eta,
        angular_eta,
        angular_zeta,
        None,
    )


def ani_aev_radial_angular_symmetry_oracle(
    coords: torch.Tensor,
    species: torch.Tensor,
    radial_shifts: torch.Tensor,
    angular_shifts: torch.Tensor,
    angular_sections: torch.Tensor,
    num_species: int = 4,
    radial_cutoff: float = 5.2,
    angular_cutoff: float = 3.5,
    radial_eta: float = 16.0,
    angular_eta: float = 8.0,
    angular_zeta: float = 32.0,
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(
        coords,
        species,
        radial_shifts,
        angular_shifts,
        angular_sections,
        num_species,
        radial_cutoff,
        angular_cutoff,
        radial_eta,
        angular_eta,
        angular_zeta,
        None,
    )


def _torchani_linspace(start: float, stop: float, num: int) -> torch.Tensor:
    # Matches torchani.utils.linspace: endpoint excluded (start + i*(stop-start)/num)
    step = (stop - start) / float(num)
    return torch.arange(num, dtype=torch.float64) * step + start


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))

    B = int(case_cfg["B"])
    A = int(case_cfg["A"])
    num_species = int(case_cfg.get("num_species", 4))
    M_r = int(case_cfg.get("M_r", 16))
    M_a = int(case_cfg.get("M_a", 4))
    M_t = int(case_cfg.get("M_t", 8))
    radial_cutoff = float(case_cfg.get("radial_cutoff", 5.2))
    angular_cutoff = float(case_cfg.get("angular_cutoff", 3.5))
    radial_eta = float(case_cfg.get("radial_eta", 16.0))
    angular_eta = float(case_cfg.get("angular_eta", 8.0))
    angular_zeta = float(case_cfg.get("angular_zeta", 32.0))

    vr = case_cfg.get("value_range", [-3.0, 3.0])
    lo, hi = float(vr[0]), float(vr[1])
    span = hi - lo

    if span == 0.0:
        coords = torch.full((B, A, 3), lo, dtype=torch.float64)
    else:
        # Place atoms on a jittered 3D molecular lattice with realistic ~1.5-2.0 A bond spacing
        side = max(1, math.ceil(A ** (1.0 / 3.0)))
        idx = torch.arange(A, dtype=torch.long)
        gx = (idx % side).to(torch.float64)
        gy = ((idx // side) % side).to(torch.float64)
        gz = (idx // (side * side)).to(torch.float64)
        base = torch.stack([gx, gy, gz], dim=-1)  # [A, 3]
        base = base - base.mean(dim=0, keepdim=True)
        # Scale lattice spacing from value_range span while preserving safe non-overlapping density
        spacing = max(1.15, min(2.6, span / max(float(side), 1.5)))
        jitter = (torch.rand((B, A, 3), generator=g, dtype=torch.float64) - 0.5) * (0.45 * spacing)
        center_shift = 0.5 * (lo + hi)
        coords = base.unsqueeze(0) * spacing + jitter + center_shift

    species = torch.randint(0, num_species, (B, A), generator=g, dtype=torch.int64)

    r_start = min(0.9, 0.25 * radial_cutoff)
    a_start = min(0.9, 0.25 * angular_cutoff)
    radial_shifts = _torchani_linspace(r_start, radial_cutoff, M_r)
    angular_shifts = _torchani_linspace(a_start, angular_cutoff, M_a)
    angle_start = math.pi / float(M_t) / 2.0
    angular_sections = _torchani_linspace(angle_start, math.pi + angle_start, M_t)

    return {
        "coords": coords.to(device=device, dtype=dtype),
        "species": species.to(device=device, dtype=torch.int64),
        "radial_shifts": radial_shifts.to(device=device, dtype=dtype),
        "angular_shifts": angular_shifts.to(device=device, dtype=dtype),
        "angular_sections": angular_sections.to(device=device, dtype=dtype),
        "num_species": num_species,
        "radial_cutoff": radial_cutoff,
        "angular_cutoff": angular_cutoff,
        "radial_eta": radial_eta,
        "angular_eta": angular_eta,
        "angular_zeta": angular_zeta,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(
        inputs["coords"],
        inputs["species"],
        inputs["radial_shifts"],
        inputs["angular_shifts"],
        inputs["angular_sections"],
        int(inputs.get("num_species", 4)),
        float(inputs.get("radial_cutoff", 5.2)),
        float(inputs.get("angular_cutoff", 3.5)),
        float(inputs.get("radial_eta", 16.0)),
        float(inputs.get("angular_eta", 8.0)),
        float(inputs.get("angular_zeta", 32.0)),
        compute_dtype,
    )
    return {"aev": out}


def _naive_reference_aev(
    coords: torch.Tensor,
    species: torch.Tensor,
    radial_shifts: torch.Tensor,
    angular_shifts: torch.Tensor,
    angular_sections: torch.Tensor,
    num_species: int,
    radial_cutoff: float,
    angular_cutoff: float,
    radial_eta: float,
    angular_eta: float,
    angular_zeta: float,
) -> torch.Tensor:
    B, A, _ = coords.shape
    M_r = radial_shifts.shape[0]
    M_a = angular_shifts.shape[0]
    M_t = angular_sections.shape[0]
    S_pairs = num_species * (num_species + 1) // 2
    triu = _calculate_triu_index(num_species, coords.device)
    rad = torch.zeros((B, A, num_species, M_r), dtype=torch.float64)
    ang = torch.zeros((B, A, S_pairs, M_a, M_t), dtype=torch.float64)

    for b in range(B):
        for i in range(A):
            si = int(species[b, i].item())
            if si < 0:
                continue
            nbrs_a = []
            for j in range(A):
                if j == i:
                    continue
                sj = int(species[b, j].item())
                if sj < 0:
                    continue
                vec = coords[b, j] - coords[b, i]
                d = torch.linalg.norm(vec)
                if d.item() < radial_cutoff:
                    fc = 0.5 * (torch.cos(math.pi * d / radial_cutoff) + 1.0)
                    rad[b, i, sj] += 0.25 * torch.exp(-radial_eta * (d - radial_shifts) ** 2) * fc
                if d.item() < angular_cutoff:
                    nbrs_a.append((j, sj, vec, d))
            for u in range(len(nbrs_a)):
                _, s1, v1, d1 = nbrs_a[u]
                fc1 = 0.5 * (torch.cos(math.pi * d1 / angular_cutoff) + 1.0)
                for v in range(u + 1, len(nbrs_a)):
                    _, s2, v2, d2 = nbrs_a[v]
                    fc2 = 0.5 * (torch.cos(math.pi * d2 / angular_cutoff) + 1.0)
                    cos_t = (v1 * v2).sum() / torch.clamp(d1 * d2, min=1e-10)
                    theta = torch.acos(0.95 * cos_t)
                    ang_part = 2.0 * ((1.0 + torch.cos(theta - angular_sections)) / 2.0) ** angular_zeta
                    rad_part = torch.exp(-angular_eta * (0.5 * (d1 + d2) - angular_shifts) ** 2)
                    p_idx = int(triu[s1, s2].item())
                    ang[b, i, p_idx] += rad_part.unsqueeze(1) * ang_part.unsqueeze(0) * (fc1 * fc2)

    return torch.cat([rad.reshape(B, A, -1), ang.reshape(B, A, -1)], dim=-1)


def self_test() -> None:
    inp = get_inputs(
        {
            "B": 2,
            "A": 9,
            "num_species": 4,
            "M_r": 8,
            "M_a": 4,
            "M_t": 4,
            "radial_cutoff": 5.2,
            "angular_cutoff": 3.5,
            "radial_eta": 16.0,
            "angular_eta": 8.0,
            "angular_zeta": 32.0,
            "seed": 17,
        },
        dtype=torch.float64,
    )
    aev = ani_aev_radial_angular_symmetry_oracle(
        inp["coords"],
        inp["species"],
        inp["radial_shifts"],
        inp["angular_shifts"],
        inp["angular_sections"],
        num_species=inp["num_species"],
        radial_cutoff=inp["radial_cutoff"],
        angular_cutoff=inp["angular_cutoff"],
        radial_eta=inp["radial_eta"],
        angular_eta=inp["angular_eta"],
        angular_zeta=inp["angular_zeta"],
    )

    # 1. Exact 1:1 match against naive O(A^3) TorchANI equation reference
    ref = _naive_reference_aev(
        inp["coords"],
        inp["species"],
        inp["radial_shifts"],
        inp["angular_shifts"],
        inp["angular_sections"],
        inp["num_species"],
        inp["radial_cutoff"],
        inp["angular_cutoff"],
        inp["radial_eta"],
        inp["angular_eta"],
        inp["angular_zeta"],
    )
    err_ref = (aev - ref).abs().max().item()
    assert err_ref < 1e-13, f"Naive TorchANI reference mismatch: {err_ref}"

    # 2. Strict E(3) invariance (improper rotation det(Q)=-1 + translation)
    g = torch.Generator().manual_seed(123)
    Q, _ = torch.linalg.qr(torch.randn(3, 3, generator=g, dtype=torch.float64))
    if torch.det(Q) > 0:
        Q[:, 0] = -Q[:, 0]  # reflection + rotation in O(3)
    shift = torch.tensor([12.3, -4.5, 7.8], dtype=torch.float64)
    coords_e3 = inp["coords"] @ Q.T + shift
    aev_e3 = ani_aev_radial_angular_symmetry_oracle(
        coords_e3,
        inp["species"],
        inp["radial_shifts"],
        inp["angular_shifts"],
        inp["angular_sections"],
        num_species=inp["num_species"],
        radial_cutoff=inp["radial_cutoff"],
        angular_cutoff=inp["angular_cutoff"],
        radial_eta=inp["radial_eta"],
        angular_eta=inp["angular_eta"],
        angular_zeta=inp["angular_zeta"],
    )
    err_e3 = (aev_e3 - aev).abs().max().item()
    assert err_e3 < 1e-12, f"E(3) invariance failed: {err_e3}"

    # 3. Atom permutation equivariance
    perm = torch.tensor([4, 0, 8, 2, 7, 1, 5, 3, 6], dtype=torch.long)
    aev_perm = ani_aev_radial_angular_symmetry_oracle(
        inp["coords"][:, perm],
        inp["species"][:, perm],
        inp["radial_shifts"],
        inp["angular_shifts"],
        inp["angular_sections"],
        num_species=inp["num_species"],
        radial_cutoff=inp["radial_cutoff"],
        angular_cutoff=inp["angular_cutoff"],
        radial_eta=inp["radial_eta"],
        angular_eta=inp["angular_eta"],
        angular_zeta=inp["angular_zeta"],
    )
    err_perm = (aev_perm - aev[:, perm]).abs().max().item()
    assert err_perm < 1e-13, f"Permutation equivariance failed: {err_perm}"

    # 4. Autograd gradcheck w.r.t. coordinates
    inp_g = get_inputs(
        {"B": 1, "A": 5, "num_species": 3, "M_r": 4, "M_a": 2, "M_t": 3, "seed": 29},
        dtype=torch.float64,
    )
    cg = inp_g["coords"].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda c_: ani_aev_radial_angular_symmetry_oracle(
            c_,
            inp_g["species"],
            inp_g["radial_shifts"],
            inp_g["angular_shifts"],
            inp_g["angular_sections"],
            num_species=inp_g["num_species"],
            radial_cutoff=inp_g["radial_cutoff"],
            angular_cutoff=inp_g["angular_cutoff"],
            radial_eta=inp_g["radial_eta"],
            angular_eta=inp_g["angular_eta"],
            angular_zeta=inp_g["angular_zeta"],
        ),
        (cg,),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M3-L3-03 ani_aev_radial_angular_symmetry self_test")


if __name__ == "__main__":
    self_test()
