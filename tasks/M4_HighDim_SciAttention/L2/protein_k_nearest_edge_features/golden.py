"""Golden reference for M4-L2-01: protein_k_nearest_edge_features.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`protein_k_nearest_edge_features` /
`protein_k_nearest_edge_features_oracle`) and ASK standalone runner
(`get_inputs` / `golden_forward` / `self_test`).
"""

from __future__ import annotations

import math
from typing import Any

import torch


def _safe_norm(v: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.sqrt((v * v).sum(dim=-1, keepdim=True) + eps * eps)


def _core(
    coords: torch.Tensor,
    mask: torch.Tensor,
    rbf_centers: torch.Tensor,
    k: int,
    rbf_sigma: float,
    eps: float,
    compute_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_dtype = coords.dtype
    if compute_dtype is not None:
        acc_dtype = compute_dtype
    elif coords.dtype in (torch.float16, torch.bfloat16):
        acc_dtype = torch.float32
    else:
        acc_dtype = coords.dtype

    coords_c = coords.to(acc_dtype)
    mask_c = mask.to(acc_dtype)
    centers_c = rbf_centers.to(acc_dtype)

    B, N, A4, _ = coords_c.shape
    assert A4 == 4, f"Expected 4 backbone atoms (N, Ca, C, O), got {A4}"
    assert 1 <= k <= N, f"k={k} must satisfy 1 <= k <= N={N}"
    assert rbf_sigma > 0.0, f"rbf_sigma must be positive, got {rbf_sigma}"

    N_atom = coords_c[:, :, 0, :]
    Ca_atom = coords_c[:, :, 1, :]
    C_atom = coords_c[:, :, 2, :]
    O_atom = coords_c[:, :, 3, :]

    # 1. Virtual C_beta reconstruction (ProteinMPNN standard coefficients)
    b_vec = Ca_atom - N_atom
    c_vec = C_atom - Ca_atom
    a_vec = torch.cross(b_vec, c_vec, dim=-1)
    Cb_atom = -0.58273431 * a_vec + 0.56802827 * b_vec - 0.54067466 * c_vec + Ca_atom
    atoms5 = torch.stack((N_atom, Ca_atom, C_atom, O_atom, Cb_atom), dim=2)  # [B, N, 5, 3]

    # 2. Pairwise Ca squared distance & masked k-NN selection
    diff_ca = Ca_atom.unsqueeze(2) - Ca_atom.unsqueeze(1)  # [B, N, N, 3]
    dist_sq = (diff_ca * diff_ca).sum(dim=-1)  # [B, N, N]
    valid_j = (mask_c >= 0.5).unsqueeze(1)  # [B, 1, N]
    masked_val = (1e9 + torch.arange(N, device=coords_c.device, dtype=acc_dtype) * 1024.0).view(1, 1, N)
    dist_masked = torch.where(valid_j, dist_sq, masked_val)  # [B, N, N]
    _, nn_idx = torch.topk(dist_masked, k=k, dim=-1, largest=False, sorted=True)  # [B, N, k]

    # 3. Local residue orthonormal frame R_i = [e1; e2; e3] in SO(3)
    e1 = c_vec / _safe_norm(c_vec, eps)
    v2 = N_atom - Ca_atom
    u2 = v2 - (v2 * e1).sum(dim=-1, keepdim=True) * e1
    e2 = u2 / _safe_norm(u2, eps)
    e3 = torch.cross(e1, e2, dim=-1)
    R = torch.stack((e1, e2, e3), dim=2)  # [B, N, 3, 3]

    # 4. Gather neighbor atoms, frames, and masks
    batch_idx = torch.arange(B, device=coords_c.device).view(B, 1, 1)
    atoms_j = atoms5[batch_idx, nn_idx]  # [B, N, k, 5, 3]
    R_j = R[batch_idx, nn_idx]  # [B, N, k, 3, 3]
    mask_j = mask_c[batch_idx, nn_idx]  # [B, N, k]

    # 5. 25 atom-pair distances -> Gaussian RBF
    atoms_i = atoms5.unsqueeze(2)  # [B, N, 1, 5, 3]
    # [B, N, k, 5, 5, 3]
    pair_diff = atoms_i.unsqueeze(4) - atoms_j.unsqueeze(3)
    pair_dist = torch.sqrt((pair_diff * pair_diff).sum(dim=-1) + eps * eps)  # [B, N, k, 5, 5]
    pair_dist_flat = pair_dist.reshape(B, N, k, 25, 1)
    inv_2sig2 = 1.0 / (2.0 * float(rbf_sigma) * float(rbf_sigma))
    rbf = torch.exp(-((pair_dist_flat - centers_c.view(1, 1, 1, 1, -1)) ** 2) * inv_2sig2)
    rbf_flat = rbf.reshape(B, N, k, -1)  # [B, N, k, 25 * K_rbf]

    # 6. Local-frame unit direction vector o_ij = R_i @ unit(Ca_j - Ca_i)
    ca_j = atoms_j[:, :, :, 1, :]  # [B, N, k, 3]
    ca_delta = ca_j - Ca_atom.unsqueeze(2)  # [B, N, k, 3]
    ca_unit = ca_delta / _safe_norm(ca_delta, eps)  # [B, N, k, 3]
    o_ij = torch.einsum("bnuv,bnkv->bnku", R, ca_unit)  # [B, N, k, 3]

    # 7. Relative frame orientation Q_ij = R_i @ R_j^T
    Q_ij = torch.einsum("bnuw,bnkvw->bnkuv", R, R_j).reshape(B, N, k, 9)

    edge_mask = (mask_c.unsqueeze(-1) * mask_j).unsqueeze(-1)  # [B, N, k, 1]
    edge_feat = torch.cat((rbf_flat, o_ij, Q_ij), dim=-1) * edge_mask

    return edge_feat.to(out_dtype).contiguous(), nn_idx.to(torch.int64).contiguous()


def protein_k_nearest_edge_features(
    coords: torch.Tensor,
    mask: torch.Tensor,
    rbf_centers: torch.Tensor,
    k: int = 30,
    rbf_sigma: float = 1.25,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Plain CANN-Bench golden."""
    return _core(coords, mask, rbf_centers, int(k), float(rbf_sigma), float(eps), None)


def protein_k_nearest_edge_features_oracle(
    coords: torch.Tensor,
    mask: torch.Tensor,
    rbf_centers: torch.Tensor,
    k: int = 30,
    rbf_sigma: float = 1.25,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(coords, mask, rbf_centers, int(k), float(rbf_sigma), float(eps), None)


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
    k = int(case_cfg.get("k", min(30, N)))
    K_rbf = int(case_cfg.get("K_rbf", 16))
    rbf_sigma = float(case_cfg.get("rbf_sigma", 1.25))
    eps = float(case_cfg.get("eps", 1e-6))
    vr = case_cfg.get("value_range", [-20.0, 20.0])
    lo, hi = float(vr[0]), float(vr[1])
    span = hi - lo

    # Build realistic non-degenerate 3D protein backbone coordinates
    if span > 1e-6:
        ca = torch.rand((B, N, 3), generator=g, dtype=torch.float64) * span + lo
        bond_scale = min(1.5, max(0.05, span * 0.1))
    else:
        t = torch.arange(N, dtype=torch.float64)
        rad = 2.3 + 0.08 * t
        ca_single = torch.stack(
            (rad * torch.cos(1.7 * t), rad * torch.sin(1.7 * t), 1.5 * t), dim=-1
        )
        jitter = torch.randn((B, N, 3), generator=g, dtype=torch.float64) * 0.25
        ca = ca_single.unsqueeze(0).expand(B, N, 3) + jitter + lo
        bond_scale = 1.45

    # Local non-collinear bond offsets (N, C, O) with small random perturbation
    noise = torch.randn((B, N, 3, 3), generator=g, dtype=torch.float64) * (0.15 * bond_scale)
    d_N = torch.tensor([-1.0, 0.5, 0.2], dtype=torch.float64) * bond_scale + noise[:, :, 0, :]
    d_C = torch.tensor([1.1, 0.2, -0.3], dtype=torch.float64) * bond_scale + noise[:, :, 1, :]
    d_O = torch.tensor([1.5, -0.9, -0.4], dtype=torch.float64) * bond_scale + noise[:, :, 2, :]
    coords = torch.stack((ca + d_N, ca, ca + d_C, ca + d_O), dim=2)  # [B, N, 4, 3]

    mask_frac = float(case_cfg.get("valid_frac", 0.9))
    mask = torch.ones((B, N), dtype=torch.float64)
    if mask_frac < 1.0 and N > 1:
        n_valid = max(1, int(round(N * mask_frac)))
        mask[:, n_valid:] = 0.0

    rbf_max = max(4.0, min(30.0, abs(span) * 1.2 if span > 1e-6 else 22.0))
    rbf_centers = torch.linspace(2.0, rbf_max, K_rbf, dtype=torch.float64)

    return {
        "coords": coords.to(device=device, dtype=dtype),
        "mask": mask.to(device=device, dtype=dtype),
        "rbf_centers": rbf_centers.to(device=device, dtype=dtype),
        "k": k,
        "rbf_sigma": rbf_sigma,
        "eps": eps,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    edge_feat, nn_idx = _core(
        inputs["coords"],
        inputs["mask"],
        inputs["rbf_centers"],
        int(inputs.get("k", 30)),
        float(inputs.get("rbf_sigma", 1.25)),
        float(inputs.get("eps", 1e-6)),
        compute_dtype,
    )
    return {"edge_feat": edge_feat, "nn_idx": nn_idx}


def _random_so3(g: torch.Generator) -> torch.Tensor:
    A = torch.randn((3, 3), generator=g, dtype=torch.float64)
    Q, R = torch.linalg.qr(A)
    signs = torch.sign(torch.diagonal(R))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    Q = Q * signs.unsqueeze(0)
    if torch.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


def self_test() -> None:
    cfg = {"B": 2, "N": 18, "k": 8, "K_rbf": 6, "rbf_sigma": 1.5, "eps": 1e-6, "seed": 42}
    inp = get_inputs(cfg, device="cpu", dtype=torch.float64)
    feat1, idx1 = protein_k_nearest_edge_features_oracle(
        inp["coords"], inp["mask"], inp["rbf_centers"], inp["k"], inp["rbf_sigma"], inp["eps"]
    )
    assert feat1.shape == (2, 18, 8, 25 * 6 + 12)
    assert idx1.shape == (2, 18, 8) and idx1.dtype == torch.int64

    # 1. Exact SE(3) invariance under random rotation + translation
    g = torch.Generator(device="cpu").manual_seed(999)
    Rg = _random_so3(g)
    tg = torch.randn((3,), generator=g, dtype=torch.float64) * 25.0
    coords_rot = torch.einsum("uv,bncv->bncu", Rg, inp["coords"]) + tg
    feat2, idx2 = protein_k_nearest_edge_features_oracle(
        coords_rot, inp["mask"], inp["rbf_centers"], inp["k"], inp["rbf_sigma"], inp["eps"]
    )
    assert torch.equal(idx1, idx2), "k-NN indices changed under SE(3) transform"
    se3_err = (feat1 - feat2).abs().max().item()
    assert se3_err < 1e-12, f"SE(3) invariance violated: max_err={se3_err}"

    # 2. Masked residue outputs must be strictly zero
    assert feat1[:, -2:, :, :].abs().max().item() == 0.0

    # 3. Relative rotation matrix Q_ij orthogonality for valid edges
    Q_valid = feat1[0, 0, 0, -9:].view(3, 3)
    ortho_err = (Q_valid @ Q_valid.T - torch.eye(3, dtype=torch.float64)).abs().max().item()
    assert ortho_err < 1e-10, f"Relative rotation not orthogonal: err={ortho_err}"
    assert abs(torch.det(Q_valid).item() - 1.0) < 1e-10, "Relative rotation det != +1"

    print("[PASS] M4-L2-01 protein_k_nearest_edge_features self_test")


if __name__ == "__main__":
    self_test()
