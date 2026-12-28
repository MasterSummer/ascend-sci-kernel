"""Golden reference for M4-L2-01: protein_k_nearest_edge_features.

Source-grounded v1.0 extracted from:
  dauparas/ProteinMPNN @ 8907e6671bfbfc92303b5f79c4b5e6ce47cdef57
  protein_mpnn_utils.py :: ProteinFeatures (_dist, _rbf, _get_rbf, forward)

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`protein_k_nearest_edge_features` /
`protein_k_nearest_edge_features_oracle`) and ASK standalone runner
(`get_inputs` / `golden_forward` / `self_test`).
"""

from __future__ import annotations

from typing import Any

import torch


def _rbf(D: torch.Tensor, centers: torch.Tensor, rbf_sigma: float) -> torch.Tensor:
    # ProteinMPNN ProteinFeatures._rbf (line 907): exp(-((D - D_mu) / D_sigma)**2)
    D_mu = centers.view(1, 1, 1, -1)
    D_expand = D.unsqueeze(-1)
    return torch.exp(-(((D_expand - D_mu) / float(rbf_sigma)) ** 2))


def _get_rbf(
    A: torch.Tensor,
    B_atom: torch.Tensor,
    E_idx: torch.Tensor,
    centers: torch.Tensor,
    rbf_sigma: float,
    eps: float,
) -> torch.Tensor:
    # ProteinMPNN ProteinFeatures._get_rbf (lines 910-914)
    D_A_B = torch.sqrt(torch.sum((A[:, :, None, :] - B_atom[:, None, :, :]) ** 2, dim=-1) + float(eps))
    D_A_B_neighbors = torch.gather(D_A_B, 2, E_idx)
    return _rbf(D_A_B_neighbors, centers, rbf_sigma)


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

    X = coords.to(acc_dtype)
    mask_c = mask.to(acc_dtype)
    centers_c = rbf_centers.to(acc_dtype)

    B, N, A4, _ = X.shape
    assert A4 == 4, f"Expected 4 backbone atoms (N, Ca, C, O), got {A4}"
    assert 1 <= k <= N, f"k={k} must satisfy 1 <= k <= N={N}"
    assert rbf_sigma > 0.0, f"rbf_sigma must be positive, got {rbf_sigma}"

    # 1. Virtual C_beta reconstruction (ProteinMPNN ProteinFeatures.forward lines 914-922)
    b = X[:, :, 1, :] - X[:, :, 0, :]
    c = X[:, :, 2, :] - X[:, :, 1, :]
    a = torch.cross(b, c, dim=-1)
    Cb = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + X[:, :, 1, :]
    Ca = X[:, :, 1, :]
    N_atom = X[:, :, 0, :]
    C_atom = X[:, :, 2, :]
    O_atom = X[:, :, 3, :]

    # 2. Pairwise Ca distances & k-NN selection (ProteinMPNN ProteinFeatures._dist lines 892-899)
    mask_2D = mask_c.unsqueeze(1) * mask_c.unsqueeze(2)
    dX = Ca.unsqueeze(1) - Ca.unsqueeze(2)
    D = mask_2D * torch.sqrt(torch.sum(dX ** 2, dim=3) + float(eps))
    D_max, _ = torch.max(D, dim=-1, keepdim=True)
    D_adjust = D + (1.0 - mask_2D) * D_max
    k_eff = min(int(k), N)
    D_neighbors, E_idx = torch.topk(D_adjust, k_eff, dim=-1, largest=False)

    # 3. Exact 25 atom-pair RBF features in exact ProteinMPNN order (lines 926-952)
    rbf_all = [
        _rbf(D_neighbors, centers_c, rbf_sigma),          # 1. Ca-Ca
        _get_rbf(N_atom, N_atom, E_idx, centers_c, rbf_sigma, eps),   # 2. N-N
        _get_rbf(C_atom, C_atom, E_idx, centers_c, rbf_sigma, eps),   # 3. C-C
        _get_rbf(O_atom, O_atom, E_idx, centers_c, rbf_sigma, eps),   # 4. O-O
        _get_rbf(Cb, Cb, E_idx, centers_c, rbf_sigma, eps),           # 5. Cb-Cb
        _get_rbf(Ca, N_atom, E_idx, centers_c, rbf_sigma, eps),       # 6. Ca-N
        _get_rbf(Ca, C_atom, E_idx, centers_c, rbf_sigma, eps),       # 7. Ca-C
        _get_rbf(Ca, O_atom, E_idx, centers_c, rbf_sigma, eps),       # 8. Ca-O
        _get_rbf(Ca, Cb, E_idx, centers_c, rbf_sigma, eps),           # 9. Ca-Cb
        _get_rbf(N_atom, C_atom, E_idx, centers_c, rbf_sigma, eps),   # 10. N-C
        _get_rbf(N_atom, O_atom, E_idx, centers_c, rbf_sigma, eps),   # 11. N-O
        _get_rbf(N_atom, Cb, E_idx, centers_c, rbf_sigma, eps),       # 12. N-Cb
        _get_rbf(Cb, C_atom, E_idx, centers_c, rbf_sigma, eps),       # 13. Cb-C
        _get_rbf(Cb, O_atom, E_idx, centers_c, rbf_sigma, eps),       # 14. Cb-O
        _get_rbf(O_atom, C_atom, E_idx, centers_c, rbf_sigma, eps),   # 15. O-C
        _get_rbf(N_atom, Ca, E_idx, centers_c, rbf_sigma, eps),       # 16. N-Ca
        _get_rbf(C_atom, Ca, E_idx, centers_c, rbf_sigma, eps),       # 17. C-Ca
        _get_rbf(O_atom, Ca, E_idx, centers_c, rbf_sigma, eps),       # 18. O-Ca
        _get_rbf(Cb, Ca, E_idx, centers_c, rbf_sigma, eps),           # 19. Cb-Ca
        _get_rbf(C_atom, N_atom, E_idx, centers_c, rbf_sigma, eps),   # 20. C-N
        _get_rbf(O_atom, N_atom, E_idx, centers_c, rbf_sigma, eps),   # 21. O-N
        _get_rbf(Cb, N_atom, E_idx, centers_c, rbf_sigma, eps),       # 22. Cb-N
        _get_rbf(C_atom, Cb, E_idx, centers_c, rbf_sigma, eps),       # 23. C-Cb
        _get_rbf(O_atom, Cb, E_idx, centers_c, rbf_sigma, eps),       # 24. O-Cb
        _get_rbf(C_atom, O_atom, E_idx, centers_c, rbf_sigma, eps),   # 25. C-O
    ]
    edge_feat = torch.cat(tuple(rbf_all), dim=-1)  # [B, N, k_eff, 25 * K_rbf]
    return edge_feat.to(out_dtype).contiguous(), E_idx.to(torch.int64).contiguous()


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
    cfg = {"B": 2, "N": 18, "k": 8, "K_rbf": 6, "rbf_sigma": 1.25, "eps": 1e-6, "valid_frac": 1.0, "seed": 42}
    inp = get_inputs(cfg, device="cpu", dtype=torch.float64)
    feat1, idx1 = protein_k_nearest_edge_features_oracle(
        inp["coords"], inp["mask"], inp["rbf_centers"], inp["k"], inp["rbf_sigma"], inp["eps"]
    )
    assert feat1.shape == (2, 18, 8, 25 * 6)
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

    # 2. All-masked / partially masked finite check
    cfg_m = dict(cfg, valid_frac=0.75)
    inp_m = get_inputs(cfg_m, device="cpu", dtype=torch.float64)
    feat_m, idx_m = protein_k_nearest_edge_features_oracle(
        inp_m["coords"], inp_m["mask"], inp_m["rbf_centers"], inp_m["k"], inp_m["rbf_sigma"], inp_m["eps"]
    )
    assert torch.isfinite(feat_m).all() and (feat_m >= 0.0).all() and (feat_m <= 1.0).all()
    assert idx_m.min().item() >= 0 and idx_m.max().item() < 18

    print("[PASS] M4-L2-01 protein_k_nearest_edge_features self_test")


if __name__ == "__main__":
    self_test()
