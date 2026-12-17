"""Golden reference for M3-L5-01: equivariant_mp_force_backward.

Pure PyTorch, zero third-party dependencies, device-agnostic (CPU/CUDA/NPU).
Compatible with Huawei CANN Bench (`equivariant_mp_force_backward` / `equivariant_mp_force_backward_oracle`)
and ASK standalone runner (`get_inputs` / `golden_forward` / `self_test`).
"""

from __future__ import annotations

import functools
import math
from typing import Any

import torch
import torch.nn.functional as F


def _complex_to_real_U(l: int) -> torch.Tensor:
    dim = 2 * l + 1
    U = torch.zeros((dim, dim), dtype=torch.complex128)
    s2 = 1.0 / math.sqrt(2.0)
    U[l, l] = 1.0
    for m in range(1, l + 1):
        sign = (-1.0) ** m
        U[l + m, l - m] = s2
        U[l + m, l + m] = s2 * sign
        U[l - m, l - m] = 1j * s2
        U[l - m, l + m] = -1j * s2 * sign
    return U


@functools.lru_cache(maxsize=16)
def _cg_112_fp64() -> torch.Tensor:
    """Exact real orthonormal Clebsch-Gordan tensor C^(1,1,2)[m1, m2, m3] in FP64."""
    l1, l2, l3 = 1, 1, 2
    Cc = torch.zeros((3, 3, 5), dtype=torch.float64)
    fact = math.factorial
    pref = math.sqrt(
        (2 * l3 + 1) * fact(l1 + l2 - l3) * fact(l1 - l2 + l3) * fact(-l1 + l2 + l3) / fact(l1 + l2 + l3 + 1)
    )
    for m1 in range(-l1, l1 + 1):
        for m2 in range(-l2, l2 + 1):
            m3 = m1 + m2
            if abs(m3) > l3:
                continue
            m_fac = math.sqrt(
                fact(l1 + m1) * fact(l1 - m1)
                * fact(l2 + m2) * fact(l2 - m2)
                * fact(l3 + m3) * fact(l3 - m3)
            )
            k_min = max(0, l2 - l3 - m1, l1 - l3 + m2)
            k_max = min(l1 + l2 - l3, l1 - m1, l2 + m2)
            s = 0.0
            for k in range(k_min, k_max + 1):
                denom = (
                    fact(k)
                    * fact(l1 + l2 - l3 - k)
                    * fact(l1 - m1 - k)
                    * fact(l2 + m2 - k)
                    * fact(l3 - l2 + m1 + k)
                    * fact(l3 - l1 - m2 + k)
                )
                s += ((-1.0) ** k) / denom
            Cc[m1 + l1, m2 + l2, m3 + l3] = pref * m_fac * s
    U1 = _complex_to_real_U(1)
    U2 = _complex_to_real_U(2)
    Cr = torch.einsum("ia,jb,kc,abc->ijk", U1.conj(), U1.conj(), U2, Cc.to(torch.complex128))
    return Cr.real.contiguous()


def _polynomial_cutoff(r: torch.Tensor, r_cutoff: float, p: int) -> torch.Tensor:
    rc = float(r_cutoff)
    pf = float(p)
    x = torch.clamp(r / rc, min=0.0, max=1.0)
    xp = torch.pow(x, pf)
    c0 = 0.5 * (pf + 1.0) * (pf + 2.0)
    c1 = pf * (pf + 2.0)
    c2 = 0.5 * pf * (pf + 1.0)
    env = 1.0 - c0 * xp + c1 * (xp * x) - c2 * (xp * x * x)
    return torch.where(r < rc, env, torch.zeros_like(env))


def _real_sh(edge_vec: torch.Tensor, r: torch.Tensor, lmax: int) -> torch.Tensor:
    nonzero = r > 0
    u = torch.where(nonzero.unsqueeze(-1), edge_vec / r.clamp_min(1e-12).unsqueeze(-1), torch.zeros_like(edge_vec))
    x, y, z = u[..., 0], u[..., 1], u[..., 2]
    C = [torch.ones_like(x)]
    S = [torch.zeros_like(x)]
    for _ in range(1, lmax + 1):
        cp, sp = C[-1], S[-1]
        C.append(x * cp - y * sp)
        S.append(y * cp + x * sp)
    P: dict[tuple[int, int], torch.Tensor] = {}
    for m in range(lmax + 1):
        df = 1.0
        for k in range(1, 2 * m, 2):
            df *= float(k)
        P[(m, m)] = torch.full_like(z, df)
        if m + 1 <= lmax:
            P[(m + 1, m)] = float(2 * m + 1) * z * P[(m, m)]
        for l in range(m + 2, lmax + 1):
            P[(l, m)] = (float(2 * l - 1) * z * P[(l - 1, m)] - float(l + m - 1) * P[(l - 2, m)]) / float(l - m)

    sqrt2 = math.sqrt(2.0)
    cols = []
    for l in range(lmax + 1):
        for m in range(-l, l + 1):
            am = abs(m)
            n_lm = math.sqrt((2 * l + 1) / (4.0 * math.pi) * math.factorial(l - am) / math.factorial(l + am))
            if m == 0:
                val = n_lm * P[(l, 0)]
            elif m > 0:
                val = (sqrt2 * n_lm) * P[(l, am)] * C[am]
            else:
                val = (sqrt2 * n_lm) * P[(l, am)] * S[am]
            if l > 0:
                val = torch.where(nonzero, val, torch.zeros_like(val))
            cols.append(val)
    return torch.stack(cols, dim=-1)


def _core(
    pos: torch.Tensor,
    node_feats: torch.Tensor,
    src_idx: torch.Tensor,
    dst_idx: torch.Tensor,
    shifts: torch.Tensor,
    basis_freqs: torch.Tensor,
    w_radial: torch.Tensor,
    w_inv: torch.Tensor,
    w_readout: torch.Tensor,
    lmax: int,
    r_cutoff: float,
    p: int,
    compute_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if lmax < 1 or lmax > 3:
        raise ValueError(f"lmax must be in [1, 3], got {lmax}")
    out_dtype = pos.dtype

    def _cast(t: torch.Tensor) -> torch.Tensor:
        return t.to(compute_dtype) if compute_dtype is not None else t

    pos_c = _cast(pos)
    h_c = _cast(node_feats)
    shf_c = _cast(shifts)
    bf_c = _cast(basis_freqs)
    wr_c = _cast(w_radial)
    wi_c = _cast(w_inv)
    wo_c = _cast(w_readout)
    src = src_idx.to(torch.long)
    dst = dst_idx.to(torch.long)

    N, C = h_c.shape
    D = (lmax + 1) * (lmax + 1)
    need_graph = torch.is_grad_enabled() and any(
        t.requires_grad for t in (pos_c, h_c, shf_c, bf_c, wr_c, wi_c, wo_c)
    )

    with torch.enable_grad():
        edge_vec_base = pos_c.index_select(0, dst) - pos_c.index_select(0, src) + shf_c
        delta_r = torch.zeros_like(edge_vec_base, requires_grad=True)
        edge_vec = edge_vec_base + delta_r  # [E, 3]

        r = torch.linalg.vector_norm(edge_vec, dim=-1)  # [E]
        env = _polynomial_cutoff(r, r_cutoff, p)
        pref = math.sqrt(2.0 / float(r_cutoff))
        phi = pref * bf_c.unsqueeze(0) * torch.sinc(r.unsqueeze(-1) * bf_c.unsqueeze(0) / math.pi) * env.unsqueeze(-1)  # [E, K]
        sh = _real_sh(edge_vec, r, lmax)  # [E, D]

        # Radial weights w_e: [E, lmax+1, C]
        w_e = torch.einsum("ek,klc->elc", phi, wr_c)
        h_src = h_c.index_select(0, src)  # [E, C]

        # Build equivariant edge messages per degree l and scatter-add into atomic basis A [N, D, C]
        msg_blocks = []
        for l in range(lmax + 1):
            sh_l = sh[:, l * l : (l + 1) * (l + 1)]  # [E, 2l+1]
            # m^(l)[e, m, c] = w_e[e, l, c] * h_src[e, c] * sh_l[e, m]
            scale_ec = w_e[:, l, :] * h_src          # [E, C]
            msg_blocks.append(sh_l.unsqueeze(-1) * scale_ec.unsqueeze(1))
        msg_all = torch.cat(msg_blocks, dim=1)  # [E, D, C]

        A = torch.zeros((N, D, C), device=pos_c.device, dtype=pos_c.dtype)
        A = A.index_add(0, dst, msg_all)

        # Invariant scalar readout: nu=1 scalar + nu=2 per-l squared norm + nu=3 (1,1,2)->0 CG scalar
        inv = h_c + A[:, 0, :]
        for l in range(lmax + 1):
            A_l = A[:, l * l : (l + 1) * (l + 1), :]
            sq_l = (A_l * A_l).sum(dim=1)  # [N, C]
            inv = inv + sq_l * wi_c[l].unsqueeze(0)
        if lmax >= 2:
            cg112 = _cg_112_fp64().to(device=pos_c.device, dtype=pos_c.dtype)
            A1 = A[:, 1:4, :]
            A2 = A[:, 4:9, :]
            s3 = torch.einsum("ijk,nic,njc,nkc->nc", cg112, A1, A1, A2)
            inv = inv + s3 * wi_c[lmax + 1].unsqueeze(0)

        energy = torch.einsum("nc,c->n", F.silu(inv), wo_c)  # [N]
        total_energy = energy.sum()

        (dE_dr_e,) = torch.autograd.grad(
            total_energy,
            delta_r,
            create_graph=need_graph,
            retain_graph=need_graph,
        )

        # Conservative forces F_i = -dE/dr_i = -sum_{dst=i} f_e + sum_{src=i} f_e
        forces = torch.zeros((N, 3), device=pos_c.device, dtype=pos_c.dtype)
        forces = forces.index_add(0, dst, -dE_dr_e)
        forces = forces.index_add(0, src, dE_dr_e)

        # Virial stress tensor W_{ab} = dE / d(eps_{ab}) = sum_e f_{e, a} * r_{e, b}
        virial = torch.einsum("ea,eb->ab", dE_dr_e, edge_vec)

    if not need_graph:
        energy = energy.detach()
        forces = forces.detach()
        virial = virial.detach()

    return (
        energy.to(out_dtype).contiguous(),
        forces.to(out_dtype).contiguous(),
        virial.to(out_dtype).contiguous(),
    )


def equivariant_mp_force_backward(
    pos: torch.Tensor,
    node_feats: torch.Tensor,
    src_idx: torch.Tensor,
    dst_idx: torch.Tensor,
    shifts: torch.Tensor,
    basis_freqs: torch.Tensor,
    w_radial: torch.Tensor,
    w_inv: torch.Tensor,
    w_readout: torch.Tensor,
    lmax: int = 2,
    r_cutoff: float = 5.0,
    p: int = 6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Plain CANN-Bench golden."""
    return _core(pos, node_feats, src_idx, dst_idx, shifts, basis_freqs, w_radial, w_inv, w_readout, lmax, r_cutoff, p, None)


def equivariant_mp_force_backward_oracle(
    pos: torch.Tensor,
    node_feats: torch.Tensor,
    src_idx: torch.Tensor,
    dst_idx: torch.Tensor,
    shifts: torch.Tensor,
    basis_freqs: torch.Tensor,
    w_radial: torch.Tensor,
    w_inv: torch.Tensor,
    w_readout: torch.Tensor,
    lmax: int = 2,
    r_cutoff: float = 5.0,
    p: int = 6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(pos, node_feats, src_idx, dst_idx, shifts, basis_freqs, w_radial, w_inv, w_readout, lmax, r_cutoff, p, None)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))
    N = int(case_cfg["N"])
    E = int(case_cfg["E"])
    C = int(case_cfg["C"])
    K = int(case_cfg.get("K", 8))
    lmax = int(case_cfg.get("lmax", 2))
    r_cutoff = float(case_cfg.get("r_cutoff", 5.0))
    p = int(case_cfg.get("p", 6))

    vr = case_cfg.get("value_range")
    lo, hi = (float(vr[0]), float(vr[1])) if vr is not None else (-1.0, 1.0)
    span = hi - lo

    # Physically realistic coordinates and periodic shifts producing well-conditioned bond lengths inside [0.35*rc, 0.90*rc]
    pos = torch.rand((N, 3), generator=g, dtype=torch.float64) * 3.0 - 1.5
    if N > 1:
        src_idx = torch.randint(0, N, (E,), generator=g, dtype=torch.int64)
        offset = torch.randint(1, N, (E,), generator=g, dtype=torch.int64)
        dst_idx = (src_idx + offset) % N
    else:
        src_idx = torch.zeros((E,), dtype=torch.int64)
        dst_idx = torch.zeros((E,), dtype=torch.int64)

    dirs = torch.randn((E, 3), generator=g, dtype=torch.float64)
    dirs = dirs / torch.linalg.vector_norm(dirs, dim=-1, keepdim=True).clamp_min(1e-12)
    bond_r = (0.35 + 0.55 * torch.rand((E, 1), generator=g, dtype=torch.float64)) * r_cutoff
    # Put ~10% edges safely beyond cutoff to exercise cutoff masking cleanly
    beyond = torch.rand((E, 1), generator=g, dtype=torch.float64) < 0.1
    bond_r = torch.where(beyond, 1.15 * r_cutoff * torch.ones_like(bond_r), bond_r)
    target_vec = dirs * bond_r
    shifts = target_vec - (pos[dst_idx] - pos[src_idx])

    avg_deg = max(float(E) / max(float(N), 1.0), 1.0)
    node_feats = (torch.rand((N, C), generator=g, dtype=torch.float64) * span + lo) * 0.5
    basis_freqs = torch.arange(1, K + 1, dtype=torch.float64) * math.pi / r_cutoff
    w_radial = (torch.rand((K, lmax + 1, C), generator=g, dtype=torch.float64) * span + lo) / math.sqrt(float(K) * avg_deg)
    w_inv = (torch.rand((lmax + 2, C), generator=g, dtype=torch.float64) * span + lo) * 0.35
    w_readout = (torch.rand((C,), generator=g, dtype=torch.float64) * span + lo) / math.sqrt(float(C))

    return {
        "pos": pos.to(device=device, dtype=dtype),
        "node_feats": node_feats.to(device=device, dtype=dtype),
        "src_idx": src_idx.to(device=device),
        "dst_idx": dst_idx.to(device=device),
        "shifts": shifts.to(device=device, dtype=dtype),
        "basis_freqs": basis_freqs.to(device=device, dtype=dtype),
        "w_radial": w_radial.to(device=device, dtype=dtype),
        "w_inv": w_inv.to(device=device, dtype=dtype),
        "w_readout": w_readout.to(device=device, dtype=dtype),
        "lmax": lmax,
        "r_cutoff": r_cutoff,
        "p": p,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    energy, forces, virial = _core(
        inputs["pos"],
        inputs["node_feats"],
        inputs["src_idx"],
        inputs["dst_idx"],
        inputs["shifts"],
        inputs["basis_freqs"],
        inputs["w_radial"],
        inputs["w_inv"],
        inputs["w_readout"],
        int(inputs.get("lmax", 2)),
        float(inputs.get("r_cutoff", 5.0)),
        int(inputs.get("p", 6)),
        compute_dtype,
    )
    return {"energy": energy, "forces": forces, "virial": virial}


def self_test() -> None:
    inp = get_inputs({"N": 6, "E": 20, "C": 4, "K": 6, "lmax": 2, "r_cutoff": 5.0, "p": 6, "seed": 42}, dtype=torch.float64)
    args_common = (
        inp["node_feats"],
        inp["src_idx"],
        inp["dst_idx"],
        inp["shifts"],
        inp["basis_freqs"],
        inp["w_radial"],
        inp["w_inv"],
        inp["w_readout"],
        2,
        5.0,
        6,
    )

    with torch.no_grad():
        energy, forces, virial = equivariant_mp_force_backward_oracle(inp["pos"], *args_common)

    # 1. Finite-difference conservative force check: F_{i,a} == -(E(r+eps) - E(r-eps)) / (2*eps)
    eps = 1e-6
    fd_forces = torch.zeros_like(forces)
    for i in range(inp["pos"].shape[0]):
        for a in range(3):
            p_plus = inp["pos"].clone()
            p_minus = inp["pos"].clone()
            p_plus[i, a] += eps
            p_minus[i, a] -= eps
            e_plus, _, _ = equivariant_mp_force_backward_oracle(p_plus, *args_common)
            e_minus, _, _ = equivariant_mp_force_backward_oracle(p_minus, *args_common)
            fd_forces[i, a] = -(e_plus.sum() - e_minus.sum()) / (2.0 * eps)
    f_err = (forces - fd_forces).abs().max().item()
    assert f_err < 1e-8, f"Finite-difference force check failed: max_err={f_err}"

    # 2. Finite-difference virial stress check & symmetry W == W^T
    fd_virial = torch.zeros_like(virial)
    for a in range(3):
        for b in range(3):
            I = torch.eye(3, dtype=torch.float64)
            S_plus = I.clone()
            S_minus = I.clone()
            S_plus[a, b] += eps
            S_minus[a, b] -= eps
            ep, _, _ = equivariant_mp_force_backward_oracle(
                inp["pos"] @ S_plus.T,
                inp["node_feats"], inp["src_idx"], inp["dst_idx"], inp["shifts"] @ S_plus.T,
                inp["basis_freqs"], inp["w_radial"], inp["w_inv"], inp["w_readout"], 2, 5.0, 6,
            )
            em, _, _ = equivariant_mp_force_backward_oracle(
                inp["pos"] @ S_minus.T,
                inp["node_feats"], inp["src_idx"], inp["dst_idx"], inp["shifts"] @ S_minus.T,
                inp["basis_freqs"], inp["w_radial"], inp["w_inv"], inp["w_readout"], 2, 5.0, 6,
            )
            fd_virial[a, b] = (ep.sum() - em.sum()) / (2.0 * eps)
    v_err = (virial - fd_virial).abs().max().item()
    assert v_err < 1e-8, f"Finite-difference virial check failed: max_err={v_err}"
    sym_err = (virial - virial.T).abs().max().item()
    assert sym_err < 1e-12, f"Virial tensor not symmetric: max_err={sym_err}"

    # 3. Newton's 3rd law & translational invariance
    assert forces.sum(dim=0).abs().max().item() < 1e-12, "Newton's 3rd law sum(F) == 0 violated"
    shift_t = torch.tensor([1.7, -2.3, 0.9], dtype=torch.float64)
    e_tr, f_tr, v_tr = equivariant_mp_force_backward_oracle(inp["pos"] + shift_t, *args_common)
    assert (e_tr - energy).abs().max().item() < 1e-12, "Energy not translation-invariant"
    assert (f_tr - forces).abs().max().item() < 1e-12, "Forces not translation-invariant"
    assert (v_tr - virial).abs().max().item() < 1e-12, "Virial not translation-invariant"

    # 4. Exact SO(3) symmetry: E(Rr)=E(r), F(Rr)=R F(r), W(Rr)=R W(r) R^T
    g = torch.Generator(device="cpu").manual_seed(77)
    Q, _ = torch.linalg.qr(torch.randn((3, 3), generator=g, dtype=torch.float64))
    if torch.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    e_rot, f_rot, v_rot = equivariant_mp_force_backward_oracle(
        inp["pos"] @ Q.T,
        inp["node_feats"], inp["src_idx"], inp["dst_idx"], inp["shifts"] @ Q.T,
        inp["basis_freqs"], inp["w_radial"], inp["w_inv"], inp["w_readout"], 2, 5.0, 6,
    )
    assert (e_rot - energy).abs().max().item() < 1e-12, "SO(3) energy invariance failed"
    assert (f_rot - forces @ Q.T).abs().max().item() < 1e-12, "SO(3) force equivariance failed"
    assert (v_rot - Q @ virial @ Q.T).abs().max().item() < 1e-12, "SO(3) virial equivariance failed"

    # 5. 2nd-order autograd gradcheck through combined energy + force + virial outputs w.r.t. model weights
    inp_g = get_inputs({"N": 4, "E": 8, "C": 2, "K": 3, "lmax": 2, "r_cutoff": 5.0, "p": 6, "seed": 11}, dtype=torch.float64)
    wr_g = inp_g["w_radial"].clone().requires_grad_(True)
    wi_g = inp_g["w_inv"].clone().requires_grad_(True)
    wo_g = inp_g["w_readout"].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda wr, wi, wo: equivariant_mp_force_backward_oracle(
            inp_g["pos"], inp_g["node_feats"], inp_g["src_idx"], inp_g["dst_idx"],
            inp_g["shifts"], inp_g["basis_freqs"], wr, wi, wo, 2, 5.0, 6,
        ),
        (wr_g, wi_g, wo_g),
        eps=1e-6,
        atol=1e-5,
    )
    print("[PASS] M3-L5-01 equivariant_mp_force_backward self_test")


if __name__ == "__main__":
    self_test()
