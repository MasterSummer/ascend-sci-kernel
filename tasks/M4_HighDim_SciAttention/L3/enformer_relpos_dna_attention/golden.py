"""Golden reference for M4-L3-07: enformer_relpos_dna_attention.

Source-grounded v1.1 extraction from lucidrains/enformer-pytorch
(`enformer_pytorch/modeling_enformer.py` :: `Attention.forward`,
`get_positional_embed`, `get_positional_features_exponential`,
`get_positional_features_central_mask`, `get_positional_features_gamma`,
`gamma_pdf`, `relative_shift`).
Pure PyTorch, zero third-party dependencies (no einops/transformers),
device-agnostic (CPU/CUDA/NPU).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


def _sample_tensor(
    shape: tuple[int, ...],
    g: torch.Generator,
    value_range: list[float] | None,
    device: str | torch.device,
    dtype: torch.dtype,
    scale: float = 1.0,
) -> torch.Tensor:
    if value_range is not None:
        lo, hi = float(value_range[0]), float(value_range[1])
        t = torch.rand(shape, generator=g, dtype=torch.float64) * (hi - lo) + lo
    else:
        t = torch.randn(shape, generator=g, dtype=torch.float64) * scale
    return t.to(device=device, dtype=dtype)


def _get_positional_features_exponential(
    positions: torch.Tensor,
    features: int,
    seq_len: int,
    min_half_life: float,
    dtype: torch.dtype,
) -> torch.Tensor:
    max_range = math.log(seq_len) / math.log(2.0)
    half_life = 2.0 ** torch.linspace(min_half_life, max_range, features, device=positions.device, dtype=dtype)
    half_life = half_life[None, ...]
    pos_abs = positions.to(dtype).abs()[..., None]
    return torch.exp(-math.log(2.0) / half_life * pos_abs)


def _get_positional_features_central_mask(
    positions: torch.Tensor,
    features: int,
    seq_len: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    center_widths = (2.0 ** torch.arange(1, features + 1, device=positions.device, dtype=dtype)) - 1.0
    return (center_widths[None, ...] > positions.to(dtype).abs()[..., None]).to(dtype)


def _gamma_pdf(x: torch.Tensor, concentration: torch.Tensor, rate: torch.Tensor) -> torch.Tensor:
    log_unnormalized_prob = torch.xlogy(concentration - 1.0, x) - rate * x
    log_normalization = torch.lgamma(concentration) - concentration * torch.log(rate)
    return torch.exp(log_unnormalized_prob - log_normalization)


def _get_positional_features_gamma(
    positions: torch.Tensor,
    features: int,
    seq_len: int,
    eps: float,
    dtype: torch.dtype,
) -> torch.Tensor:
    stddev = seq_len / (2.0 * features)
    start_mean = seq_len / float(features)
    mean = torch.linspace(start_mean, float(seq_len), features, device=positions.device, dtype=dtype)[None, ...]
    concentration = (mean / stddev) ** 2
    rate = mean / (stddev ** 2)
    probabilities = _gamma_pdf(positions.to(dtype).abs()[..., None], concentration, rate)
    probabilities = probabilities + eps
    return probabilities / torch.amax(probabilities, dim=-1, keepdim=True)


def _get_positional_embed(
    seq_len: int,
    feature_size: int,
    device: torch.device,
    dtype: torch.dtype,
    min_half_life: float,
    gamma_eps: float,
) -> torch.Tensor:
    distances = torch.arange(-seq_len + 1, seq_len, device=device)
    num_components = 6
    assert feature_size % num_components == 0, (
        f"num_rel_pos_features ({feature_size}) must be divisible by {num_components}"
    )
    num_basis = feature_size // num_components
    emb_exp = _get_positional_features_exponential(distances, num_basis, seq_len, min_half_life, dtype)
    emb_mask = _get_positional_features_central_mask(distances, num_basis, seq_len, dtype)
    emb_gamma = _get_positional_features_gamma(distances, num_basis, seq_len, gamma_eps, dtype)
    embeddings = torch.cat((emb_exp, emb_mask, emb_gamma), dim=-1)
    signed = torch.sign(distances).to(dtype)[..., None] * embeddings
    return torch.cat((embeddings, signed), dim=-1)


def _relative_shift(x: torch.Tensor) -> torch.Tensor:
    to_pad = torch.zeros_like(x[..., :1])
    x = torch.cat((to_pad, x), dim=-1)
    _, h, t1, t2 = x.shape
    x = x.reshape(-1, h, t2, t1)
    x = x[:, :, 1:, :]
    x = x.reshape(-1, h, t1, t2 - 1)
    return x[..., : ((t2 + 1) // 2)]


def _core(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    w_rel_k: torch.Tensor,
    rel_content_bias: torch.Tensor,
    rel_pos_bias: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    heads: int,
    min_half_life: float,
    gamma_eps: float,
    compute_dtype: torch.dtype | None,
) -> torch.Tensor:
    out_dtype = x.dtype
    if compute_dtype is not None:
        acc_dtype = compute_dtype
    elif x.dtype in (torch.float16, torch.bfloat16):
        acc_dtype = torch.float32
    else:
        acc_dtype = x.dtype

    xc = x.to(acc_dtype)
    wq = w_q.to(acc_dtype)
    wk = w_k.to(acc_dtype)
    wv = w_v.to(acc_dtype)
    wrel = w_rel_k.to(acc_dtype)
    rcb = rel_content_bias.to(acc_dtype)
    rpb = rel_pos_bias.to(acc_dtype)
    wo = w_out.to(acc_dtype)
    bo = b_out.to(acc_dtype)

    B, N, D_in = xc.shape
    H = int(heads)
    assert wq.shape[0] % H == 0 and wv.shape[0] % H == 0, "Projection rows must be divisible by heads"
    D_k = wq.shape[0] // H
    D_v = wv.shape[0] // H
    R = wrel.shape[1]
    assert wk.shape == (H * D_k, D_in) and wrel.shape == (H * D_k, R)
    assert rcb.shape == (1, H, 1, D_k) and rpb.shape == (1, H, 1, D_k)
    assert wo.shape == (D_in, H * D_v) and bo.shape == (D_in,)

    # 1. Q/K/V linear projections and scaling (exact Attention.forward)
    scale = D_k ** -0.5
    q = F.linear(xc, wq).reshape(B, N, H, D_k).permute(0, 2, 1, 3) * scale
    k = F.linear(xc, wk).reshape(B, N, H, D_k).permute(0, 2, 1, 3)
    v = F.linear(xc, wv).reshape(B, N, H, D_v).permute(0, 2, 1, 3)

    # 2. Content logits with learnable content bias
    content_logits = torch.einsum("bhid,bhjd->bhij", q + rcb, k)

    # 3. Multi-basis relative positional embeddings + projection + relative shift
    positions = _get_positional_embed(N, R, xc.device, acc_dtype, float(min_half_life), float(gamma_eps))
    rel_k = F.linear(positions, wrel).reshape(2 * N - 1, H, D_k).permute(1, 0, 2)
    rel_logits = torch.einsum("bhid,hjd->bhij", q + rpb, rel_k)
    rel_logits = _relative_shift(rel_logits)

    # 4. Softmax attention and output projection
    logits = content_logits + rel_logits
    attn = logits.softmax(dim=-1)
    out = torch.einsum("bhij,bhjd->bhid", attn, v)
    out = out.permute(0, 2, 1, 3).reshape(B, N, H * D_v)
    out = F.linear(out, wo, bo)
    return out.to(out_dtype).contiguous()


def enformer_relpos_dna_attention(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    w_rel_k: torch.Tensor,
    rel_content_bias: torch.Tensor,
    rel_pos_bias: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    heads: int = 8,
    min_half_life: float = 3.0,
    gamma_eps: float = 1e-8,
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(
        x, w_q, w_k, w_v, w_rel_k, rel_content_bias, rel_pos_bias, w_out, b_out,
        int(heads), float(min_half_life), float(gamma_eps), None,
    )


def enformer_relpos_dna_attention_oracle(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    w_rel_k: torch.Tensor,
    rel_content_bias: torch.Tensor,
    rel_pos_bias: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    heads: int = 8,
    min_half_life: float = 3.0,
    gamma_eps: float = 1e-8,
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(
        x, w_q, w_k, w_v, w_rel_k, rel_content_bias, rel_pos_bias, w_out, b_out,
        int(heads), float(min_half_life), float(gamma_eps), None,
    )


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
    D_in = int(case_cfg["D_in"])
    H = int(case_cfg.get("heads", 8))
    D_k = int(case_cfg["D_k"])
    D_v = int(case_cfg["D_v"])
    R = int(case_cfg["R"])
    min_half_life = float(case_cfg.get("min_half_life", 3.0))
    gamma_eps = float(case_cfg.get("gamma_eps", 1e-8))
    assert R % 6 == 0, f"R ({R}) must be divisible by 6"

    vr = case_cfg.get("value_range")
    x = _sample_tensor((B, N, D_in), g, vr, device, dtype, scale=1.0)

    def _w_vr(scale: float) -> list[float] | None:
        if vr is None:
            return None
        if vr[0] == 0.0 and vr[1] == 0.0:
            return [0.0, 0.0]
        bound = min(1.0, max(abs(vr[0]), abs(vr[1]))) * scale
        return [-bound, bound]

    s_in = 1.0 / math.sqrt(D_in)
    s_rel = 1.0 / math.sqrt(R)
    s_out = 1.0 / math.sqrt(H * D_v)
    s_b = 0.25

    w_q = _sample_tensor((H * D_k, D_in), g, _w_vr(s_in), device, dtype, scale=s_in)
    w_k = _sample_tensor((H * D_k, D_in), g, _w_vr(s_in), device, dtype, scale=s_in)
    w_v = _sample_tensor((H * D_v, D_in), g, _w_vr(s_in), device, dtype, scale=s_in)
    w_rel_k = _sample_tensor((H * D_k, R), g, _w_vr(s_rel), device, dtype, scale=s_rel)
    rel_content_bias = _sample_tensor((1, H, 1, D_k), g, _w_vr(s_b), device, dtype, scale=s_b)
    rel_pos_bias = _sample_tensor((1, H, 1, D_k), g, _w_vr(s_b), device, dtype, scale=s_b)
    w_out = _sample_tensor((D_in, H * D_v), g, _w_vr(s_out), device, dtype, scale=s_out)
    b_out = _sample_tensor((D_in,), g, _w_vr(s_b), device, dtype, scale=s_b)

    return {
        "x": x,
        "w_q": w_q,
        "w_k": w_k,
        "w_v": w_v,
        "w_rel_k": w_rel_k,
        "rel_content_bias": rel_content_bias,
        "rel_pos_bias": rel_pos_bias,
        "w_out": w_out,
        "b_out": b_out,
        "heads": H,
        "min_half_life": min_half_life,
        "gamma_eps": gamma_eps,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(
        inputs["x"],
        inputs["w_q"],
        inputs["w_k"],
        inputs["w_v"],
        inputs["w_rel_k"],
        inputs["rel_content_bias"],
        inputs["rel_pos_bias"],
        inputs["w_out"],
        inputs["b_out"],
        int(inputs.get("heads", 8)),
        float(inputs.get("min_half_life", 3.0)),
        float(inputs.get("gamma_eps", 1e-8)),
        compute_dtype,
    )
    return {"out": out}


def self_test() -> None:
    # 1. Exact Toeplitz relative_shift property verification:
    #    relative_shift(L)[..., i, j] == L[..., i, (N - 1) + j - i]
    g = torch.Generator(device="cpu").manual_seed(101)
    B, H, N = 2, 3, 17
    raw = torch.randn((B, H, N, 2 * N - 1), generator=g, dtype=torch.float64)
    shifted = _relative_shift(raw)
    ii = torch.arange(N)[:, None]
    jj = torch.arange(N)[None, :]
    expected = raw[:, :, ii, (N - 1) + jj - ii]
    assert (shifted - expected).abs().max().item() == 0.0, "relative_shift Toeplitz check failed"

    # 2. Symmetric + antisymmetric structure of positional embeddings
    pos = _get_positional_embed(16, 18, torch.device("cpu"), torch.float64, 3.0, 1e-8)
    assert pos.shape == (31, 18)
    # Distance 0 sits at index 15: antisymmetric half must be identically zero at distance 0
    assert pos[15, 9:].abs().max().item() == 0.0, "Antisymmetric basis non-zero at distance 0"
    # Symmetric half must satisfy pos[15 + d, :9] == pos[15 - d, :9]
    assert (pos[:15, :9].flip(0) - pos[16:, :9]).abs().max().item() < 1e-14
    # Antisymmetric half must satisfy pos[15 + d, 9:] == -pos[15 - d, 9:]
    assert (pos[:15, 9:].flip(0) + pos[16:, 9:]).abs().max().item() < 1e-14

    # 3. Autograd gradcheck across all differentiable inputs
    cfg = {"B": 1, "N": 6, "D_in": 8, "heads": 2, "D_k": 4, "D_v": 4, "R": 6, "seed": 31}
    inp = get_inputs(cfg, dtype=torch.float64)
    tensors = [
        inp[k].clone().requires_grad_(True)
        for k in ("x", "w_q", "w_k", "w_v", "w_rel_k", "rel_content_bias", "rel_pos_bias", "w_out", "b_out")
    ]
    assert torch.autograd.gradcheck(
        lambda *ts: enformer_relpos_dna_attention_oracle(*ts, 2, 3.0, 1e-8),
        tuple(tensors),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M4-L3-07 enformer_relpos_dna_attention self_test")


if __name__ == "__main__":
    self_test()
