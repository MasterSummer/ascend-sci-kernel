"""Golden reference for M1-L3-09: batched_stft_istft_windowed.

Source-grounded v1.1 extraction matching PyTorch standard `torch.stft` +
real/imag spectral gating + `torch.istft` (`torch/functional.py`, Ascend/pytorch#194).
Implemented via explicit real framing (`F.pad` + `unfold`), windowing, 1D
`torch.fft.rfft`/`irfft`, real/imag elementwise spectral gating (zero complex
matmul/bmm), and `F.fold` overlap-add synthesis normalized by the squared-window
NOLA envelope. Matches `torch.stft`/`torch.istft` 1:1 to < 1e-15 in FP64 while
avoiding missing native `torch.stft` ops on Ascend NPU.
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


def _core(
    x: torch.Tensor,
    gate: torch.Tensor,
    window: torch.Tensor,
    n_fft: int,
    hop_length: int,
    center: bool,
    normalized: bool,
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
    gc = gate.to(acc_dtype)
    wc = window.to(acc_dtype)

    B, L = xc.shape
    win_length = wc.shape[0]
    assert 1 <= win_length <= n_fft, f"Expected 1 <= win_length ({win_length}) <= n_fft ({n_fft})"
    assert hop_length > 0, f"hop_length must be positive, got {hop_length}"

    # 1. Symmetrically center-pad window to n_fft (exact torch.stft / torch.istft rule)
    pad_l = (n_fft - win_length) // 2
    pad_r = n_fft - win_length - pad_l
    win_full = F.pad(wc, (pad_l, pad_r)) if (pad_l > 0 or pad_r > 0) else wc

    # 2. Optional center reflection padding and sliding framing
    if center:
        pad = n_fft // 2
        x_pad = F.pad(xc, (pad, pad), mode="reflect")
    else:
        pad = 0
        x_pad = xc

    frames = x_pad.unfold(dimension=-1, size=n_fft, step=hop_length)  # [B, T, n_fft]
    T = frames.shape[1]
    F_bins = n_fft // 2 + 1
    assert gc.shape == (B, F_bins, T, 2), (
        f"Expected gate shape {(B, F_bins, T, 2)}, got {tuple(gc.shape)}"
    )

    # 3. Analysis windowing + 1D RFFT
    fft_norm = "ortho" if normalized else "backward"
    spec = torch.fft.rfft(frames * win_full, n=n_fft, dim=-1, norm=fft_norm).transpose(1, 2)  # [B, F, T]
    spec_ri = torch.view_as_real(spec)  # [B, F, T, 2]

    # 4. Explicit real/imag spectral gating (zero complex matmul)
    sr, si = spec_ri[..., 0], spec_ri[..., 1]
    gr, gi = gc[..., 0], gc[..., 1]
    yr = sr * gr - si * gi
    yi = sr * gi + si * gr
    y_spec = torch.view_as_complex(torch.stack((yr, yi), dim=-1).contiguous()).transpose(1, 2)  # [B, T, F]

    # 5. 1D IRFFT + synthesis windowing
    y_frames = torch.fft.irfft(y_spec, n=n_fft, dim=-1, norm=fft_norm) * win_full  # [B, T, n_fft]

    # 6. Overlap-Add synthesis and squared-window NOLA envelope via F.fold
    L_pad = n_fft + hop_length * (T - 1)
    ola = F.fold(
        y_frames.transpose(1, 2),
        output_size=(1, L_pad),
        kernel_size=(1, n_fft),
        stride=(1, hop_length),
    ).reshape(B, L_pad)

    win_sq = (win_full * win_full).view(1, n_fft, 1).expand(1, n_fft, T)
    env = F.fold(
        win_sq,
        output_size=(1, L_pad),
        kernel_size=(1, n_fft),
        stride=(1, hop_length),
    ).reshape(L_pad)

    # 7. Crop and normalize by NOLA envelope
    if center:
        out = ola[:, pad : pad + L] / env[pad : pad + L]
    else:
        assert L <= L_pad, f"When center=False, L ({L}) must not exceed framed length L_pad ({L_pad})"
        out = ola[:, :L] / env[:L]

    return out.to(out_dtype).contiguous()


def batched_stft_istft_windowed(
    x: torch.Tensor,
    gate: torch.Tensor,
    window: torch.Tensor,
    n_fft: int = 256,
    hop_length: int = 64,
    center: bool = True,
    normalized: bool = False,
) -> torch.Tensor:
    """Plain CANN-Bench golden."""
    return _core(x, gate, window, int(n_fft), int(hop_length), bool(center), bool(normalized), None)


def batched_stft_istft_windowed_oracle(
    x: torch.Tensor,
    gate: torch.Tensor,
    window: torch.Tensor,
    n_fft: int = 256,
    hop_length: int = 64,
    center: bool = True,
    normalized: bool = False,
) -> torch.Tensor:
    """Oracle CANN-Bench golden (dtype-agnostic; fp64_cpu yields IEEE-754 FP64 truth)."""
    return _core(x, gate, window, int(n_fft), int(hop_length), bool(center), bool(normalized), None)


def get_inputs(
    case_cfg: dict[str, Any],
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(case_cfg.get("seed", 0)))
    if dtype is None:
        dtype = getattr(torch, str(case_cfg.get("dtype", "float32")))

    B = int(case_cfg["B"])
    L = int(case_cfg["L"])
    n_fft = int(case_cfg.get("n_fft", 256))
    hop_length = int(case_cfg.get("hop_length", n_fft // 4))
    win_length = int(case_cfg.get("win_length", n_fft))
    center = bool(case_cfg.get("center", True))
    normalized = bool(case_cfg.get("normalized", False))

    F_bins = n_fft // 2 + 1
    if center:
        pad = n_fft // 2
        T = (L + 2 * pad - n_fft) // hop_length + 1
    else:
        T = (L - n_fft) // hop_length + 1
    assert T >= 1, f"Invalid STFT framing: L={L}, n_fft={n_fft}, hop_length={hop_length}, center={center}"

    vr = case_cfg.get("value_range")
    x = _sample_tensor((B, L), g, vr, device, dtype, scale=1.0)

    # Gate kept well-conditioned around [-1, 1] unless value_range is all-zero or tiny
    if vr is not None and vr[0] == 0.0 and vr[1] == 0.0:
        g_vr = [0.0, 0.0]
    else:
        g_vr = [-1.0, 1.0]
    gate = _sample_tensor((B, F_bins, T, 2), g, g_vr, device, dtype, scale=0.5)

    # Periodic Hann window for center=True; periodic Hamming window for center=False (guarantees NOLA > 0 at edges)
    if center:
        window = torch.hann_window(win_length, periodic=True, dtype=torch.float64).to(device=device, dtype=dtype)
    else:
        window = torch.hamming_window(win_length, periodic=True, dtype=torch.float64).to(device=device, dtype=dtype)

    return {
        "x": x,
        "gate": gate,
        "window": window,
        "n_fft": n_fft,
        "hop_length": hop_length,
        "center": center,
        "normalized": normalized,
    }


def golden_forward(
    inputs: dict[str, Any],
    compute_dtype: torch.dtype | None = torch.float64,
) -> dict[str, torch.Tensor]:
    out = _core(
        inputs["x"],
        inputs["gate"],
        inputs["window"],
        int(inputs.get("n_fft", 256)),
        int(inputs.get("hop_length", 64)),
        bool(inputs.get("center", True)),
        bool(inputs.get("normalized", False)),
        compute_dtype,
    )
    return {"out": out}


def self_test() -> None:
    # 1. Exact 1:1 check against PyTorch torch.stft + gate + torch.istft (center=True, both norms, win_length < n_fft)
    g = torch.Generator(device="cpu").manual_seed(77)
    for center, win_len, n_fft, hop, L in [
        (True, 64, 64, 16, 256),
        (True, 48, 64, 16, 257),
        (False, 64, 64, 16, 256),
    ]:
        for normalized in (False, True):
            x = torch.randn((2, L), generator=g, dtype=torch.float64)
            win = (
                torch.hann_window(win_len, periodic=True, dtype=torch.float64)
                if center
                else torch.hamming_window(win_len, periodic=True, dtype=torch.float64)
            )
            spec_ref = torch.stft(
                x, n_fft=n_fft, hop_length=hop, win_length=win_len, window=win,
                center=center, pad_mode="reflect", normalized=normalized,
                onesided=True, return_complex=True,
            )
            gate = torch.randn(spec_ref.shape + (2,), generator=g, dtype=torch.float64)
            y_ref = torch.istft(
                spec_ref * torch.view_as_complex(gate.contiguous()),
                n_fft=n_fft, hop_length=hop, win_length=win_len, window=win,
                center=center, normalized=normalized, onesided=True, length=L,
            )
            y_ours = batched_stft_istft_windowed_oracle(x, gate, win, n_fft, hop, center, normalized)
            err = (y_ours - y_ref).abs().max().item()
            assert err < 1e-13, f"1:1 mismatch vs torch.stft/istft: err={err}"

    # 2. Identity gate (1 + 0j) perfect reconstruction check
    inp = get_inputs({"B": 2, "L": 192, "n_fft": 64, "hop_length": 16, "center": True, "seed": 5}, dtype=torch.float64)
    id_gate = torch.zeros_like(inp["gate"])
    id_gate[..., 0] = 1.0
    recon = batched_stft_istft_windowed_oracle(
        inp["x"], id_gate, inp["window"], inp["n_fft"], inp["hop_length"], True, False
    )
    assert (recon - inp["x"]).abs().max().item() < 1e-13, "Perfect reconstruction failed"

    # 3. Autograd gradcheck on x, gate, window
    inp_sm = get_inputs({"B": 1, "L": 32, "n_fft": 16, "hop_length": 4, "center": True, "seed": 9}, dtype=torch.float64)
    xg = inp_sm["x"].clone().requires_grad_(True)
    gg = inp_sm["gate"].clone().requires_grad_(True)
    wg = inp_sm["window"].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda a, b, c: batched_stft_istft_windowed_oracle(a, b, c, 16, 4, True, False),
        (xg, gg, wg),
        eps=1e-6,
        atol=1e-6,
    )
    print("[PASS] M1-L3-09 batched_stft_istft_windowed self_test")


if __name__ == "__main__":
    self_test()
