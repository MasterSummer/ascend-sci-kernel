# `M1-L3-09`: `batched_stft_istft_windowed`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L3`
- **来源模型与代表工作**：PyTorch 标准 `torch.stft` / `torch.istft`（`torch/functional.py`，参见昇腾 `Ascend/pytorch#194` STFT/ISTFT 算子适配需求），广泛用于声学/地震波形滤波、生物医学 EEG/ECG 频谱门控与科学时间序列谱降噪

## 数学定义

与 PyTorch 标准 `torch.stft(..., return_complex=True)` → 复数谱门控 → `torch.istft(...)` 1:1 逐位等价的批处理加窗短时傅里叶变换（STFT）、频域复数门控与重叠相加逆变换（OLA-ISTFT）融合算子。为规避昇腾 310P/CANN 缺失原生 `torch.stft` 算子及 `DT_COMPLEX64` 矩阵乘限制，参考实现采用显式实数分帧 + 加窗 + 1D `rfft`/`irfft` + 实虚拆分复数门控 + `F.fold` 重叠相加与 NOLA 窗平方包络归一化，在 FP64 下与 `torch.stft`/`torch.istft` 误差 `< 1e-15`：

1. **窗函数对称零填充**（输入窗 $w \in \mathbb{R}^{W}$，$1 \le W \le N_{\text{fft}}$）：
   $$
   \tilde{w} = \operatorname{pad}\!\left(w,\;\left(\lfloor (N_{\text{fft}} - W)/2 \rfloor,\; N_{\text{fft}} - W - \lfloor (N_{\text{fft}} - W)/2 \rfloor\right)\right) \in \mathbb{R}^{N_{\text{fft}}}
   $$
2. **反射填充（若 `center=True`）、分帧与实数 RFFT**：
   - 若 `center=True`：对 $x \in \mathbb{R}^{B \times L}$ 沿时间轴做两侧反射填充 $p = \lfloor N_{\text{fft}}/2 \rfloor$，得 $\tilde{x} \in \mathbb{R}^{B \times (L + 2p)}$；否则 $\tilde{x} = x$。
   - 按帧长 $N_{\text{fft}}$、帧移 $H$（`hop_length`）滑动分帧并乘以分析窗 $\tilde{w}$：
     $$
     X_{b, t, n} = \tilde{x}_{b,\, t H + n}\,\tilde{w}_n, \qquad t = 0, \dots, T-1,\; n = 0, \dots, N_{\text{fft}}-1
     $$
   - 沿帧内轴执行实数 1D FFT（`norm="ortho"` 若 `normalized=True`，否则 `"backward"`），转置得单边复数谱 $S \in \mathbb{C}^{B \times F \times T}$，其中 $F = \lfloor N_{\text{fft}}/2 \rfloor + 1$。
3. **显式实虚拆分复数频谱门控**（门控张量 $G \in \mathbb{R}^{B \times F \times T \times 2}$）：
   $$
   \operatorname{Re}(Y) = \operatorname{Re}(S) G_{\text{re}} - \operatorname{Im}(S) G_{\text{im}}, \qquad
   \operatorname{Im}(Y) = \operatorname{Re}(S) G_{\text{im}} + \operatorname{Im}(S) G_{\text{re}}
   $$
4. **逆 RFFT、综合加窗与 NOLA 重叠相加（OLA）**：
   - 沿频率轴执行 1D `irfft`（长度 $N_{\text{fft}}$）并乘以综合窗 $\tilde{w}$，得综合帧 $\hat{x}_{b, t, n}$。
   - 设 $L_{\text{pad}} = N_{\text{fft}} + H(T - 1)$，执行重叠相加与窗平方包络累加：
     $$
     y_{\text{ola}}[b, m] = \sum_{t, n:\, tH + n = m} \hat{x}_{b, t, n}, \qquad
     e[m] = \sum_{t, n:\, tH + n = m} \tilde{w}_n^2
     $$
   - 若 `center=True`，裁剪中心区间 $[p, p + L)$ 并归一化 $\text{out}[b, m] = y_{\text{ola}}[b, p + m] / e[p + m]$；否则取 $[0, L)$ 并归一化 $\text{out}[b, m] = y_{\text{ola}}[b, m] / e[m]$。

## 契约与优化提示
- 默认使用周期 Hann 窗（`center=True`）或 Hamming 窗（`center=False`），严格满足 NOLA（Nonzero Overlap-Add）条件 $e[m] > 10^{-11}$。
- **昇腾 CANN 适配**：全链路仅依赖 `F.pad`、`unfold`、`torch.fft.rfft`/`irfft`、实数逐元素乘加与 `F.fold`，零复数 MatMul/BMM，完全可微。
- 需支持对 `x`、`gate`、`window` 的反向梯度计算。
