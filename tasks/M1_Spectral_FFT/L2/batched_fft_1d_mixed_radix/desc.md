# `M1-L2-01`: `batched_fft_1d_mixed_radix`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L2`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：FourCastNet (*2022*)、OpenMM / 华为 `MindSPONGE` PME、华为 `CANN ops-fft`

## 数学定义

对批量实数 1D 信号 $x \in \mathbb{R}^{B \times N}$（长度 $N = 2^a 3^b 5^c 7^d$，包含科学网格常见的非 2 幂次尺寸如 `96, 120, 144, 360, 720, 1440`）执行正交归一化一维实数傅里叶变换（`RFFT`）：

$$
X_{b, k} = \frac{1}{\sqrt{N}} \sum_{n=0}^{N-1} x_{b, n} e^{-i \frac{2\pi k n}{N}}, \qquad k = 0, 1, \dots, \lfloor N/2 \rfloor
$$

输出采用实虚部显式打包格式 $Y \in \mathbb{R}^{B \times (\lfloor N/2 \rfloor + 1) \times 2}$，对应 PyTorch `torch.fft.rfft(x, dim=-1, norm="ortho")`。

## 契约与优化提示
- 采用 `norm="ortho"` 归一化，保证空域与频域严格满足 **Parseval 能量守恒**（计入单边频谱权重：DC 与偶长度 Nyquist 权重为 1，其余正频率权重为 2）。
- 重点考察 Mixed-Radix（基 2/3/5/7）Stockham 蝶形分解、旋转因子（Twiddle）预计算/片上缓存与无 Bank Conflict 访存。
- 需支持前向与反向梯度。
