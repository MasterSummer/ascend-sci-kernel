# `M1-L3-08`: `complex_spectral_trunc_mul`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L3`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：FNO (*ICLR 2021*)、TurboFNO (*SC 2025*)、AFNO (*ICLR 2022*)

## 数学定义

对二维实数频谱张量（以最后一维 `2` 显式打包实部/虚部，避免部分 NPU/硬件缺少原生复数张量支持）执行**低频模式截断 + 复数通道矩阵乘（CGEMM）**，并将截断区以外的高频模式置零：

给定输入频谱 $X \in \mathbb{R}^{B \times C_{\text{in}} \times H \times W_f \times 2}$（其中 $W_f = \lfloor W/2 \rfloor + 1$，最后一维 `[0]` 为实部、`[1]` 为虚部）与两块低频复数权重：
- 正频率（上角）权重 $W^{(1)} \in \mathbb{R}^{C_{\text{in}} \times C_{\text{out}} \times M_1 \times M_2 \times 2}$
- 负频率（下角）权重 $W^{(2)} \in \mathbb{R}^{C_{\text{in}} \times C_{\text{out}} \times M_1 \times M_2 \times 2}$

输出 $Y \in \mathbb{R}^{B \times C_{\text{out}} \times H \times W_f \times 2}$ 定义为：
$$
Y_{b, o, h, w} =
\begin{cases}
\sum_{i=0}^{C_{\text{in}}-1} X_{b, i, h, w} \odot_{\mathbb{C}} W^{(1)}_{i, o, h, w}, & 0 \le h < M_1,\; 0 \le w < M_2 \\
\sum_{i=0}^{C_{\text{in}}-1} X_{b, i, h, w} \odot_{\mathbb{C}} W^{(2)}_{i, o, h - (H - M_1), w}, & H - M_1 \le h < H,\; 0 \le w < M_2 \\
0, & \text{otherwise}
\end{cases}
$$
其中复数乘法 $(a + bi) \odot_{\mathbb{C}} (c + di) = (ac - bd) + (ad + bc)i$。

## 契约与优化提示
- 满足 $2 M_1 \le H$ 且 $M_2 \le W_f$。
- 实虚部打包布局 `[..., 2]` 可在 GPU/NPU 上直接映射为交错或分离实虚部 GEMM，并避免对高频零区做无效 HBM 读写。
- 需支持对 `x`、`w1`、`w2` 的前向与反向梯度计算。
