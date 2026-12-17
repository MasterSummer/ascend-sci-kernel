# `M1-L4-05`: `disco_spherical_conv`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L4`（P1，昇腾挑战 Batch2）
- **来源模型与代表工作**：`DISCO` (*Ocampo et al., ICLR 2023*)、`SFNO-local`、NVIDIA `torch-harmonics`（`DiscreteContinuousConvS2`）、华为 `MindEarth`

## 数学定义

离散-连续球面局部卷积（Discrete-Continuous Spherical Convolution, DISCO），兼顾全球经度旋转等变性（$SO(2)$ 等变）与局地强对流天气/局部精细特征提取。连续球面卷积核由 $K$ 个紧支局部角向基函数线性组合表示 $\kappa(\theta, \phi) = \sum_{k=0}^{K-1} W_{o, i, k}\, \psi_k(\theta, \phi)$。由于同一纬度圈上所有经度共享同一组稀疏角向支撑模板，经度步长 $s = \text{Lon}_{\text{in}} / \text{Lon}_{\text{out}}$，卷积分为两阶段：

1. **稀疏球面求积聚合（CSR 不规则稀疏支撑）**：
   以 CSR 格式存储第 $r = k \cdot \text{Lat}_{\text{out}} + p$ 行的紧支非零表项（`psi_row_ptr` 形状 $[K \cdot \text{Lat}_{\text{out}} + 1]$，`psi_col_lat`、`psi_col_dlon`、`psi_vals` 形状 $[\text{NNZ}]$）：
   $$
   y_{b, i, k, p, m} = \sum_{e = \text{ptr}[r]}^{\text{ptr}[r+1]-1} \text{psi\_vals}[e] \cdot x_{b, i,\, \text{col\_lat}[e],\, (s \cdot m + \text{col\_dlon}[e]) \bmod \text{Lon}_{\text{in}}}
   $$
   由于在靠近南北两极处固定测地半径覆盖更多经度格点、赤道处覆盖更少，各行非零数呈现显著不规则球面稀疏性。
2. **通道与局部基线性缩并（1x1 GEMM）**：
   $$
   \text{out}_{b, o, p, m} = \sum_{i=0}^{C_{\text{in}}-1} \sum_{k=0}^{K-1} W_{o, i, k}\, y_{b, i, k, p, m}
   $$

## 契约与优化提示
- $\text{Lon}_{\text{in}}$ 须能被 $\text{Lon}_{\text{out}}$ 整除；输出经度轴自动周期循环卷绕（$\bmod \text{Lon}_{\text{in}}$），严格满足经度平移等变性。
- **不规则稀疏优化核心**：`torch-harmonics` 为该算子手写了专用自定义 CUDA 核以避免显式物化 $[B, C_{\text{in}}, K, \text{Lat}_{\text{out}}, \text{Lon}_{\text{out}}]$ 稀疏矩阵；在昇腾 NPU 上需针对两极高密度行与赤道低密度行做好动态负载均衡与环形经度 Gather 融合。
- 需支持对 `x`、`weight`、`psi_vals` 的反向梯度计算。
