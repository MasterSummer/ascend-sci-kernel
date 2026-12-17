# `M1-L3-07`: `wavelet_2d_3d_dwt_wno`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L3`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：Wavelet Neural Operator (`WNO`, *Tripura & Chakraborty, 2022*)、`WDNO` (*ICLR 2025*)、`PyTorch Wavelets`、华为 `MindFlow`

## 数学定义

可微分多级 2D / 3D 离散小波变换（DWT）+ 最粗层子带通道混合 + 多级逆小波变换（IDWT）融合层，面向含激波、裂纹与非周期不连续边界的 PDE 神经算子建模（克服 FNO 全局周期傅里叶基的 Gibbs 振荡缺陷）。

给定输入空间场 $x \in \mathbb{R}^{B \times C_{\text{in}} \times H \times W}$（2D）或 $\mathbb{R}^{B \times C_{\text{in}} \times D \times H \times W}$（3D），正交尺度低通滤波器 $h_{\text{lo}} \in \mathbb{R}^{F}$（偶数长度 $F \ge 2$，如 Haar / db2 / db4 / sym4），对应 QMF 高通滤波器 $h_{\text{hi}}[n] = (-1)^n h_{\text{lo}}[F - 1 - n]$：

1. **$J$ 级可分离周期 DWT 分解**（`levels` $= J \ge 1$）：
   每级沿所有空间轴施加步长 2 的周期分析滤波器组 $(h_{\text{lo}}, h_{\text{hi}})$，将近似子带分解为 $2^d$ 个子带（2D 为 `LL, LH, HL, HH` 共 4 个；3D 共 8 个），并对近似子带递归分解至第 $J$ 级（空间尺寸缩小为 $1/2^J$）。
2. **第 $J$ 级子带空间局部化通道混合**：
   对第 $J$ 级的全部 $S = 2^d$ 个子带 $c^{(s)} \in \mathbb{R}^{B \times C_{\text{in}} \times \Omega_J}$，使用可学习子带权重 $W \in \mathbb{R}^{S \times C_{\text{in}} \times C_{\text{out}} \times \Omega_J}$ 做逐位置通道缩并：
   $$
   \tilde{c}^{(s)}_{b, o, \mathbf{p}} = \sum_{i=0}^{C_{\text{in}}-1} c^{(s)}_{b, i, \mathbf{p}}\, W_{s, i, o, \mathbf{p}}
   $$
   其余较细层（$1 \le \ell < J$）的高频细节子带置零（等价于多分辨率小波低通截断）。
3. **$J$ 级可分离周期 IDWT 重构**：
   沿所有空间轴逐级施加与周期分析算子严格共轭转置的合成滤波器组，重构输出物理场 $\text{out} \in \mathbb{R}^{B \times C_{\text{out}} \times H \times W}$（或 $\mathbb{R}^{B \times C_{\text{out}} \times D \times H \times W}$）。

## 契约与优化提示
- 各空间维度须能被 $2^{\text{levels}}$ 整除；滤波器长度 $F \ge 2$ 为偶数且满足正交完全重构条件。
- **融合优化要点**：分离式 `PyTorch Wavelets` 每级均产生多张子带中间张量反复读写 HBM；将同级多轴卷积下采样、最粗层通道 GEMM 与多级上采样合成在片上融合可显著降低带宽开销。
- 需支持对 `x`、`h_lo`、`w` 的端到端可微梯度。
