# `M4-L3-05`: `transolver_physics_attention`

- **主分类 / 级别**：`M4_HighDim_SciAttention` / `L3`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：Transolver (`thuml/Transolver`, `Physics_Attention_Irregular_Mesh`, *Wu et al., ICML 2024*)、Transolver++、NVIDIA PhysicsNeMo

## 数学定义

针对百万级非规则 CFD/PDE 网格的**物理切片注意力（Physics-Attention）**，严格对齐 `thuml/Transolver` `Physics_Attention_Irregular_Mesh`（含跨头共享的 `to_q/to_k/to_v` 线性投影）：将 $N$ 个空间网格点软投影到 $G$ 个隐式物理状态切片（Physics Slices，$G \ll N$），在 $G$ 个物理状态 Token 上执行多头自注意力，再反切片（Deslice）广播回全部 $N$ 个网格点，复杂度由 $O(N^2)$ 降至 $O(N G + G^2)$，且严格满足非结构化网格的**点置换等变性**。

给定输入：
- 网格点多头特征 $X \in \mathbb{R}^{B \times N \times H \times D}$；
- 物理切片分配 logits $S \in \mathbb{R}^{B \times N \times H \times G}$；
- 跨头共享物理 Token 注意力投影权重 $W_Q, W_K, W_V \in \mathbb{R}^{D \times D}$（对应 `nn.Linear(dim_head, dim_head, bias=False)`）；
- 属性：切片 Softmax 温度 $\tau > 0$（默认 `0.5`）、归一化稳定项 $\epsilon > 0$（默认 `1e-5`）。

计算流程：
1. **软物理切片权重**：
   $$W_{b,h,n,g} = \mathrm{softmax}_g\!\left(\frac{S_{b,n,h,g}}{\tau}\right)$$
2. **网格到物理状态聚合（Slice）**：
   $$Z_{b,h,g,d} = \frac{\sum_{n=0}^{N-1} W_{b,h,n,g}\, X_{b,n,h,d}}{\sum_{n=0}^{N-1} W_{b,h,n,g} + \epsilon}$$
3. **物理状态 Token 多头自注意力**：
   $$Q_{b,h} = Z_{b,h} W_Q,\quad K_{b,h} = Z_{b,h} W_K,\quad V_{b,h} = Z_{b,h} W_V$$
   $$\hat{Z}_{b,h} = \mathrm{softmax}\!\left(Q_{b,h} K_{b,h}^T \cdot D^{-1/2}\right) V_{b,h}$$
4. **反切片回投网格（Deslice）**：
   $$Y_{b,n,h,d} = \sum_{g=0}^{G-1} W_{b,h,n,g}\, \hat{Z}_{b,h,g,d}$$

## 契约与优化提示
- 对网格点维 $N$ 施加任意置换 $\pi$（同时置换 $X$ 与 $S$），输出 $Y$ 严格按 $\pi$ 等变。
- Slice 权重 $W \in \mathbb{R}^{B \times H \times N \times G}$ 同时用于 Slice 规约与 Deslice 广播，片上融合 Slice-Attention-Deslice 可消除 $W$ 的二次 HBM 读写。
