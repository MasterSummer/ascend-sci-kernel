# `M4-L3-02`: `outer_product_mean`

- **主分类 / 级别**：`M4_HighDim_SciAttention` / `L3`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：AlphaFold 2 (*Jumper et al., Nature 2021*, Algorithm 10)、AlphaFold 3 (Algorithm 9)、OpenFold、Boltz、Protenix

## 数学定义

将多序列比对（MSA）共进化表征沿序列维 $S$ 做带掩码的外积平均规约，再经线性投影映射到 2D 残基对（Pair）表征，核心挑战是在不物化 5D 巨型张量 $[B, S, N, N, C_h^2]$ 的前提下完成融合缩并。

给定输入：
- 左右 MSA 投影特征 $a, b \in \mathbb{R}^{B \times S \times N \times C_h}$；
- 二值 MSA 掩码 $m \in \{0, 1\}^{B \times S \times N}$；
- 输出线性层权重 $W_{\text{out}} \in \mathbb{R}^{C_h^2 \times C_z}$ 与偏置 $b_{\text{out}} \in \mathbb{R}^{C_z}$；
- 属性 `eps`：分母稳定项（默认 $10^{-3}$）。

计算公式：
$$\tilde{a}_{b,s,i,p} = m_{b,s,i}\,a_{b,s,i,p},\quad \tilde{b}_{b,s,j,q} = m_{b,s,j}\,b_{b,s,j,q}$$
$$O_{b,i,j,p,q} = \frac{\sum_{s=0}^{S-1} \tilde{a}_{b,s,i,p}\,\tilde{b}_{b,s,j,q}}{\sum_{s=0}^{S-1} m_{b,s,i}\,m_{b,s,j} + \epsilon}$$
将 $(p, q)$ 展平为通道维 $d = p \cdot C_h + q \in [0, C_h^2)$，线性投影得输出：
$$Z_{b,i,j,c} = \sum_{d=0}^{C_h^2 - 1} O_{b,i,j,d}\, W_{\text{out}, d, c} + b_{\text{out}, c}$$

## 契约与优化提示
- 禁止物化 $[B, S, N, N, C_h^2]$ 中间张量；应将 MSA 外积规约直接映射为沿 $S$ 维缩并的矩阵乘（GEMM），或分块融合输出线性投影。
- 当某残基对 $(i, j)$ 在所有 MSA 序列中均被掩码时，分母由 $\epsilon$ 稳定，输出为 $b_{\text{out}}$ 且无 `NaN`。
