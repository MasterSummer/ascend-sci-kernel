# `M4-L3-03`: `msa_pair_weighted_averaging`

- **主分类 / 级别**：`M4_HighDim_SciAttention` / `L3`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：AlphaFold 3 (*Abramson et al., Nature 2024*, Algorithm 10)、Boltz-1/2、Protenix

## 数学定义

AlphaFold 3 用以替代旧版昂贵 MSA 行自注意力的精简核心模块：注意力权重**仅由 2D 残基对表征（Pair Representation）决定**，跨全部 $S$ 条 MSA 序列共享同一权重矩阵对值张量做加权聚合，并施加 Sigmoid 输出门控。

给定输入：
- MSA 值张量 $V \in \mathbb{R}^{B \times S \times N \times H \times D}$；
- MSA 输出门控张量 $G \in \mathbb{R}^{B \times S \times N \times H \times D}$；
- 2D 对偏置 logits $B_{\text{pair}} \in \mathbb{R}^{B \times H \times N \times N}$；
- 二值残基有效掩码 $m \in \{0, 1\}^{B \times N}$。

计算公式：
$$W_{b,h,i,j} = \begin{cases} \mathrm{softmax}_j\bigl(B_{\text{pair}, b,h,i,j} + M_{b,j}\bigr), & \sum_k m_{b,k} > 0 \\ 0, & \text{otherwise} \end{cases}, \quad M_{b,j} = \begin{cases} 0, & m_{b,j} \ge 0.5 \\ -\infty, & m_{b,j} < 0.5 \end{cases}$$
$$O_{b,s,i,h,d} = m_{b,i} \cdot \sigma(G_{b,s,i,h,d}) \cdot \sum_{j=0}^{N-1} W_{b,h,i,j}\, V_{b,s,j,h,d}$$

## 契约与优化提示
- 权重 $W \in \mathbb{R}^{B \times H \times N \times N}$ 与 MSA 深度 $S$ 无关，可将 `W` 驻留片上复用以在单次矩阵乘中完成所有 $S$ 条序列的加权聚合。
- 全掩码样本必须安全输出全零且无 `NaN`。
