# `M4-L3-01`: `attention_with_pair_bias`

- **主分类 / 级别**：`M4_HighDim_SciAttention` / `L3`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：Boltz (`jwohlwend/boltz`, `PairformerLayer` / `AttentionPairBias`)、AlphaFold 3 (*Abramson et al., Nature 2024*, Algorithm 24)、Protenix、NVIDIA cuEquivariance

## 数学定义

生物分子全原子/残基 Pairformer 与扩散模块核心算子，严格对齐 `jwohlwend/boltz` `PairformerLayer` 中的 `AttentionPairBias`（加性键掩码偏置 `(1 - mask) * (-inf)`，默认 `inf = 1e6`，以及 FP32 累加）：在单序列多头自注意力中注入 **2D 残基对偏置（Pair Bias）** 并应用 **Sigmoid 输出门控**。

给定输入：
- 查询、键、值与输出门控张量 $Q, K, V, G \in \mathbb{R}^{B \times H \times N \times D}$；
- 2D 对偏置 $B_{\text{pair}} \in \mathbb{R}^{B \times H \times N \times N}$；
- 二值有效掩码 $m \in \{0, 1\}^{B \times N}$（`1.0` 为有效位，`0.0` 为填充位）；
- 属性 `scale`（`<= 0` 时自动取 $1/\sqrt{D}$）、`inf`（Boltz 键掩码大常数，默认 `1e6`）。

计算公式：
$$S_{b,h,i,j} = \text{scale} \cdot \langle Q_{b,h,i}, K_{b,h,j} \rangle + B_{\text{pair}, b,h,i,j} + (1 - m_{b,j}) \cdot (-\text{inf})$$
$$P_{b,h,i,j} = \mathrm{softmax}_j(S_{b,h,i,j}),\qquad O_{b,h,i,d} = \sigma(G_{b,h,i,d}) \cdot \sum_{j=0}^{N-1} P_{b,h,i,j}\, V_{b,h,j,d}$$

## 契约与优化提示
- 有限加性掩码偏置 $(1 - m_{b,j})(-\text{inf})$ 在全掩码样本（$\sum_j m_{b,j} = 0$）下经 Softmax 平移不变性天然避免 `NaN`（前反向均有限）。
- 支持非 16/32 倍数的任意生物分子序列长度 $N$；在 `bfloat16`/`float16` 输入下保持 FP32 累加（对齐 Boltz `PairformerLayer` 的 `autocast(enabled=False)`）。
- 将 `pair_bias` 加法、在线 Softmax 与 Sigmoid 门控融合至类 FlashAttention 分块核中，可避免物化 $O(B H N^2)$ 注意力分数与概率矩阵。
