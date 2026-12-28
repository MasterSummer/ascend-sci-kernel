# `M4-L4-02`: `triangle_self_attention`

- **主分类 / 级别**：`M4_HighDim_SciAttention` / `L4`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：OpenFold (`aqlaboratory/openfold`, `TriangleAttention`)、AlphaFold 2 (*Jumper et al., Nature 2021*, Algorithm 13 & 14)、AlphaFold 3、DeepSpeed4Science (`DS4Sci_EvoformerAttention`)、Protenix (`#379`)、NVIDIA cuEquivariance

## 数学定义

Evoformer / Pairformer 2D 残基对网格上的**起始节点 / 终止节点三角自注意力（Triangle Self-Attention）**，严格对齐 OpenFold `TriangleAttention` 的加性掩码偏置 `inf * (mask - 1)` 语义，同时覆盖非 16/32 倍数任意序列长度 $N$ 及全掩码行/列下的零 `NaN` 前反向数值稳定性。

给定输入：
- 2D 对网格上的查询、键、值与输出门控 $Q, K, V, G \in \mathbb{R}^{B \times N \times N \times H \times D}$；
- 共享 2D 三角偏置 $B_{\text{pair}} \in \mathbb{R}^{B \times H \times N \times N}$；
- 二值 2D 对掩码 $m \in \{0, 1\}^{B \times N \times N}$（允许存在全零行或全零列）；
- 属性 `mode`（`"starting"` 或 `"ending"`）、`scale`（`<= 0` 时自动取 $1/\sqrt{D}$）、`inf`（默认 `1e9`）。

计算公式：
- **起始节点模式（`mode == "starting"`，固定行 $i$，沿列 $j \to k$ 做注意力）**：
  $$S_{b,i,h,j,k} = \langle \text{scale} \cdot Q_{b,i,j,h}, K_{b,i,k,h} \rangle + \text{inf} \cdot (m_{b,i,k} - 1) + B_{\text{pair}, b,h,j,k}$$
  $$P_{b,i,h,j,k} = \mathrm{softmax}_k(S_{b,i,h,j,k}), \qquad O_{b,i,j,h} = \left(\sum_{k=0}^{N-1} P_{b,i,h,j,k}\, V_{b,i,k,h}\right) \odot \sigma(G_{b,i,j,h})$$
- **终止节点模式（`mode == "ending"`，固定列 $j$，沿行 $i \to k$ 做注意力，对应 AF2 Algorithm 14）**：
  $$S_{b,j,h,i,k} = \langle \text{scale} \cdot Q_{b,i,j,h}, K_{b,k,j,h} \rangle + \text{inf} \cdot (m_{b,k,j} - 1) + B_{\text{pair}, b,h,k,i}$$
  等价于将 $Q, K, V, G, m$ 沿 $(1, 2)$ 转置、$B_{\text{pair}}$ 沿 $(-2, -1)$ 转置后执行 `starting` 模式再转置输出。

## 契约与优化提示
- OpenFold 的有限大常数加性偏置 $\text{inf} \cdot (m - 1)$ 在整行/整列全掩码时经 Softmax 平移不变性天然避免 `NaN`（前向与反向均有限）。
- 朴素实现会物化 $[B, N, H, N, N]$ 五维注意力张量引发 $O(N^3)$ 显存爆炸；在线分块 Flash 融合可将显存从 $O(N^3)$ 降至 $O(N^2)$。
