# `M4-L4-02`: `triangle_self_attention`

- **主分类 / 级别**：`M4_HighDim_SciAttention` / `L4`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：AlphaFold 2 (*Jumper et al., Nature 2021*, Algorithm 13 & 14)、AlphaFold 3、DeepSpeed4Science (`DS4Sci_EvoformerAttention`)、Protenix (`#379`)、NVIDIA cuEquivariance

## 数学定义

Evoformer / Pairformer 2D 残基对网格上的**起始节点 / 终止节点三角自注意力（Triangle Self-Attention）**，显式覆盖 **Protenix `#379` 真实生产痛点**：非 16/32 倍数的任意序列长度 $N$ 以及**全掩码行/列**下的零 `NaN` 前反向数值稳定性。

给定输入：
- 2D 对网格上的查询、键、值与输出门控 $Q, K, V, G \in \mathbb{R}^{B \times N \times N \times H \times D}$；
- 共享 2D 三角偏置 $B_{\text{pair}} \in \mathbb{R}^{B \times H \times N \times N}$；
- 二值 2D 对掩码 $m \in \{0, 1\}^{B \times N \times N}$（允许存在全零行或全零列）；
- 属性 `mode`（`"starting"` 或 `"ending"`）、`scale`（`<= 0` 时自动取 $1/\sqrt{D}$）。

计算公式：
- **起始节点模式（`mode == "starting"`，固定行 $i$，沿列 $j \to k$ 做注意力）**：
  $$S_{b,i,h,j,k} = \text{scale} \cdot \langle Q_{b,i,j,h}, K_{b,i,k,h} \rangle + B_{\text{pair}, b,h,j,k}$$
  当行 $(b, i)$ 存在有效键时对有效位 $m_{b,i,k} \ge 0.5$ 执行 Softmax；若整行全被掩码（$\sum_k m_{b,i,k} = 0$），注意力权重安全置零：
  $$O_{b,i,j,h} = m_{b,i,j} \cdot \sigma(G_{b,i,j,h}) \odot \sum_{k=0}^{N-1} P_{b,i,h,j,k}\, V_{b,i,k,h}$$
- **终止节点模式（`mode == "ending"`，固定列 $j$，沿行 $i \to k$ 做注意力，对应 AF2 Algorithm 14）**：
  $$S_{b,j,h,i,k} = \text{scale} \cdot \langle Q_{b,i,j,h}, K_{b,k,j,h} \rangle + B_{\text{pair}, b,h,k,i}$$
  等价于将 $Q, K, V, G, m$ 沿 $(1, 2)$ 转置、$B_{\text{pair}}$ 沿 $(-2, -1)$ 转置后执行 `starting` 模式再转置输出。

## 契约与优化提示
- 必须同时在**非 16/32 对齐长度 $N$** 与**整行/整列全掩码**场景下保证前向输出全零且反向梯度无任何 `NaN`（直击 Protenix#379）。
- 朴素实现会物化 $[B, N, H, N, N]$ 五维注意力张量引发 $O(N^3)$ 显存爆炸；在线分块 Flash 融合可将显存从 $O(N^3)$ 降至 $O(N^2)$。
