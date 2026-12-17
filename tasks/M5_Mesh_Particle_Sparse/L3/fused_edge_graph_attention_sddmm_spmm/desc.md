# `M5-L3-02`: `fused_edge_graph_attention_sddmm_spmm`

- **主分类 / 级别**：`M5_Mesh_Particle_Sparse` / `L3`（P0，昇腾挑战型 Batch2）
- **来源模型与代表工作**：GraphCast (*Lam et al., Science 2023*)、MeshGraphNets (*Pfaff et al., ICLR 2021*)、AIFS、FusedGAT / DeepKernelBench

## 数学定义

在非结构化物理网格或二十面体气象网格的 CSR 邻接表示上，将 **SDDMM（边注意力打分）+ 分段边 Softmax + SpMM（加权消息聚合）** 融合为单算子，避免将巨型边特征张量 $[E, H, D]$ 物化到 HBM。

给定目标节点查询 $Q \in \mathbb{R}^{V \times H \times D}$、源节点键 $K \in \mathbb{R}^{V \times H \times D}$、源节点值 $V_{\text{feat}} \in \mathbb{R}^{V \times H \times D}$、边几何偏置 $B_{\text{edge}} \in \mathbb{R}^{E \times H}$，以及按目标节点分组的 CSR 图拓扑 `row_ptr` $\in \mathbb{Z}^{V+1}$ 与源节点索引 `col_idx` $\in \mathbb{Z}^{E}$：

对每个目标节点 $i \in \{0, \dots, V-1\}$ 的入边集合 $\mathcal{N}_{\text{in}}(i) = [\text{row\_ptr}[i],\, \text{row\_ptr}[i+1])$ 及注意力头 $h \in \{0, \dots, H-1\}$：

1. **SDDMM 边注意力打分**（缩放系数 $s = \text{scale}$，当 `scale <= 0` 时默认 $s = 1/\sqrt{D}$）：
   $$z_{e, h} = s \cdot \langle Q_{i, h},\, K_{\text{col\_idx}[e], h} \rangle + B_{\text{edge}}[e, h], \qquad e \in \mathcal{N}_{\text{in}}(i)$$
2. **分段数值稳定 Edge Softmax**：
   $$m_{i, h} = \max_{e \in \mathcal{N}_{\text{in}}(i)} z_{e, h}, \qquad \alpha_{e, h} = \frac{\exp(z_{e, h} - m_{i, h})}{\sum_{e' \in \mathcal{N}_{\text{in}}(i)} \exp(z_{e', h} - m_{i, h})}$$
3. **SpMM 加权消息聚合**：
   $$\text{out}_{i, h} = \begin{cases} \sum_{e \in \mathcal{N}_{\text{in}}(i)} \alpha_{e, h}\, V_{\text{feat}}[\text{col\_idx}[e], h], & |\mathcal{N}_{\text{in}}(i)| > 0 \\ \mathbf{0}, & |\mathcal{N}_{\text{in}}(i)| = 0 \end{cases}$$

## 契约与物理/数值性质
- **注意力归一化**：对任意非空目标节点 $i$ 与头 $h$，边权重严格满足 $\alpha_{e, h} > 0$ 且 $\sum_{e \in \mathcal{N}_{\text{in}}(i)} \alpha_{e, h} = 1$（当 $V_{\text{feat}} \equiv \mathbf{1}$ 时，非空节点输出严格全 $1$，孤立节点输出全 $0$）。
- **混合精度数值安全**：`bfloat16` 输入下 Softmax 与累加在 FP32 精度内完成，防止长邻域下指数溢出或累加舍入漂移。
- **优化提示**：重点考察类似 FlashAttention 的在线分段 Softmax（Online Softmax）与 SDDMM/SpMM 片上融合，彻底消除边注意力矩阵的全局显存读写。
