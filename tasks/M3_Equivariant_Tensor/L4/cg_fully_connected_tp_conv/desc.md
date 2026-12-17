# `M3-L4-02`: `cg_fully_connected_tp_conv`

- **主分类 / 级别**：`M3_Equivariant_Tensor` / `L4`（P1，昇腾挑战 Batch2）
- **来源模型与代表工作**：DiffDock (*Corso et al., ICLR 2023*)、NequIP (*Nat. Commun. 2022*)、NVIDIA cuEquivariance、OpenEquivariance (*SIAM ACDA 2025*)

## 数学定义

将 3D 等变图网络中的**全连接（`"uvw"`）Clebsch-Gordan 张量积**与**边到节点图消息聚合（Scatter Sum / Mean）**深度融合，避免显式物化尺寸高达 $[E, (L_{\text{out}}+1)^2, C_{\text{out}}]$ 的边级中间张量导致显存溢出（OOM）。

给定节点不可约表示特征 $X \in \mathbb{R}^{N \times D_1 \times C_{\text{in}}}$（$D_1 = (L_1+1)^2$）、边球谐特征 $Y \in \mathbb{R}^{E \times D_2}$（$D_2 = (L_2+1)^2$）、每条边上的全连接通道耦合权重 $W \in \mathbb{R}^{E \times P \times C_{\text{in}} \times C_{\text{out}}}$，以及图拓扑边索引 `src_idx` $\in \{0, \dots, N-1\}^E$、`dst_idx` $\in \{0, \dots, N-1\}^E$：

1. **有效 $O(3)$ 宇称守恒路径集合** $\mathcal{P} = \{(l_1, l_2, l_3) : |l_1 - l_2| \le l_3 \le \min(l_1 + l_2, L_{\text{out}}),\; (l_1 + l_2 + l_3) \equiv 0 \pmod{2}\}$。
2. **全连接 CG 边消息构造**（对每条边 $e$，源节点 $s_e = \text{src}[e]$）：
   $$
   m^{(l_3)}_{e, m_3, o} = \sum_{p = (l_1, l_2, l_3) \in \mathcal{P}} \alpha_p \sum_{i=0}^{C_{\text{in}}-1} W_{e, p, i, o} \sum_{m_1, m_2} C^{(l_1, l_2, l_3)}_{m_1, m_2, m_3} \, X^{(l_1)}_{s_e, m_1, i} \, Y^{(l_2)}_{e, m_2}
   $$
   其中 $\alpha_p = 1 / \sqrt{N_{\text{paths}}(l_3)}$。
3. **融合边到节点图规约**（目标节点 $v \in \{0, \dots, N-1\}$）：
   $$
   \text{out}_{v} = \frac{1}{\text{norm}_v} \sum_{e:\, \text{dst}[e] = v} m_e, \qquad
   \text{norm}_v = \begin{cases} 1, & \text{reduce}=\text{"sum"} \\ \max(\deg(v), 1), & \text{reduce}=\text{"mean"} \end{cases}
   $$

## 契约与优化提示
- 严格满足全局 $SO(3)/O(3)$ 等变性及图节点置换等变性。
- 融合核可按目标节点或边分块在线执行 `gather -> CG -> uvw GEMM -> scatter_add`，将峰值显存由 $O(E \cdot D_{\text{out}} \cdot C_{\text{out}})$ 降至 $O(N \cdot D_{\text{out}} \cdot C_{\text{out}})$。
- 需支持对 `node_feats`、`edge_sh`、`edge_weights` 的前向与反向梯度计算。
