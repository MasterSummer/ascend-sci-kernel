# `M3-L3-04`: `egnn_equivariant_coord_update`

- **主分类 / 级别**：`M3_Equivariant_Tensor` / `L3`（v1.1 源码落地）
- **来源模型与代表工作**：`vgsatorras/egnn` (`E_GCL.forward`, *Satorras, Hoogeboom & Welling, ICML 2021 — E(n) Equivariant Graph Neural Networks*)、EDM 3D 分子扩散模型、蛋白质结构图网络

## 数学定义

严格遵循 **`vgsatorras/egnn`** (`models/egnn_clean/egnn_clean.py`: `E_GCL.forward`) 实现单层 **$E(n)$ 等变图卷积层（Equivariant Graph Convolutional Layer）**。给定节点标量特征 $h \in \mathbb{R}^{N \times H_{\text{in}}}$、$n$ 维节点坐标 $x \in \mathbb{R}^{N \times D_x}$、有向边索引 $(i, j) \in \text{edge\_index} \in \mathbb{Z}^{2 \times E}$ 与边属性 $a_{ij} \in \mathbb{R}^{E \times D_e}$：

1. **相对位移与欧氏平方距离（`coord2radial`）**：
   $$
   \Delta x_{ij} = x_i - x_j, \qquad r_{ij}^2 = \|\Delta x_{ij}\|_2^2
   $$
   若 `normalize=True`，则对方向向量归一化（与原版保持 `detach()` 数值约定）：$\Delta \tilde{x}_{ij} = \Delta x_{ij} / (\sqrt{r_{ij}^2} + \epsilon)$。
2. **边消息网络（`edge_model`）**：
   $$
   m_{ij} = \phi_e\!\left([h_i \,\|\, h_j \,\|\, r_{ij}^2 \,\|\, a_{ij}]\right) \in \mathbb{R}^{H_{\text{hid}}}
   $$
   其中 $\phi_e$ 为两层 `Linear -> SiLU -> Linear -> SiLU`；若 `use_attention=True`，则乘以标量门控 $\sigma(W_{\text{att}} m_{ij} + b_{\text{att}})$。
3. **等变坐标更新（`coord_model`）**：
   $$
   w_{ij} = \phi_x(m_{ij}) \in \mathbb{R}^1, \qquad
   x_i' = x_i + \operatorname{Agg}_{j \in \mathcal{N}(i)}\!\left(\Delta \tilde{x}_{ij} \cdot w_{ij}\right)
   $$
   其中 $\phi_x$ 为 `Linear -> SiLU -> Linear(bias=False) -> [Tanh]`，聚合 $\operatorname{Agg}$ 支持 `unsorted_segment_mean`（`coords_agg="mean"`，空邻域分母钳位为 1）或 `unsorted_segment_sum`（`coords_agg="sum"`）。
4. **节点特征更新（`node_model`）**：
   $$
   m_i = \sum_{j \in \mathcal{N}(i)} m_{ij}, \qquad
   h_i' = \phi_h\!\left([h_i \,\|\, m_i]\right) + \mathbb{I}[\text{residual}]\, h_i
   $$
   其中 $\phi_h$ 为 `Linear -> SiLU -> Linear`。

## 契约与优化提示
- 严格满足 $E(n)$ 等变性：对任意正交变换 $Q \in O(D_x)$（含反射 $\det Q = -1$）与平移 $t \in \mathbb{R}^{D_x}$，输入 $x \mapsto x Q^\top + t$ 时，$h_{\text{out}}$ 严格不变且 $x_{\text{out}} \mapsto x_{\text{out}} Q^\top + t$。
- 融合实现可将 `coord2radial`、边 MLP、`coord_mlp` 与稀疏分段聚合（`scatter_add`）流水化，显著降低 $O(E \cdot H_{\text{hid}})$ 边级中间特征的 HBM 读写带宽。
