# `M5-L2-03`: `segmented_scatter_reduce`

- **主分类 / 级别**：`M5_Mesh_Particle_Sparse` / `L2`（P0，昇腾挑战型 Batch2）
- **来源模型与代表工作**：PyTorch Geometric / `torch-scatter` (*Fey & Lenssen, ICLR Workshop 2019*)、GraphCast (*Science 2023*)、MACE (*NeurIPS 2022*)、MeshGraphNets (*ICLR 2021*)

## 数学定义

给定不规则变长邻域的特征张量 `src` $\in \mathbb{R}^{E \times C}$ 以及 CSR 段偏移索引 `row_ptr` $\in \mathbb{Z}^{N+1}$（满足 $0 = \text{row\_ptr}[0] \le \text{row\_ptr}[1] \le \dots \le \text{row\_ptr}[N] = E$），对每个目标段（节点）$i \in \{0, \dots, N-1\}$ 对应的边切片 $S_i = [\text{row\_ptr}[i],\, \text{row\_ptr}[i+1])$（度 $d_i = |S_i|$）执行变长分段规约，输出 `out` $\in \mathbb{R}^{N \times C}$：

- 若 $d_i = 0$（空段 / 孤立节点）：按 PyG / `torch-scatter` 标准约定，无论何种规约模式均有 $\text{out}[i, c] = 0$。
- 若 $d_i > 0$：
  1. `reduce = "sum"`：$\text{out}[i, c] = \sum_{e \in S_i} \text{src}[e, c]$
  2. `reduce = "mean"`：$\text{out}[i, c] = \frac{1}{d_i} \sum_{e \in S_i} \text{src}[e, c]$
  3. `reduce = "max"`：$\text{out}[i, c] = \max_{e \in S_i} \text{src}[e, c]$

## 契约与物理/数值性质
- **总和守恒**：在 `sum` 模式下，所有节点聚合后的全局特征总和严格等于边特征总和 $\sum_{i=0}^{N-1} \text{out}[i, :] = \sum_{e=0}^{E-1} \text{src}[e, :]$。
- **幂律度分布与空段鲁棒性**：真实科学图（分子图、非结构化网格、二十面体网格）常含孤立节点（$d_i = 0$）与高度数中心节点（Hub），需无越界、无 `NaN`/`-Inf` 泄漏。
- **优化提示**：重点考察 CSR 变长段负载均衡（如 Merge-Path / Warp-per-Row / Hub-Splitting）、无原子冲突的分段累加与通道维向量化访存。
