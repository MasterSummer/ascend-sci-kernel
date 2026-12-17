# `M3-L4-03`: `mace_symmetric_contraction`

- **主分类 / 级别**：`M3_Equivariant_Tensor` / `L4`（P0，昇腾挑战 Batch2）
- **来源模型与代表工作**：MACE (*Batatia et al., NeurIPS 2022*)、MACE-MP-0、MACE-POLAR、NVIDIA cuEquivariance

## 数学定义

实现通用原子势 **MACE** 的核心多体等变层——**高阶对称张量缩并（Higher-Order Body-Order Symmetric Tensor Contraction，$\nu = 1, \dots, \nu_{\max}$）**。通过对单个原子的 $A$ 基特征 $A_n \in \mathbb{R}^{D_{\text{in}} \times C}$（$D_{\text{in}} = (L_{\max}+1)^2$）执行 1 至 $\nu_{\max} \in \{2, 3\}$ 阶耦合 Clebsch-Gordan 自缩并并按原子化学元素种类 $z_n \in \{0, \dots, S-1\}$ 加权，在单层消息传递内直接构建高体阶（最高 4 体）$O(3)$ 等变原子表征。

给定节点原子基 $A \in \mathbb{R}^{N \times D_{\text{in}} \times C}$、原子元素索引 $z \in \{0, \dots, S-1\}^N$ 与元素专属权重 $W \in \mathbb{R}^{S \times P_{\text{total}} \times C}$：

1. **一阶项（$\nu = 1$，$P_1 = L_{\text{out}} + 1$）**：
   $$
   B^{(1, l)}_{n, m, c} = \alpha_l \, W^{(1)}_{z_n, l, c} \, A^{(l)}_{n, m, c}, \qquad 0 \le l \le L_{\text{out}}
   $$
2. **二阶对称缩并（$\nu = 2$，对所有有序对 $l_1 \le l_2$ 且 $|l_1-l_2| \le l \le \min(l_1+l_2, L_{\text{out}})$、$(l_1+l_2+l) \equiv 0 \pmod 2$）**：
   $$
   P^{(l_1, l_2 \to l_{12})}_{n, m_{12}, c} = \sum_{m_1, m_2} C^{(l_1, l_2, l_{12})}_{m_1, m_2, m_{12}} \, A^{(l_1)}_{n, m_1, c} \, A^{(l_2)}_{n, m_2, c},
   \qquad
   B^{(2, l)}_{n, m, c} = \sum_{p_2 = (l_1, l_2, l)} \alpha_l \, W^{(2)}_{z_n, p_2, c} \, P^{(l_1, l_2 \to l)}_{n, m, c}
   $$
3. **三阶对称缩并（$\nu = 3$，当 `correlation == 3` 时，复用中间对缩并 $P^{(l_1, l_2 \to l_{12})}$ 对所有 $l_1 \le l_2 \le l_3$ 及宇称守恒路径 $(l_1, l_2, l_{12}, l_3 \to l)$ 缩并）**：
   $$
   B^{(3, l)}_{n, m, c} = \sum_{p_3 = (l_1, l_2, l_{12}, l_3, l)} \alpha_l \, W^{(3)}_{z_n, p_3, c} \sum_{m_{12}, m_3} C^{(l_{12}, l_3, l)}_{m_{12}, m_3, m} \, P^{(l_1, l_2 \to l_{12})}_{n, m_{12}, c} \, A^{(l_3)}_{n, m_3, c}
   $$
4. **总输出**：$B^{(l)} = B^{(1, l)} + B^{(2, l)} + \mathbb{I}(\nu_{\max} \ge 3) B^{(3, l)}$，其中归一化系数 $\alpha_l = 1 / \sqrt{N_{\text{paths}}(l)}$。

## 契约与优化提示
- 支持 $1 \le L_{\max} \le 3$、$0 \le L_{\text{out}} \le L_{\max}$、`correlation` $\in \{2, 3\}$；路径总数 $P_{\text{total}}$ 由 `(lmax, lmax_out, correlation)` 唯一确定。
- 严格满足 $SO(3)$ 旋转等变性、$O(3)$ 宇称反演等变性及多体齐次标度律（仅启用 $\nu=k$ 权重时 $A \mapsto \lambda A$ 使输出缩放 $\lambda^k$）。
- 通过复用二阶中间张量 $P^{(l_1, l_2 \to l_{12})}$ 与片上元素权重索引融合，可避免显式构造 $O(D_{\text{in}}^3)$ 巨型中间张量。
