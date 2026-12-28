# `M3-L4-03`: `mace_symmetric_contraction`

- **主分类 / 级别**：`M3_Equivariant_Tensor` / `L4`（P0，昇腾挑战 Batch2）
- **来源模型与代表工作**：`ACEsuit/mace` (`SymmetricContraction` / `Contraction`, *Batatia et al., NeurIPS 2022*)、MACE-MP-0、MACE-POLAR、NVIDIA cuEquivariance

## 数学定义

严格遵循 **`ACEsuit/mace`** (`mace/modules/symmetric_contraction.py`: `SymmetricContraction` / `Contraction`, Eq. 10–11) 与 `e3nn.o3.wigner_3j` 广义 Clebsch-Gordan 约定，实现通用原子势 MACE 的核心多体等变层——**高阶对称张量缩并（Higher-Order Body-Order Symmetric Tensor Contraction，$\nu = 1, \dots, \nu_{\max}$）**。

给定节点原子基 $A \in \mathbb{R}^{N \times D_{\text{in}} \times C}$（$D_{\text{in}} = (L_{\max}+1)^2$，采用 `e3nn` 实球谐基）、原子元素索引 $z \in \{0, \dots, S-1\}^N$ 与元素专属权重 $W \in \mathbb{R}^{S \times P_{\text{total}} \times C}$：

1. **广义对称 Clebsch-Gordan 张量基 $U^{(L, \nu)}$**：
   基于 `e3nn` 实 Clebsch-Gordan 系数 $C^{(l_1, l_2, l_3)} = \sqrt{2l_3+1}\,\mathrm{wigner\_3j}(l_1, l_2, l_3)$，对每个输出阶数 $L \in \{0, \dots, L_{\text{out}}\}$（宇称 $(-1)^L$）和体阶 $\nu \in \{1, \dots, \nu_{\max}\}$：
   - 枚举所有满足总 $O(3)$ 宇称守恒 $(l_1 + \dots + l_\nu + L) \equiv 0 \pmod 2$ 的有序角动量组合 $l_1 \le \dots \le l_\nu$（含 $\nu=3$ 时允许的奇宇称中间态如 $1o \otimes 2e \to 2o$ 再与 $2e$ 耦合至 $1o$）；
   - 对 $\nu$ 个输入指标执行全对称化（$S_\nu$ 置换平均）并在同组内做 Gram-Schmidt 正交去重（消除线性相关对称张量），归一化使每个 $m$ 切片具有单位 Frobenius 范数（$\|U^{(L,\nu)}_k\|_F = \sqrt{2L+1}$）。
2. **MACE `Contraction` 多项式缩并（Horner 递归等价形式）**：
   $$
   B^{(L)}_{n, m, c} = \sum_{\nu=1}^{\nu_{\max}} \sum_{k=1}^{P_{L, \nu}} W^{(L, \nu)}_{z_n, k, c}
   \sum_{i_1, \dots, i_\nu} U^{(L, \nu)}_{m, i_1, \dots, i_\nu, k} \prod_{r=1}^{\nu} A_{n, i_r, c}
   $$
   在 `ACEsuit/mace` 中通过从 $\nu = \nu_{\max}$ 降至 $1$ 的 Horner 递归缩并实现；利用 $A^{\otimes \nu}$ 的天然全对称性，亦可通过共享二阶中间张量 $P^{(l_1, l_2 \to l_{12})}$ 与精确正交基系数展开实现代数 1:1 等价的稀疏高效计算。

## 契约与优化提示
- 支持 $1 \le L_{\max} \le 3$、$0 \le L_{\text{out}} \le L_{\max}$、`correlation` $\in \{2, 3\}$；权重按 $\nu=1, 2, (\text{及 }3)$ 依次跨 $L=0 \dots L_{\text{out}}$ 紧凑拼接，总路径数 $P_{\text{total}}$ 由 `(lmax, lmax_out, correlation)` 唯一确定。
- 严格满足 `e3nn` $SO(3)$ 旋转等变性、$O(3)$ 宇称反演等变性及多体齐次标度律（仅启用 $\nu=k$ 权重时 $A \mapsto \lambda A$ 使输出缩放 $\lambda^k$）。
- 通过复用二阶中间张量 $P^{(l_1, l_2 \to l_{12})}$ 与片上元素权重索引融合，可避免显式构造 $O(D_{\text{in}}^3)$ 巨型中间张量。
