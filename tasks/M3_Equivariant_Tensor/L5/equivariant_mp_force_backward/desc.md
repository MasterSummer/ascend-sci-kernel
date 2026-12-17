# `M3-L5-01`: `equivariant_mp_force_backward`

- **主分类 / 级别**：`M3_Equivariant_Tensor` / `L5`（P0，昇腾挑战 Batch2，二阶可微）
- **来源模型与代表工作**：MACE (*Batatia et al., NeurIPS 2022*)、NequIP (*Nat. Commun. 2022*)、Meta FAIRChem UMA (*2025*)

## 数学定义

实现机器学习原子间势（MLIP）与分子动力学模拟的端到端核心算子——**$O(3)$ 等变消息传递前向势能预测 + 保守原子力 $\mathbf{F} = -\nabla_{\mathbf{r}} E$ + 周期性位力应力张量（Virial Stress）联合反向计算**。

给定 $N$ 个原子的三维笛卡尔坐标 $\mathbf{r} \in \mathbb{R}^{N \times 3}$、初始不变原子特征 $h \in \mathbb{R}^{N \times C}$、有向邻域边索引 `src_idx`/`dst_idx` $\in \{0, \dots, N-1\}^E$、周期性晶格偏移 $\mathbf{S} \in \mathbb{R}^{E \times 3}$、径向 Bessel 频率 $b \in \mathbb{R}^{K}$、径向-角动量映射权重 $W^{\text{rad}} \in \mathbb{R}^{K \times (L+1) \times C}$、多体不变量权重 $W^{\text{inv}} \in \mathbb{R}^{(L+2) \times C}$ 及能量读出权重 $W^{\text{read}} \in \mathbb{R}^{C}$：

1. **边几何与径向/角向编码**（融合 `M3-L1-01` + `M3-L2-01`）：
   $$
   \mathbf{r}_e = \mathbf{r}_{\text{dst}[e]} - \mathbf{r}_{\text{src}[e]} + \mathbf{S}_e, \qquad r_e = \|\mathbf{r}_e\|_2,
   \qquad \phi_{e, k} = \sqrt{\frac{2}{r_c}} \, b_k \operatorname{sinc}\!\left(\frac{b_k r_e}{\pi}\right) f_{\text{env}}(r_e; r_c, p)
   $$
   并计算无极点实球谐基 $Y_e = Y(\hat{\mathbf{r}}_e) \in \mathbb{R}^{E \times (L+1)^2}$（`integral` 归一化）。

2. **等变消息传递与节点聚合**（构造 MACE 原子基 $A_i$）：
   $$
   w_{e, l, c} = \sum_{k=0}^{K-1} \phi_{e, k} \, W^{\text{rad}}_{k, l, c},
   \qquad
   A^{(l)}_{i, m, c} = \sum_{e:\, \text{dst}[e] = i} w_{e, l, c} \, h_{\text{src}[e], c} \, Y_l^m(\hat{\mathbf{r}}_e)
   $$

3. **$O(3)$ 不变多体能量读出**（含二阶模方不变量与 $L \ge 2$ 时的三阶 $(1,1,2)\to 0$ 精确 Clebsch-Gordan 标量缩并）：
   $$
   s^{(1)}_{i, c} = A^{(0)}_{i, 0, c}, \qquad
   s^{(2)}_{i, l, c} = \sum_{m=-l}^{l} \left(A^{(l)}_{i, m, c}\right)^2, \qquad
   s^{(3)}_{i, c} = \mathbb{I}(L \ge 2) \sum_{m_1, m_2, m_3} C^{(1, 1, 2)}_{m_1, m_2, m_3} \, A^{(1)}_{i, m_1, c} \, A^{(1)}_{i, m_2, c} \, A^{(2)}_{i, m_3, c}
   $$
   $$
   E_i = \sum_{c=0}^{C-1} W^{\text{read}}_c \operatorname{SiLU}\!\left(h_{i, c} + s^{(1)}_{i, c} + \sum_{l=0}^{L} W^{\text{inv}}_{l, c} \, s^{(2)}_{i, l, c} + W^{\text{inv}}_{L+1, c} \, s^{(3)}_{i, c}\right),
   \qquad E = \sum_{i=0}^{N-1} E_i
   $$

4. **保守原子力与位力应力张量**：令边力贡献 $\mathbf{f}_e = \frac{\partial E}{\partial \mathbf{r}_e} \in \mathbb{R}^{E \times 3}$，则：
   $$
   \mathbf{F}_i = -\frac{\partial E}{\partial \mathbf{r}_i} = -\sum_{e:\, \text{dst}[e]=i} \mathbf{f}_e + \sum_{e:\, \text{src}[e]=i} \mathbf{f}_e,
   \qquad
   W_{\alpha\beta} = \left.\frac{\partial E}{\partial \varepsilon_{\alpha\beta}}\right|_{\varepsilon=0} = \sum_{e=0}^{E-1} f_{e, \alpha} \, r_{e, \beta}
   $$

## 契约与优化提示
- 严格满足全部基础物理守恒律与对称性：
  - 保守力精确等于负能量梯度 $\mathbf{F} = -\nabla_{\mathbf{r}} E$；
  - 平移不变性与牛顿第三定律 $\sum_i \mathbf{F}_i = \mathbf{0}$；
  - 全局 $SO(3)$ 旋转下能量不变 $E(R\mathbf{r}) = E(\mathbf{r})$、力等变 $\mathbf{F}(R\mathbf{r}) = R\mathbf{F}(\mathbf{r})$、位力应力张量对称 $W = W^T$ 且等变 $W(R\mathbf{r}) = R W(\mathbf{r}) R^T$。
- 需支持力/应力损失对模型权重（`w_radial`、`w_inv`、`w_readout`）的二阶自动微分训练，以及推理阶段的零建图高效前反向融合。
