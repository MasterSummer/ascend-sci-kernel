# `M3-L4-01`: `cg_channelwise_tensor_product`

- **主分类 / 级别**：`M3_Equivariant_Tensor` / `L4`（P0，昇腾挑战 Batch2）
- **来源模型与代表工作**：NequIP (*Batzner et al., Nat. Commun. 2022*)、MACE (*NeurIPS 2022*)、OpenEquivariance (*SIAM ACDA 2025*)、NVIDIA cuEquivariance

## 数学定义

实现 3D 等变图网络的核心瓶颈算子——**稀疏 Clebsch-Gordan 通道逐对（`"uvu"` / Channelwise）张量积**。给定边上的节点不可约表示特征 $X \in \mathbb{R}^{E \times D_1 \times C}$（`ir_mul` 布局，$D_1 = (L_1 + 1)^2$）、边球谐特征 $Y \in \mathbb{R}^{E \times D_2}$（$D_2 = (L_2 + 1)^2$）以及每条边、每条有效耦合路径、每个通道的径向权重 $W \in \mathbb{R}^{E \times P \times C}$：

1. **有效角动量耦合路径集合** $\mathcal{P} = \{p = (l_1, l_2, l_3)\}$（按字典序排列）：
   - $0 \le l_1 \le L_1$，$0 \le l_2 \le L_2$，$0 \le l_3 \le L_{\text{out}}$；
   - 三角选择定则：$|l_1 - l_2| \le l_3 \le l_1 + l_2$；
   - 当 `parity_even_only=True` 时，满足 $O(3)$ 真张量宇称守恒 $(l_1 + l_2 + l_3) \equiv 0 \pmod{2}$。

2. **实 Clebsch-Gordan 通道张量积**：
   $$
   Z^{(l_3)}_{e, m_3, c} = \sum_{p = (l_1, l_2, l_3) \in \mathcal{P}} \alpha_p \, W_{e, p, c} \sum_{m_1 = -l_1}^{l_1} \sum_{m_2 = -l_2}^{l_2} C^{(l_1, l_2, l_3)}_{m_1, m_2, m_3} \, X^{(l_1)}_{e, m_1, c} \, Y^{(l_2)}_{e, m_2}
   $$
   其中：
   - $C^{(l_1, l_2, l_3)}_{m_1, m_2, m_3}$ 为与 `M3-L2-01`/`M3-L2-02` 实球谐基严格一致的标准正交实 Clebsch-Gordan 系数张量（由 Racah 精确阶乘公式经酉变换 $U^{(l)}$ 解析构造，满足 $\sum_{m_1, m_2} (C^{(l_1, l_2, l_3)}_{m_1, m_2, m_3})^2 = 1$）；
   - $\alpha_p = 1 / \sqrt{N_{\text{paths}}(l_3)}$ 为按目标阶数 $l_3$ 路径数的 `e3nn` 风格方差归一化系数。

## 契约与优化提示
- 支持 $0 \le L_1, L_2, L_{\text{out}} \le 4$；总路径数 $P = |\mathcal{P}|$ 由 `(lmax_in, lmax_sh, lmax_out, parity_even_only)` 唯一确定。
- 严格满足 $SO(3)$ 旋转等变性 $\operatorname{TP}(D(R)X, D(R)Y, W) = D(R)\operatorname{TP}(X, Y, W)$；当 `parity_even_only=True` 时同时严格满足 $O(3)$ 反演等变性。
- 利用 Clebsch-Gordan 张量的高度稀疏性并先缩并 $Y$（$M^{(p)}_{e, m_1, m_3} = \sum_{m_2} C^{(p)}_{m_1, m_2, m_3} Y^{(l_2)}_{e, m_2}$）再与 $X$ 作用，可将含通道 $C$ 的计算复杂度由 $O(L^6 C)$ 降至 $O(L^5 C)$，并极大减少片上寄存器占用。
