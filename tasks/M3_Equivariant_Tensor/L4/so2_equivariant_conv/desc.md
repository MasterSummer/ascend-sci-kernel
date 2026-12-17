# `M3-L4-04`: `so2_equivariant_conv`

- **主分类 / 级别**：`M3_Equivariant_Tensor` / `L4`（P0，昇腾挑战 Batch2）
- **来源模型与代表工作**：eSCN (*Passaro & Zitnick, ICML 2023*)、EquiformerV2 (*Liao et al., ICLR 2024*)、Meta FAIRChem UMA (*2025*)

## 数学定义

在将边特征通过 Wigner-D 旋转（`M3-L2-02`）对齐至局部 $z$ 轴后，边球谐基满足 $Y_l^m(\hat{z}) = 0\;(m \ne 0)$，从而将 $O(L^6)$ 的完整 $SO(3)$ 张量积精确降阶为按磁量子数 $|m|$ 解耦的 **$O(L^3)$ $SO(2)$ 等变卷积**，并融合可分离球面/门控非线性激活（Separable $S^2$ / Gated Activation）。

给定局部坐标系下的边球张量特征 $X \in \mathbb{R}^{E \times (L+1)^2 \times C}$、按 $|m| = 0, 1, \dots, L$ 打包的 $SO(2)$ 卷积权重 $W \in \mathbb{R}^{E \times K_{\text{so2}} \times C}$ 以及逐阶偏置 $b \in \mathbb{R}^{(L+1) \times C}$：

1. **权重打包长度**：
   $$
   K_{\text{so2}}(L) = (L+1)^2 + 2 \sum_{m=1}^{L} (L - m + 1)^2 = (L+1)^2 + \frac{L(L+1)(2L+1)}{3} = O(L^3)
   $$
2. **$SO(2)$ 块对角线性卷积**（严格与任意绕 $z$ 轴旋转 $D_z(\phi)$ 交换）：
   - 对 $m = 0$（$l, l' \in \{0, \dots, L\}$）：
     $$
     Y_{e, l', 0, c} = \frac{1}{\sqrt{L+1}} \sum_{l=0}^{L} W^{(0)}_{e, l', l, c} \, X_{e, l, 0, c}
     $$
   - 对每个 $m \in \{1, \dots, L\}$（$l, l' \in \{m, \dots, L\}$，$n_m = L - m + 1$），复结构 $2 \times 2$ 耦合：
     $$
     \begin{pmatrix} Y_{e, l', +m, c} \\ Y_{e, l', -m, c} \end{pmatrix}
     = \frac{1}{\sqrt{2 n_m}} \sum_{l=m}^{L}
     \begin{pmatrix} W^{(m, \text{re})}_{e, l', l, c} & -W^{(m, \text{im})}_{e, l', l, c} \\ W^{(m, \text{im})}_{e, l', l, c} & W^{(m, \text{re})}_{e, l', l, c} \end{pmatrix}
     \begin{pmatrix} X_{e, l, +m, c} \\ X_{e, l, -m, c} \end{pmatrix}
     $$
3. **融合可分离激活（`activation`）**：
   - `"none"`：仅对 $l = 0$ 标量分量加偏置 $b_{0, c}$（严格 $SO(2)$ 等变）。
   - `"gated_silu"`：$l = 0$ 执行 $\operatorname{SiLU}(Y^{(0)} + b_0)$；$l \ge 1$ 执行等变范数门控 $Y^{(l)} \leftarrow \sigma(\sqrt{\|Y^{(l)}\|_2^2 + \varepsilon} + b_l) \cdot Y^{(l)}$（同时严格满足连续 $SO(2)$ 与 $SO(3)$ 等变性）。
   - `"s2_silu"`（EquiformerV2 `SeparableS2Activation`）：$l = 0$ 执行 $\operatorname{SiLU}(Y^{(0)} + b_0)$；$l \ge 1$ 经精确高斯-勒让德 $\times$ 均匀方位角网格变换（$N_\theta = L+1,\; N_\phi = 2L+1$）投影到球面 $S^2$，逐点执行 $\operatorname{SiLU}$ 后经精确正交求积逆变换回球谐系数。

## 契约与优化提示
- 支持 $1 \le L_{\max} \le 6$（$K_{\text{so2}} \in \{19, 44, 85, 146, 231\}$ 对应 $L \in \{2, 3, 4, 5, 6\}$）。
- 在 `"none"` 与 `"gated_silu"` 模式下，与边对齐 Wigner-D 旋转（`M3-L2-02`）组合后严格满足完整三维 $SO(3)$ 全局旋转等变性（因局部坐标系绕边轴的 $SO(2)$ 规范自由度被 $SO(2)$ 等变性精确消去）。
- 原生 PyTorch 按 $m = 0 \dots L$ 循环执行大量小矩阵乘导致严重 Launch-bound；单核融合全部 $|m|$ 分支与激活可彻底消除调度瓶颈。
