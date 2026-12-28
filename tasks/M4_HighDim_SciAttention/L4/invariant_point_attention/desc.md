# `M4-L4-03`: `invariant_point_attention`

- **主分类 / 级别**：`M4_HighDim_SciAttention` / `L4`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：OpenFold (`aqlaboratory/openfold`, `InvariantPointAttention`)、AlphaFold 2 (*Jumper et al., Nature 2021*, Algorithm 22)、RFdiffusion (*Watson et al., Nature 2023*)、FrameDiff、华为 MindSPONGE

## 数学定义

蛋白质 3D 骨架折叠与扩散生成的核心几何注意力算子 **Invariant Point Attention (IPA)**，严格对齐 OpenFold `InvariantPointAttention`（含方形加性掩码 `inf * (m_i m_j - 1)` 与 `(o_scalar, o_pt_x, o_pt_y, o_pt_z, o_pt_norm, o_pair)` 输出拼接布局）：在局部刚体坐标系 $T_i = (R_i, t_i) \in \mathrm{SE}(3)$ 下融合**标量注意力、2D 残基对偏置注意力与 3D 刚体点欧氏距离注意力**三路分支，并将聚合后的全局 3D 点逆变换回残基局部坐标系，使全部输出特征严格满足 **$\mathrm{SE}(3)$ 全局刚体不变性**。

给定输入：
- 标量查询/键/值 $q_s, k_s, v_s \in \mathbb{R}^{B \times N \times H \times D_s}$；
- 局部坐标系 3D 点查询/键 $q_p, k_p \in \mathbb{R}^{B \times N \times H \times P_q \times 3}$ 与点值 $v_p \in \mathbb{R}^{B \times N \times H \times P_v \times 3}$；
- 2D 对偏置 $b_{\text{pair}} \in \mathbb{R}^{B \times N \times N \times H}$ 与 2D 对表征 $z \in \mathbb{R}^{B \times N \times N \times C_z}$；
- 残基刚体旋转 $R \in \mathrm{SO}(3)^{B \times N \times 3 \times 3}$ 与平移 $t \in \mathbb{R}^{B \times N \times 3}$；
- 每头原始点距离权重 $\gamma_{\text{raw}} \in \mathbb{R}^H$（经 $\gamma_h = \mathrm{softplus}(\gamma_{\text{raw}, h})$ 映射为正值）；
- 二值残基掩码 $m \in \{0, 1\}^{B \times N}$；属性 `eps`（默认 `1e-8`）、`inf`（默认 `1e5`）。

计算流程（OpenFold `InvariantPointAttention.forward`）：
1. **局部点前向刚体变换至全局坐标系**：
   $$q^{\text{glob}}_{b,i,h,p} = R_{b,i} q_{p,b,i,h,p} + t_{b,i},\quad k^{\text{glob}}_{b,j,h,p} = R_{b,j} k_{p,b,j,h,p} + t_{b,j},\quad v^{\text{glob}}_{b,j,h,p} = R_{b,j} v_{p,b,j,h,p} + t_{b,j}$$
2. **三分支融合注意力 logits 与方形加性掩码 Softmax**：
   $$L_{b,h,i,j} = \sqrt{\frac{1}{3 D_s}} \langle q_{s,b,i,h}, k_{s,b,j,h} \rangle + \sqrt{\frac{1}{3}}\, b_{\text{pair},b,i,j,h} - \frac{\gamma_h}{2}\sqrt{\frac{1}{3 \cdot \frac{9}{2} P_q}} \sum_{p=0}^{P_q-1} \bigl\|q^{\text{glob}}_{b,i,h,p} - k^{\text{glob}}_{b,j,h,p}\bigr\|_2^2$$
   $$M_{b,i,j} = \text{inf} \cdot (m_{b,i} m_{b,j} - 1),\qquad A_{b,h,i,j} = \mathrm{softmax}_j\bigl(L_{b,h,i,j} + M_{b,i,j}\bigr)$$
3. **三分支聚合与点逆变换**：
   - Scalar 分支：$o^{\text{scalar}}_{b,i,h,d} = \sum_j A_{b,h,i,j}\, v_{s,b,j,h,d}$
   - Point 分支（全局加权后逆变换回 $T_i$ 局部坐标并附带模长）：
     $$o^{\text{pts}}_{b,i,h,p} = R_{b,i}^T \left(\sum_j A_{b,h,i,j}\, v^{\text{glob}}_{b,j,h,p} - t_{b,i}\right),\quad o^{\text{norm}}_{b,i,h,p} = \sqrt{\bigl\|o^{\text{pts}}_{b,i,h,p}\bigr\|_2^2 + \epsilon}$$
   - Pair 分支：$o^{\text{pair}}_{b,i,h,c} = \sum_j A_{b,h,i,j}\, z_{b,i,j,c}$
4. **OpenFold 输出拼接布局**：
   将 $o^{\text{pts}}$ 展平为 $[B, N, H P_v, 3]$ 并沿最后一维 `unbind` 为 $(o^{\text{pts}}_x, o^{\text{pts}}_y, o^{\text{pts}}_z)$，按 OpenFold 顺序拼接为 $(o^{\text{scalar}}, o^{\text{pts}}_x, o^{\text{pts}}_y, o^{\text{pts}}_z, o^{\text{norm}}, o^{\text{pair}}) \in \mathbb{R}^{B \times N \times H(D_s + 4 P_v + C_z)}$。

## 契约与优化提示
- 对所有刚体帧施加任意全局变换 $(R_g, t_g) \in \mathrm{SE}(3)$（$R_i \leftarrow R_g R_i,\; t_i \leftarrow R_g t_i + t_g$），输出 `out` 严格保持不变。
- 避免用 $\|q\|^2 + \|k\|^2 - 2 q \cdot k$ 展开计算全局点距离，直接相减再求平方可在大平移 $t_g$ 下避免灾难性抵消。
