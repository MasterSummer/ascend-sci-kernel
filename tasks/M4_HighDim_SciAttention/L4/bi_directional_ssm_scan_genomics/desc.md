# `M4-L4-06`: `bi_directional_ssm_scan_genomics`

- **主分类 / 级别**：`M4_HighDim_SciAttention` / `L4`（P2，昇腾高适配 Batch1）
- **来源模型与代表工作**：Caduceus (*Schiff et al., ICML 2024*, RC-Equivariant BiMamba for Double-Stranded DNA)

## 数学定义

双链 DNA 基因组建模的**反向互补（Reverse-Complement, RC）等变双向选择性状态空间模型（Bi-Directional Selective SSM）扫描算子**：利用共享参数在正向链与反向互补链上并行执行对数深度结合扫描（Parallel Associative Scan），使输出在 DNA 双螺旋反向互补对称群下严格等变。

定义序列-通道反向互补算子 $\mathrm{RC}(X)_{b, t, d} = X_{b, L-1-t, D-1-d}$（对状态矩阵 $B, C$ 仅翻转序列轴 $\mathrm{flip}_L$）。

给定输入：
- 序列输入 $x \in \mathbb{R}^{B \times L \times D}$、步长 logits $\Delta_{\text{raw}} \in \mathbb{R}^{B \times L \times D}$、输出门控 $z \in \mathbb{R}^{B \times L \times D}$；
- 状态转移对数参数 $a_{\log} \in \mathbb{R}^{D \times N}$；
- 输入依赖状态矩阵 $B_{\text{ssm}}, C_{\text{ssm}} \in \mathbb{R}^{B \times L \times N}$；
- 跳跃连接向量 $d_{\text{skip}} \in \mathbb{R}^{D}$；
- 属性 `rc_equivariant`（默认 `True`；为 `True` 时反向分支同时翻转序列轴与通道轴，为 `False` 时仅翻转序列轴）。

计算公式：
1. **单向选择性 SSM 递推** $\mathcal{S}(x, \Delta_{\text{raw}}, B, C)$：
   $$\Delta_t = \mathrm{softplus}(\Delta_{\text{raw}, t}), \quad A = -\exp(a_{\log}) < 0$$
   $$\bar{A}_t = \exp(\Delta_t \odot A) \in (0, 1], \quad \bar{u}_t = (\Delta_t \odot x_t) \otimes B_t$$
   $$h_t = \bar{A}_t \odot h_{t-1} + \bar{u}_t \quad (h_{-1} = 0), \quad y_t = \sum_{n=0}^{N-1} C_{t,n}\, h_{t,n} + d_{\text{skip}} \odot x_t$$
   上述线性一阶递推通过结合算子 $(a_2, u_2) \circ (a_1, u_1) = (a_2 a_1,\, a_2 u_1 + u_2)$ 以 $O(\log_2 L)$ 深度并行前缀扫描精确求解。
2. **RC-等变双向融合与 SiLU 门控**：
   - 当 `rc_equivariant=True`：
     $$y^{\text{fwd}} = \mathcal{S}(x, \Delta_{\text{raw}}, B, C),\quad y^{\text{bwd}} = \mathrm{RC}\bigl(\mathcal{S}(\mathrm{RC}(x), \mathrm{RC}(\Delta_{\text{raw}}), \mathrm{flip}_L(B), \mathrm{flip}_L(C))\bigr)$$
   - 当 `rc_equivariant=False`：将 $\mathrm{RC}$ 替换为仅沿序列轴翻转 $\mathrm{flip}_L$。
   - 最终输出：
     $$\mathrm{out} = \mathrm{SiLU}(z) \odot \frac{y^{\text{fwd}} + y^{\text{bwd}}}{2}$$

## 契约与优化提示
- 当 `rc_equivariant=True` 时，对输入施加反向互补变换 $(x, \Delta_{\text{raw}}, z) \mapsto \mathrm{RC}(\cdot)$ 且 $(B, C) \mapsto \mathrm{flip}_L(\cdot)$，输出严格满足 $\mathrm{out}' = \mathrm{RC}(\mathrm{out})$。
- 与通用单向 Mamba 不同，双向融合需同时管理正反两路状态扫描与片上 `SiLU` 门控融合，避免将 $O(B L D N)$ 隐状态写回 HBM。
