# `M4-L2-01`: `protein_k_nearest_edge_features`

- **主分类 / 级别**：`M4_HighDim_SciAttention` / `L2`（P2，昇腾高适配 Batch1）
- **来源模型与代表工作**：ProteinMPNN (`dauparas/ProteinMPNN`, `protein_mpnn_utils.py` :: `ProteinFeatures`, *Dauparas et al., Science 2022*)、ESM-IF、FrameDiff

## 数学定义

严格对齐 `dauparas/ProteinMPNN` `ProteinFeatures`：对蛋白质 3D 骨架四原子坐标 $(N, C_\alpha, C, O)$ 执行 **虚拟 $C_\beta$ 重建 + $C_\alpha$ 空间 $k$-NN 邻域构建 + 25 对骨架原子高斯 RBF 边特征提取**，输出严格满足 **$\mathrm{SE}(3)$ 刚体不变性** 的边几何特征。

给定输入：
- 骨架四原子坐标 $X \in \mathbb{R}^{B \times N \times 4 \times 3}$，原子顺序为 $(N, C_\alpha, C, O)$；
- 有效残基掩码 $m \in \{0, 1\}^{B \times N}$；
- 高斯 RBF 中心 $\mu \in \mathbb{R}^{K_{\text{rbf}}}$；
- 属性：近邻数 $k$（$1 \le k \le N$）、高斯宽度 $\sigma > 0$（ProteinMPNN 默认 $(22 - 2)/16 = 1.25$）、数值稳定项 $\epsilon > 0$（默认 `1e-6`）。

计算流程（`ProteinFeatures._dist` / `_rbf` / `_get_rbf` / `forward`）：
1. **虚拟 $C_\beta$ 重建（ProteinMPNN 标准系数）**：
   $$b_i = C_{\alpha,i} - N_i,\quad c_i = C_i - C_{\alpha,i},\quad a_i = b_i \times c_i$$
   $$C_{\beta,i} = -0.58273431\,a_i + 0.56802827\,b_i - 0.54067466\,c_i + C_{\alpha,i}$$

2. **$C_\alpha$ 空间 $k$-最近邻搜索（`_dist`）**：
   $$m_{b,i,j} = m_{b,i}\,m_{b,j},\qquad D_{b,i,j} = m_{b,i,j}\sqrt{\|C_{\alpha,i} - C_{\alpha,j}\|_2^2 + \epsilon}$$
   $$D_{\text{adjust},b,i,j} = D_{b,i,j} + (1 - m_{b,i,j})\max_{l} D_{b,i,l}$$
   沿末维选取最小的 $\min(k, N)$ 个距离与近邻索引 $(D_{\text{neighbors}}, \text{nn\_idx}) = \mathrm{topk}(D_{\text{adjust}}, \min(k, N), \text{largest=False})$。

3. **25 组骨架原子对高斯 RBF 边特征（精确 ProteinMPNN 排列顺序）**：
   对任意原子对 $(A, B)$：
   $$D_{AB,b,i,j} = \sqrt{\|A_{b,i} - B_{b,j}\|_2^2 + \epsilon},\qquad \phi(d) = \exp\!\left(-\left(\frac{d - \mu}{\sigma}\right)^2\right)$$
   按 ProteinMPNN 源码顺序依次拼接 25 组原子对的近邻 RBF（第 1 组直接使用 $D_{\text{neighbors}}$）：
   `(Ca-Ca, N-N, C-C, O-O, Cb-Cb, Ca-N, Ca-C, Ca-O, Ca-Cb, N-C, N-O, N-Cb, Cb-C, Cb-O, O-C, N-Ca, C-Ca, O-Ca, Cb-Ca, C-N, O-N, Cb-N, C-Cb, O-Cb, C-O)`，
   得到 `edge_feat` $\in \mathbb{R}^{B \times N \times k \times (25 K_{\text{rbf}})}$。

## 契约与优化提示
- 满足 $1 \le k \le N$，$\sigma > 0$；遵循 CANN-Bench `top_k` 惯例，输出 `nn_idx` 在 `proto.yaml` 中标记 `compare: false`（防止退化等距输入下 tie-breaking 顺序差异导致误判）。
- 输出 `edge_feat` 在全局任意刚体变换 $(R_g, t_g) \in \mathrm{SE}(3)$ 下严格保持不变。
- 将虚拟 $C_\beta$ 与 25 原子对距离 RBF 融合在片上寄存器/UB 中，可大幅降低中间边距离张量的 HBM 往返。
