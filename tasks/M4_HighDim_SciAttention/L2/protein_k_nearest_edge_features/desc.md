# `M4-L2-01`: `protein_k_nearest_edge_features`

- **主分类 / 级别**：`M4_HighDim_SciAttention` / `L2`（P2，昇腾高适配 Batch1）
- **来源模型与代表工作**：ProteinMPNN (*Dauparas et al., Science 2022*)、ESM-IF、FrameDiff

## 数学定义

对蛋白质 3D 骨架坐标执行 **k-NN 邻域构建 + 虚拟 $C_\beta$ 重建 + 局部正交标架构建 + 25 对原子高斯 RBF 与相对取向特征提取**，输出严格满足 **$\mathrm{SE}(3)$ 刚体不变性** 的边几何特征。

给定输入：
- 骨架四原子坐标 $X \in \mathbb{R}^{B \times N \times 4 \times 3}$，原子顺序为 $(N, C_\alpha, C, O)$；
- 有效残基掩码 $m \in \{0, 1\}^{B \times N}$；
- 高斯 RBF 中心 $\mu \in \mathbb{R}^{K_{\text{rbf}}}$；
- 属性：近邻数 $k$（$1 \le k \le N$）、高斯宽度 $\sigma > 0$、数值稳定项 $\epsilon > 0$。

计算流程：
1. **虚拟 $C_\beta$ 重建（ProteinMPNN 标准公式）**：
   $$b_i = C_{\alpha,i} - N_i,\quad c_i = C_i - C_{\alpha,i},\quad a_i = b_i \times c_i$$
   $$C_{\beta,i} = -0.58273431\,a_i + 0.56802827\,b_i - 0.54067466\,c_i + C_{\alpha,i}$$
   拼装每残基 5 个骨架原子 $A_i = (N_i, C_{\alpha,i}, C_i, O_i, C_{\beta,i}) \in \mathbb{R}^{5 \times 3}$。

2. **$C_\alpha$ 空间 $k$-最近邻搜索**：
   $$d_{ij}^2 = \|C_{\alpha,i} - C_{\alpha,j}\|_2^2$$
   对无效目标残基（$m_{b,j} < 0.5$）将距离替换为 $10^9 + 1024\,j$ 后按升序选取前 $k$ 个近邻索引 $\text{nn\_idx}_{b,i,0\dots k-1}$。

3. **残基局部正交标架 $R_i \in \mathrm{SO}(3)$（Gram-Schmidt）**：
   $$e_{i,1} = \frac{C_i - C_{\alpha,i}}{\sqrt{\|C_i - C_{\alpha,i}\|_2^2 + \epsilon^2}},\quad v_{i,2} = N_i - C_{\alpha,i}$$
   $$u_{i,2} = v_{i,2} - (v_{i,2}\cdot e_{i,1})e_{i,1},\quad e_{i,2} = \frac{u_{i,2}}{\sqrt{\|u_{i,2}\|_2^2 + \epsilon^2}},\quad e_{i,3} = e_{i,1} \times e_{i,2}$$
   按行堆叠为 $R_i = [e_{i,1}; e_{i,2}; e_{i,3}] \in \mathbb{R}^{3 \times 3}$。

4. **$\mathrm{SE}(3)$ 不变边几何特征拼接**：
   对每条有向边 $(i, j = \text{nn\_idx}_{b,i,m})$：
   - **25 组原子对高斯 RBF**（$5 \times 5 \times K_{\text{rbf}}$）：
     $$d_{ij,pq} = \sqrt{\|A_{i,p} - A_{j,q}\|_2^2 + \epsilon^2},\quad \phi_{ij,pq,r} = \exp\!\left(-\frac{(d_{ij,pq} - \mu_r)^2}{2\sigma^2}\right)$$
   - **局部标架下单位方向向量**（3 维）：
     $$o_{ij} = R_i \frac{C_{\alpha,j} - C_{\alpha,i}}{\sqrt{\|C_{\alpha,j} - C_{\alpha,i}\|_2^2 + \epsilon^2}}$$
   - **相对标架旋转矩阵**（9 维）：$Q_{ij} = \mathrm{vec}(R_i R_j^T) \in \mathbb{R}^9$。

   拼接得到 $\text{edge\_feat} \in \mathbb{R}^{B \times N \times k \times (25 K_{\text{rbf}} + 12)}$，并乘以边有效掩码 $m_{b,i} m_{b,j}$。

## 契约与优化提示
- 满足 $1 \le k \le N$，$\sigma > 0$。
- 输出 `edge_feat` 与 `nn_idx` 在全局任意刚体变换 $(R_g, t_g) \in \mathrm{SE}(3)$ 下严格保持不变。
- 将虚拟 $C_\beta$、局部标架叉积与 25 原子对距离 RBF 融合在片上寄存器/UB 中，可大幅降低小算子调度开销与中间边坐标张量的 HBM 往返。
