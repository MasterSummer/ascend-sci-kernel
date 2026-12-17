# `M1-L3-03`: `dct_dst_fast_poisson_solver`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L3`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：不可压缩 Navier-Stokes 压力投影法求解器、芯片热/静电场泊松求解、华为 `MindFlow` / `MindElec`

## 数学定义

在均匀网格（步长 $h = \text{dx}$）上，利用 2D / 3D 离散余弦变换（DCT-II）或离散正弦变换（DST-I）与谱特征值除法融合，以 $O(N \log N)$ 复杂度精确求解带非周期壁面边界的离散泊松方程：

$$
-\Delta_h \phi = f \qquad \bigl(f = \text{rhs} \in \mathbb{R}^{B \times H \times W}\;\text{或}\;\mathbb{R}^{B \times D \times H \times W}\bigr)
$$

其中 $-\Delta_h$ 为标准二阶中心差分 5 点（2D）/ 7 点（3D）负拉普拉斯算子：

1. **齐次 Neumann 边界**（`bc_type = "neumann"`，单元中心网格鬼点对称 $\phi_{-1}=\phi_0,\;\phi_{N}=\phi_{N-1}$）：
   - 各轴施加正交 **DCT-II** 变换得到 $\hat{f} = \mathcal{C}_2(f)$；
   - 特征值为 $\lambda_{\mathbf{k}} = \sum_{d} \frac{4}{h^2}\sin^2\!\left(\frac{\pi k_d}{2 N_d}\right)$（$k_d = 0, \dots, N_d - 1$）；
   - 零频模态 $\mathbf{k} = \mathbf{0}$ 处 $\lambda_{\mathbf{0}} = 0$，施加零均值规范 $\hat{\phi}_{\mathbf{0}} = 0$，其余模态 $\hat{\phi}_{\mathbf{k}} = \hat{f}_{\mathbf{k}} / \lambda_{\mathbf{k}}$；
   - 各轴施加正交 **IDCT-II（DCT-III）** 还原 $\phi = \mathcal{C}_2^{-1}(\hat{\phi})$。

2. **齐次 Dirichlet 边界**（`bc_type = "dirichlet"`，边界值 $\phi_{-1}=\phi_{N}=0$）：
   - 各轴施加正交自逆 **DST-I** 变换得到 $\hat{f} = \mathcal{S}_1(f)$；
   - 特征值为 $\lambda_{\mathbf{k}} = \sum_{d} \frac{4}{h^2}\sin^2\!\left(\frac{\pi (k_d + 1)}{2 (N_d + 1)}\right) > 0$（所有模态严格正定）；
   - 频域相除 $\hat{\phi}_{\mathbf{k}} = \hat{f}_{\mathbf{k}} / \lambda_{\mathbf{k}}$，再施加正交 **DST-I** 还原 $\phi = \mathcal{S}_1(\hat{\phi})$。

## 契约与优化提示
- 支持 2D `[B, H, W]` 与 3D `[B, D, H, W]` 实数输入，自动按张量维度区分 2D / 3D。
- **性能与内存优势**：实数 DCT/DST 仅需一半有效显存且无复数通道开销；将末轴变换、特征值缩放与逆变换在片上融合可减少 2D/3D 全局访存次数。
- 需支持对 `rhs` 的反向传播梯度（解算算子自伴对称）。
