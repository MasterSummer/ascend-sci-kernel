# `M5-L2-02`: `dft_d3_bj_dispersion_correction`

- **主分类 / 级别**：`M5_Mesh_Particle_Sparse` / `L2`
- **来源模型与代表工作**：`dftd3/tad-dftd3` (*Grimme et al., J. Chem. Phys. 2010 / J. Comput. Chem. 2011*; `tad-dftd3` commit `d74ed3541fa07173cf1d607a11c33f8c1771e056`)

## 数学定义

给定批次中 $B$ 个分子体系的 $N$ 个原子三维坐标 $\mathbf{r} \in \mathbb{R}^{B \times N \times 3}$（Bohr）以及对称的原子对色散系数矩阵 $C_6 \in \mathbb{R}^{B \times N \times N}$、$C_8 \in \mathbb{R}^{B \times N \times N}$，在截断半径 $r_{\text{cut}} > 0$ 与 Becke-Johnson（BJ）有理阻尼参数 $(s_6, s_8, a_1, a_2)$ 下计算每原子色散能量与解析保守力：

1. **原子对距离与 BJ 截断半径**：
   $$r_{ij} = \|\mathbf{r}_i - \mathbf{r}_j\|_2, \qquad R_0^{ij} = \sqrt{\frac{C_8^{ij}}{C_6^{ij}}}, \qquad R_{\text{BJ}}^{ij} = a_1 R_0^{ij} + a_2$$
2. **Becke-Johnson 有理阻尼函数**（与 `tad_dftd3/damping/rational.py` 逐行一致）：
   $$f_{\text{damp}}^{(n)}(r_{ij}) = \frac{r_{ij}^n}{r_{ij}^n + (R_{\text{BJ}}^{ij})^n}, \qquad t_n(r_{ij}) = \frac{f_{\text{damp}}^{(n)}(r_{ij})}{r_{ij}^n} = \frac{1}{r_{ij}^n + (R_{\text{BJ}}^{ij})^n}, \quad n \in \{6, 8\}$$
   对 $i = j$、$r_{ij} > r_{\text{cut}}$ 或 $C_6^{ij} \le 0$ 的原子对置 $t_6 = t_8 = 0$。
3. **每原子两体色散能量**（与 `tad_dftd3/disp.py` `_dispersion2` 逐行一致）：
   $$E_i = -\frac{1}{2}\sum_{\substack{j \neq i \\ r_{ij} \le r_{\text{cut}}}} \Bigl(s_6 C_6^{ij}\, t_6(r_{ij}) + s_8 C_8^{ij}\, t_8(r_{ij})\Bigr), \qquad E_{\text{tot}} = \sum_{i=0}^{N-1} E_i$$
4. **解析保守力**（无 $1/r$ 奇点）：
   $$\mathbf{F}_i = -\nabla_{\mathbf{r}_i} E_{\text{tot}} = -\sum_{\substack{j \neq i \\ r_{ij} \le r_{\text{cut}}}} \Bigl(6 s_6 C_6^{ij}\, r_{ij}^4\, t_6(r_{ij})^2 + 8 s_8 C_8^{ij}\, r_{ij}^6\, t_8(r_{ij})^2\Bigr)(\mathbf{r}_i - \mathbf{r}_j)$$

## 契约与物理性质
- **保守力严格一致**：$\mathbf{F} = -\nabla_{\mathbf{r}} \sum_i E_i$，且通过二阶光滑中心差分与 `torch.autograd.gradcheck` 验证。
- **牛顿第三定律与平移/旋转等变性**：$\sum_i \mathbf{F}_i \equiv \mathbf{0}$；刚体平移不变、旋转下能量不变且力协变旋转。
- **零距离光滑性**：由于 $t_n(r) = (r^n + R_{\text{BJ}}^n)^{-1}$ 与力权重系数 $r^{n-2} t_n^2$ 均不含 $1/r$ 因子，即使在极短距离下仍严格有限无奇点。
