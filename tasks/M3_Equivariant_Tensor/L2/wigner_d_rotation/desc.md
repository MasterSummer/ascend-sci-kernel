# `M3-L2-02`: `wigner_d_rotation`

- **主分类 / 级别**：`M3_Equivariant_Tensor` / `L2`（P1，昇腾挑战 Batch2）
- **来源模型与代表工作**：eSCN (*Passaro & Zitnick, ICML 2023*)、EquiformerV2 (*Liao et al., ICLR 2024*)、Meta FAIRChem UMA (*2025*)

## 数学定义

在 $SO(2)$ 降阶等变图网络（eSCN / EquiformerV2 / UMA）中，每条边 $e \in \{0, \dots, E-1\}$ 均关联一个局部坐标旋转矩阵 $R_e \in SO(3)$（将边方向对齐至局部 $z$ 轴）。本算子动态构造与实球谐基一致的块对角实 **Wigner-D 不可约表示矩阵** $D^{(l)}(R_e) \in SO(2l+1)$（$l = 0, \dots, L_{\max}$），并作用于球张量特征 $X \in \mathbb{R}^{E \times (L_{\max}+1)^2 \times C}$：

$$
Y_{e, l, m, c} =
\begin{cases}
\sum_{m'=-l}^{l} D^{(l)}_{m, m'}(R_e) \, X_{e, l, m', c}, & \text{inverse}=\text{False} \\
\sum_{m'=-l}^{l} D^{(l)}_{m', m}(R_e) \, X_{e, l, m', c}, & \text{inverse}=\text{True}
\end{cases}
$$

采用 **Pinchon-Hoggan / ZYZ 因子分解**高效计算实 Wigner-D 作用：
将任意 $R \in SO(3)$ 分解为 $R = R_z(\alpha) R_y(\beta) R_z(\gamma)$（包含 $\beta \in \{0, \pi\}$ 万向节锁平滑分支，且通过 Chebyshev 递推直接由矩阵元素构造 $(\cos m\theta, \sin m\theta)$，无需三角函数调用），利用恒等式 $R_y(\beta) = R_x(-\pi/2) R_z(\beta) R_x(\pi/2)$ 得到：
$$
D^{(l)}(R) = D_z^{(l)}(\alpha) \, J^{(l)} \, D_z^{(l)}(\beta) \, (J^{(l)})^T \, D_z^{(l)}(\gamma)
$$
其中：
- $J^{(l)} = D_x^{(l)}(-\pi/2) \in O(2l+1)$ 为固定常量正交矩阵；
- $D_z^{(l)}(\theta)$ 仅在每对 $(-m, +m)$ 分量上执行 $2 \times 2$ 平面旋转（$O(l)$ 复杂度）：
  $$
  \begin{pmatrix} y_{-m} \\ y_{+m} \end{pmatrix} =
  \begin{pmatrix} \cos(m\theta) & \sin(m\theta) \\ -\sin(m\theta) & \cos(m\theta) \end{pmatrix}
  \begin{pmatrix} x_{-m} \\ x_{+m} \end{pmatrix}, \qquad y_0 = x_0
  $$

## 契约与优化提示
- 输入 `rot_mat` 为满足 $R^T R = I, \det(R) = +1$ 的 $SO(3)$ 旋转矩阵；支持 $1 \le L_{\max} \le 6$。
- 与 `M3-L2-01` (`spherical_harmonics_3d`) 严格共享同一实球谐基约定，满足 $Y_l(R\hat{\mathbf{r}}) = D^{(l)}(R) Y_l(\hat{\mathbf{r}})$。
- 严格满足群同态 $D(R_1 R_2) = D(R_1) D(R_2)$ 与正交性 $D(R)^T = D(R^{-1})$。
- 将三步 $D_z$ 平面旋转与两步小矩阵常系数乘 $J^{(l)}$ 融合在片上寄存器/UB 中，可显著降低高阶 $L \ge 4$ 的 Launch 开销与 HBM 读写。
