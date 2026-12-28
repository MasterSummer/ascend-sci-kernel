# `M3-L3-05`: `se3_so3_lie_group_exp_log`

- **主分类 / 级别**：`M3_Equivariant_Tensor` / `L3`（v1.1 源码落地）
- **来源模型与代表工作**：`pypose/pypose` (`se3_Exp`, `SE3_Log`, `so3_Exp`, `SO3_Log`, `so3_Jl`, `so3_Jl_inv`, `SE3_Matrix`, *Wang et al., CVPR 2023*)、SE(3)-Diffusion / FrameDiff / AlphaFold2 刚体框架、机器人 SLAM 位姿优化

## 数学定义

严格遵循 **`pypose/pypose`** (`pypose/lietensor/operation.py` 与 `pypose/lietensor/basics.py`) 约定实现批量 **$SO(3)$ 与 $SE(3)$ 李群-李代数指数映射（`Exp`）、对数映射（`Log`）及 $4 \times 4$ 齐次变换矩阵转换**：

- 李代数约定：$\mathfrak{so}(3)$ 旋转向量 $\boldsymbol{\phi} \in \mathbb{R}^3$，$\mathfrak{se}(3)$ 螺旋向量 $\boldsymbol{\xi} = [\boldsymbol{\tau}, \boldsymbol{\phi}] \in \mathbb{R}^6$（平移切向量在前，旋转向量在后）。
- 李群约定：$SO(3)$ 单位四元数 $\mathbf{q} = [q_x, q_y, q_z, q_w] \in \mathbb{R}^4$（`xyzw`），$SE(3)$ 位姿 $\mathbf{X} = [\mathbf{t}, \mathbf{q}] \in \mathbb{R}^7$。

1. **Taylor 稳定的 $SO(3)$ 指数与左雅可比矩阵**（$\theta = \|\boldsymbol{\phi}\|_2$，$K = [\boldsymbol{\phi}]_\times$，小角阈值 $\theta \le \varepsilon^{1/4}$ 采用截断 Taylor 展开以消除 $0/0$ 奇异与大数相消）：
   $$
   \mathrm{Exp}_{SO(3)}(\boldsymbol{\phi}) = \left[\frac{\sin(\theta/2)}{\theta}\boldsymbol{\phi},\; \cos(\theta/2)\right], \qquad
   J_l(\boldsymbol{\phi}) = I + \frac{1-\cos\theta}{\theta^2} K + \frac{\theta - \sin\theta}{\theta^3} K^2
   $$
   $$
   \mathrm{Exp}_{SE(3)}([\boldsymbol{\tau}, \boldsymbol{\phi}]) = \left[J_l(\boldsymbol{\phi})\,\boldsymbol{\tau},\; \mathrm{Exp}_{SO(3)}(\boldsymbol{\phi})\right]
   $$
2. **Taylor 稳定的 $SO(3)$ 对数与左雅可比逆矩阵**（$\mathbf{q} = [\mathbf{v}, w]$，$v = \|\mathbf{v}\|_2$）：
   $$
   \mathrm{Log}_{SO(3)}(\mathbf{q}) =
   \begin{cases}
   \dfrac{2\arctan(v / w)}{v}\,\mathbf{v}, & v > \varepsilon^{1/4},\; |w| > \varepsilon \\
   \dfrac{\operatorname{pm}(w)\,\pi}{v}\,\mathbf{v}, & v > \varepsilon^{1/4},\; |w| \le \varepsilon \\
   2\left(\dfrac{1}{w} - \dfrac{v^2}{3w^3}\right)\mathbf{v}, & v \le \varepsilon^{1/4}
   \end{cases}
   $$
   $$
   J_l^{-1}(\boldsymbol{\phi}) = I - \tfrac{1}{2} K + \frac{1 - \tfrac{\theta}{2}\cot(\theta/2)}{\theta^2} K^2, \qquad
   \mathrm{Log}_{SE(3)}([\mathbf{t}, \mathbf{q}]) = \left[J_l^{-1}(\boldsymbol{\phi})\,\mathbf{t},\; \boldsymbol{\phi}\right]
   $$
3. **四元数到旋转/刚体齐次矩阵**（`SO3_Matrix` / `SE3_Matrix`）：
   $$
   R(\mathbf{q}) = 2 w (w I + [\mathbf{v}]_\times) - I + 2 \mathbf{v}\mathbf{v}^\top, \qquad
   T(\mathbf{X}) = \begin{bmatrix} R(\mathbf{q}) & \mathbf{t} \\ \mathbf{0}^\top & 1 \end{bmatrix} \in \mathbb{R}^{4 \times 4}
   $$

## 契约与优化提示
- 支持四种模式 `mode` $\in \{\text{"se3\_exp"}, \text{"se3\_log"}, \text{"so3\_exp"}, \text{"so3\_log"}\}$ 与任意前导批维 `(*, D_in)`，统一返回 `(out, matrix)`（其中 `matrix` 为 `(*, 4, 4)` 齐次矩阵）。
- 严格满足矩阵指数恒等式 $T(\mathrm{Exp}_{SE(3)}(\boldsymbol{\xi})) = \exp([\boldsymbol{\xi}]^\wedge)$、主分支可逆性 $\mathrm{Log}(\mathrm{Exp}(\boldsymbol{\xi})) = \boldsymbol{\xi}$（$\|\boldsymbol{\phi}\| < \pi$）及正交性 $R^\top R = I, \det R = 1$。
- 全分支均可用无分支 `where` 掩码向量化融合在单次片上寄存器 Pass 内完成，避免多阶段小张量 HBM 写回。
