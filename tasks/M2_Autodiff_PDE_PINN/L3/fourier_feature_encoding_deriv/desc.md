# `M2-L3-08`: `fourier_feature_encoding_deriv`

- **主分类 / 级别**：`M2_Autodiff_PDE_PINN` / `L3`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：Fourier Features (*Tancik et al., NeurIPS 2020*)、Multi-Scale Fourier PINN (*Wang et al., CMAME 2021*)、PhysicsNeMo、DeepXDE

## 数学定义

多尺度傅里叶特征编码前端及其解析一阶/二阶空间导数单 Pass 融合算子。给定空间坐标 $X \in \mathbb{R}^{N \times D}$、随机/多尺度频率矩阵 $B \in \mathbb{R}^{M \times D}$ 与频率缩放因子 $s = \text{scale}$，记缩放频率矩阵 $W = s B \in \mathbb{R}^{M \times D}$、相位 $\Theta = X W^\top \in \mathbb{R}^{N \times M}$，同步计算：

1. **傅里叶特征编码**：
   $$
   \gamma(x) = \big[\cos(\Theta),\; \sin(\Theta)\big] \in \mathbb{R}^{N \times 2M}
   $$
2. **一阶空间雅可比导数**：
   $$
   \frac{\partial \cos(\Theta_{n, m})}{\partial x_{n, d}} = -\sin(\Theta_{n, m}) W_{m, d}, \qquad
   \frac{\partial \sin(\Theta_{n, m})}{\partial x_{n, d}} = \cos(\Theta_{n, m}) W_{m, d}
   $$
   拼接为 $\nabla_x \gamma \in \mathbb{R}^{N \times 2M \times D}$。
3. **二阶空间拉普拉斯（对角 Hessian 迹）**：
   $$
   \Delta_x \gamma_{n, m} = -\|W_m\|_2^2\, \gamma_{n, m} \in \mathbb{R}^{N \times 2M}
   $$

## 契约与优化提示
- 一次 `sincos` 向量化计算即可复用生成特征值、一阶雅可比与二阶拉普拉斯，完全避免在 PINN 前向/反向中重复计算三角函数与构建高阶 Autograd 图。
- 支持对坐标 `x` 与可学习频率矩阵 `B` 的反向梯度传播。
