# `M2-L3-09`: `batched_spatial_gradient_jvp`

- **主分类 / 级别**：`M2_Autodiff_PDE_PINN` / `L3`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：PINNs (*Raissi et al., JCP 2019*)、SciKernelBench (*AI4Physics@ICML 2026*)、华为 `MindFlow`

## 数学定义

给定 $L$ 层全连接标量场网络 $u_\theta: \mathbb{R}^{D_{\text{in}}} \to \mathbb{R}$、批量空间坐标 $X \in \mathbb{R}^{N \times D_{\text{in}}}$ 及方向切向量 $V \in \mathbb{R}^{N \times D_{\text{in}}}$，单 Pass 融合计算标量场值 $u_\theta(X)$、**一阶空间梯度**与**方向导数（JVP）**：

$$
\nabla_x u_\theta(x_n) = \left(\frac{\partial u_\theta}{\partial x_{n, 0}}, \dots, \frac{\partial u_\theta}{\partial x_{n, D_{\text{in}}-1}}\right) \in \mathbb{R}^{N \times D_{\text{in}}}
$$

$$
\operatorname{JVP}(u_\theta, x_n, v_n) = v_n \cdot \nabla_x u_\theta(x_n) = \sum_{d=0}^{D_{\text{in}}-1} v_{n, d} \frac{\partial u_\theta(x_n)}{\partial x_{n, d}} \in \mathbb{R}^{N \times 1}
$$

## 契约与优化提示
- PINN 最基础的一阶物理导数原语（热通量、势能场保守力、一阶平流输运等）。
- 可通过解析前向/反向融合替代 PyTorch Autograd 建图，消除大量中间张量落盘。
- 支持对网络权重 `(w_in, b_in, w_hid, b_hid, w_out, b_out)` 的反向梯度传播。
