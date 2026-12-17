# `M2-L3-02`: `batched_jacobian_autodiff`

- **主分类 / 级别**：`M2_Autodiff_PDE_PINN` / `L3`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：DeepXDE (*Lu et al., SIAM Review 2021*)、SciKernelBench (*AI4Physics@ICML 2026*)、`pytorch/pytorch#176077`

## 数学定义

给定 $L$ 层全连接矢量场网络 $u_\theta: \mathbb{R}^{D_{\text{in}}} \to \mathbb{R}^{D_{\text{out}}}$（由打包参数 $W_{\text{in}} \in \mathbb{R}^{H \times D_{\text{in}}}, b_{\text{in}} \in \mathbb{R}^{H}$、隐藏层 $W_{\text{hid}} \in \mathbb{R}^{L_{\text{hid}} \times H \times H}, b_{\text{hid}} \in \mathbb{R}^{L_{\text{hid}} \times H}$、输出层 $W_{\text{out}} \in \mathbb{R}^{D_{\text{out}} \times H}, b_{\text{out}} \in \mathbb{R}^{D_{\text{out}}}$ 与光滑激活 $\sigma \in \{\text{tanh}, \text{sin}\}$ 定义），对批量空间坐标 $X \in \mathbb{R}^{N \times D_{\text{in}}}$ 同步计算矢量场值 $u_\theta(X) \in \mathbb{R}^{N \times D_{\text{out}}}$ 与完整批量雅可比矩阵：

$$
J_{n, i, j} = \frac{\partial u_{\theta, i}(x_n)}{\partial x_{n, j}}, \qquad J \in \mathbb{R}^{N \times D_{\text{out}} \times D_{\text{in}}}
$$

## 契约与优化提示
- 适用于连续介质力学变形梯度、多变量耦合流体/等离子体与电磁矢量场 PDE 的一阶空间全导数底座。
- **核心痛点**：PyTorch `vmap + jacrev` 与 `torch.compile` 组合常触发编译失败或产生大量小 Kernel；沿 MLP 隐藏层解析前向传播雅可比 $J^{(l)} = \sigma'(z^{(l)}) \odot (W^{(l)} J^{(l-1)})$ 可在单次融合 Pass 中消除 `autograd.grad` 循环开销。
- 支持对网络权重 `(w_in, b_in, w_hid, b_hid, w_out, b_out)` 的反向梯度传播。
