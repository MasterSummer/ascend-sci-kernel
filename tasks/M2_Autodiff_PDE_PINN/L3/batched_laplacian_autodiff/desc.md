# `M2-L3-01`: `batched_laplacian_autodiff`

- **主分类 / 级别**：`M2_Autodiff_PDE_PINN` / `L3`（P0，硬核挑战 Batch2）
- **来源模型与代表工作**：PINNs (*Raissi et al., JCP 2019*)、SciKernelBench (*AI4Physics@ICML 2026*)、`pytorch/pytorch#91469`

## 数学定义

给定一个 $L$ 层全连接标量场网络 $u_\theta: \mathbb{R}^{D} \to \mathbb{R}$（由显式权重参数 $W_0 \in \mathbb{R}^{H \times D}, b_0 \in \mathbb{R}^{H}$、隐藏层 $W_k \in \mathbb{R}^{H \times H}, b_k \in \mathbb{R}^{H}$ 与输出层 $W_{\text{out}} \in \mathbb{R}^{1 \times H}, b_{\text{out}} \in \mathbb{R}^{1}$ 及光滑激活 $\sigma \in \{\text{tanh}, \text{sin}\}$ 定义），对批量空间坐标 $X \in \mathbb{R}^{N \times D}$ 计算标量值 $u_\theta(X)$ 与空间**二阶拉普拉斯算子（Hessian 迹）**：

$$
\Delta u_\theta(x) = \sum_{d=1}^{D} \frac{\partial^2 u_\theta(x)}{\partial x_d^2} \in \mathbb{R}^{N \times 1}
$$

## 契约与优化提示
- 函数式无状态接口（显式传入 `x` 与各层权重张量），天然兼容 CUDA / Triton / AscendC。
- **核心痛点**：PyTorch `torch.compile`（AOTAutograd）不支持 `create_graph=True` 双重反向，原生 Eager 会产生海量碎片小 Kernel；将前向、一阶雅可比与二阶对角导数沿层间解析融合可获得数量级加速。
- 除前向 `u` 与 `laplacian` 外，建议同时支持对网络权重 `(w_i, b_i)` 的反向梯度传播（用于真实 PINN 参数训练）。
