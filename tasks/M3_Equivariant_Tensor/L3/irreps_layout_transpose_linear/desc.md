# `M3-L3-02`: `irreps_layout_transpose_linear`

- **主分类 / 级别**：`M3_Equivariant_Tensor` / `L3`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：NVIDIA cuEquivariance (*2024–2025*)、MACE (*NeurIPS 2022*)、NequIP (*Nat. Commun. 2022*)

## 数学定义

在 3D 等变图网络（MACE / NequIP）中，常规 `e3nn` 将不可约表示（irreps）按 **`mul_ir`** 内存布局存储：对每个角动量阶数 $l \in \{0, \dots, L_{\max}\}$，块形状为 $[N, C_{\text{in}}, 2l+1]$ 并展平拼接为 $[N, C_{\text{in}} (L_{\max}+1)^2]$；而硬件友好的 **`ir_mul`** 布局（NVIDIA cuEquivariance）将通道维置于最内层，每阶块形状为 $[N, 2l+1, C_{\text{out}}]$ 并拼接为 $[N, (L_{\max}+1)^2 C_{\text{out}}]$，以实现合并访存与 Cube/Tensor Core 矩阵乘加速。

本算子将 **irreps 内存布局重排（`mul_ir` $\leftrightarrow$ `ir_mul`）** 与 **$SO(3)$ 等变线性通道混合层** 融合为单 Pass 计算：

1. **按 Schur 引理的等变线性映射**：不同角动量阶数 $l$ 之间不混合，同一阶数 $l$ 下所有磁量子数 $m \in \{-l, \dots, +l\}$ 共享通道权重矩阵 $W^{(l)} \in \mathbb{R}^{C_{\text{in}} \times C_{\text{out}}}$；标量偏置 $b \in \mathbb{R}^{C_{\text{out}}}$ 仅作用于 $l = 0$ 分量以严格保持 $SO(3)$ 等变性：
   $$
   Y^{(l)}_{n, m, o} = \sum_{i=0}^{C_{\text{in}}-1} X^{(l)}_{n, i, m} \, W^{(l)}_{i, o} + \delta_{l, 0} \, b_o, \qquad l = 0, \dots, L_{\max},\; m \in [-l, l]
   $$

2. **双向布局转换模式**（`layout_mode`）：
   - `"mul_ir_to_ir_mul"`：输入 `x [N, C_in * (L_max + 1)^2]` 为按 $l$ 拼接的 `[N, C_in, 2l+1]`；输出 `out [N, (L_max + 1)^2 * C_out]` 为按 $l$ 拼接的 `[N, 2l+1, C_out]`。
   - `"ir_mul_to_mul_ir"`：输入 `x [N, (L_max + 1)^2 * C_in]` 为按 $l$ 拼接的 `[N, 2l+1, C_in]`；输出 `out [N, C_out * (L_max + 1)^2]` 为按 $l$ 拼接的 `[N, C_out, 2l+1]`。

## 契约与优化提示
- 设 $D = (L_{\max} + 1)^2$，要求 `x.shape == [N, C_in * D]`、`weight.shape == [lmax + 1, C_in, C_out]`、`bias_l0.shape == [C_out]`。
- 严格满足 $SO(3)$ 等变性：$f(D(R) X) = D(R) f(X)$，且当 $W^{(l)} = I, b = 0$ 时两种模式互为严格逆变换。
- 融合实现可在读入片上分块时完成转置并直接送入 Cube GEMM，避免独立布局转置 Kernel 带来的整张量 HBM 额外读写。
