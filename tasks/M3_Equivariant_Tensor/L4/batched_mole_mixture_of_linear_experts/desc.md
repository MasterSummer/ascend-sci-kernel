# `M3-L4-05`: `batched_mole_mixture_of_linear_experts`

- **主分类 / 级别**：`M3_Equivariant_Tensor` / `L4`（v1.1 源码落地）
- **来源模型与代表工作**：`facebookresearch/fairchem` (`UMA` — Universal Models for Atoms, `MOLE.forward` / `MOLEDGL.forward`, `fairchem#2305`, *Wood et al., Meta FAIR Chemistry 2025*)

## 数学定义

严格遵循 **`facebookresearch/fairchem`** (`packages/fairchem-core/src/fairchem/core/models/uma/nn/mole.py`: `MOLE.forward`, `MOLEDGL.forward`, `_softmax`, `_pnorm`) 实现通用原子势模型 **UMA** 的核心条件路由层——**变长批量线性专家混合（Batched Mixture of Linear Experts, MoLE）**。

与传统逐 token 稀疏路由 MoE 不同，MoLE 在系统（分子/晶体构型）粒度合并 $E$ 个线性专家权重，随后对属于各变长系统的原子特征执行分组矩阵乘（Segmented GEMM）：

1. **可选系统级路由系数归一化**（`routing_norm`）：
   - `"none"`：直接使用输入系数 $\tilde{\alpha} = \alpha \in \mathbb{R}^{B_{\text{sys}} \times E}$；
   - `"softmax"`（`mole._softmax`）：$\tilde{\alpha}_{s, e} = \operatorname{softmax}_e(\alpha_{s, :}) + 0.005$；
   - `"pnorm"`（`mole._pnorm`）：$\tilde{\alpha}_{s, :} = \dfrac{|\alpha_{s, :}| + 2 / B_{\text{sys}}}{\||\alpha_{s, :}| + 2 / B_{\text{sys}}\|_1}$。
2. **系统专属线性权重合并**：
   $$
   W^{(s)}_{o, i} = \sum_{e=0}^{E-1} \tilde{\alpha}_{s, e}\, W_{e, o, i}, \qquad s \in \{0, \dots, B_{\text{sys}}-1\}
   $$
   对应 `torch.einsum("eoi,be->boi", weights, coeffs)`，形状 $[B_{\text{sys}}, C_{\text{out}}, C_{\text{in}}]$。
3. **变长批量原子特征线性投影**：
   对每个原子 $n \in \{0, \dots, N_{\text{total}}-1\}$ 及其所属系统索引 $s = \text{batch\_idx}[n]$：
   $$
   y_{n, o} = \sum_{i=0}^{C_{\text{in}}-1} x_{n, i}\, W^{(s)}_{o, i} + \mathbb{I}[\text{use\_bias}]\, b_o
   $$
   当 `batch_idx` 按系统连续排列时，等价于 `MOLEDGL` 中的 `segment_mm(x, W, mole_sizes)`；同时支持任意乱序 `batch_idx`。

## 契约与优化提示
- 要求 `x.shape == [N_total, C_in]`、`weights.shape == [E, C_out, C_in]`、`alpha.shape == [B_sys, E]`、`batch_idx.shape == [N_total]`（取值 $0 \le \text{batch\_idx}[n] < B_{\text{sys}}$）、`bias.shape == [C_out]`。
- 在昇腾/GPU 上，`MOLE.forward` 的原生 Python 分段循环在小系统高 batch 场景（`fairchem#2305`）下受限于高频 kernel launch 开销；融合实现可采用 Grouped GEMM / `segment_mm` 将全部变长系统的权重合并与矩阵乘打包至单次设备调度。
