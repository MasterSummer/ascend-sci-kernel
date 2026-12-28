# `M5-L4-03`: `chunked_gno_integral_transform`

- **主分类 / 级别**：`M5_Mesh_Particle_Sparse` / `L4`
- **来源模型与代表工作**：`neuraloperator/neuraloperator` (*Li et al., NeurIPS 2023 GINO / GNO*; commit `a6648eeeb60fe0837f2d7d021517a945a159a0c8`, issues `#726` / `#740`)

## 数学定义

在图神经算子（Graph Neural Operator, GNO / GINO）中，给定源网格点坐标 $y \in \mathbb{R}^{N \times d_y}$、目标查询点坐标 $x \in \mathbb{R}^{M \times d_x}$、源网格输入函数 $f_y \in \mathbb{R}^{N \times C_{\text{in}}}$、CSR 格式邻域图 $(\text{neighbors\_index} \in \mathbb{Z}^{E}, \text{neighbors\_row\_splits} \in \mathbb{Z}^{M+1})$、可选边求积权重 $w \in \mathbb{R}^{E}$ 以及参数化核函数 $\kappa_\theta$ 的两层通道 MLP（$W_1, b_1, W_2, b_2$，激活函数 GELU），计算分块流式核积分变换（与 `neuralop/layers/integral_transform.py` `IntegralTransform.forward` 逐行数学等价，同时通过按边分块 `chunk_size` 避免 $O(E \cdot H)$ 显存 OOM）：

对目标节点 $i \in \{0, \dots, M-1\}$ 的 CSR 邻域边集合 $\mathcal{E}(i) = [\text{splits}[i],\, \text{splits}[i+1])$ 及每条边 $e \in \mathcal{E}(i)$ 对应的源点 $j = \text{neighbors\_index}[e]$：

1. **边特征拼接**：
   - `linear` / `linear_kernelonly`：$z_e = [y_j,\, x_i] \in \mathbb{R}^{d_y + d_x}$
   - `nonlinear` / `nonlinear_kernelonly`：$z_e = [y_j,\, x_i,\, f_y[j]] \in \mathbb{R}^{d_y + d_x + C_{\text{in}}}$
2. **两层 GELU 通道 MLP 核评估**：
   $$\kappa_e = W_2\,\operatorname{GELU}(W_1 z_e + b_1) + b_2 \in \mathbb{R}^{C_{\text{out}}}$$
3. **函数调制与求积加权**：
   $$m_e = \begin{cases}\kappa_e \odot f_y[j], & \text{transform\_type} \in \{\text{linear}, \text{nonlinear}\}, \\ \kappa_e, & \text{transform\_type} \in \{\text{linear\_kernelonly}, \text{nonlinear\_kernelonly}\}.\end{cases}$$
   若 `use_weights = True`，执行 $m_e \leftarrow m_e \cdot w_e$ 并强制归约为求和（与上游 `integral_transform.py` 第 213 行一致）。
4. **CSR 分段归约（按边分块流式累加）**：
   $$\text{out}[i] = \frac{1}{s_i}\sum_{e \in \mathcal{E}(i)} m_e, \qquad s_i = \begin{cases}\max(|\mathcal{E}(i)|, 1), & \text{reduction} = \text{mean} \land \neg\text{use\_weights}, \\ 1, & \text{otherwise.}\end{cases}$$
   空邻域节点（$|\mathcal{E}(i)| = 0$）输出严格为 $\mathbf{0}$。

## 契约与物理性质
- **分块无关性**：输出严格独立于 `chunk_size` 取值（在 FP64 下与全量 `IntegralTransform.forward` 误差 $< 10^{-13}$）。
- **四类 GNO 核变换全覆盖**：完整支持 `linear`、`linear_kernelonly`、`nonlinear`、`nonlinear_kernelonly` 以及有/无求积权重与 `sum`/`mean` 归约。
- **硬件优化提示**：在 NPU/GPU 上可将边 gather + 2-layer GEMM/GELU + CSR segment reduce 融合为边分块流水线微核，消除海量边中间张量 `[E, H]` 的 HBM 落盘（对应 `neuraloperator#726` / `#740`）。
