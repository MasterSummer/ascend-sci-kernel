# `M4-L4-07`: `spherical_neighborhood_attention_s2`

- **主分类 / 级别**：`M4_HighDim_SciAttention` / `L4`
- **来源模型与代表工作**：`NVIDIA/torch-harmonics`（`torch_harmonics/attention/neighborhood_attention.py` :: `NeighborhoodAttentionS2`、`torch_harmonics/attention/kernels_torch/attention_regular_torch.py` :: `_neighborhood_s2_attention_regular_fwd_torch`、`torch_harmonics/neighborhood.py` :: `precompute_neighborhood_arcs_s2`、`torch_harmonics/quadrature.py` :: `clenshaw_curtiss_weights`，*Bonev et al., 2025*），全球气象与地球系统神经算子球面测地局部注意力核心算子

## 数学定义

与上游 `NVIDIA/torch-harmonics` 规则球面网格测地邻域自注意力（`NeighborhoodAttentionS2` + `_neighborhood_s2_attention_regular_torch`）1:1 对齐的纯 PyTorch 实现。给定规则等角（Clenshaw-Curtis）球面网格上的查询 $Q \in \mathbb{R}^{B \times H \times \text{Lat}_{\text{out}} \times \text{Lon}_{\text{out}} \times D_k}$、键 $K \in \mathbb{R}^{B \times H \times \text{Lat}_{\text{in}} \times \text{Lon}_{\text{in}} \times D_k}$、值 $V \in \mathbb{R}^{B \times H \times \text{Lat}_{\text{in}} \times \text{Lon}_{\text{in}} \times D_v}$（满足 $\text{Lon}_{\text{in}} \bmod \text{Lon}_{\text{out}} = 0$，经度步幅 $p = \text{Lon}_{\text{in}} / \text{Lon}_{\text{out}}$）、输入纬圈球面积分求积权重 $w \in \mathbb{R}^{\text{Lat}_{\text{in}}}$（每点权重 $w_i = \frac{2\pi}{\text{Lon}_{\text{in}}} w_{\theta, i}$）以及折叠经度后的 CSR 测地邻域模板 `(col_idx, row_off)`：

1. **球面测地圆盘邻域定义**（`precompute_neighborhood_arcs_s2(fold_longitude=True)`）：
   对输出纬圈 $h_o$（余纬 $\theta_o$，参考经度 $\phi_o = 0$）与输入纬圈 $h_i$（余纬 $\theta_i$），球面大圆距离满足 $d((\theta_o, 0), (\theta_i, \phi)) \le r = \min((1 + 10^{-3})\theta_{\text{cutoff}}, \pi)$ 的经度区间半角为
   $$
   \cos\Delta_{h_o, h_i} = \frac{\cos r - \cos\theta_o \cos\theta_i}{\sin\theta_o \sin\theta_i}
   $$
   极点（$|\sin\theta_o\sin\theta_i| < 10^{-14}$）或 $\cos\Delta \le -1 + 10^{-12}$ 时覆盖整条纬圈；否则在经度环上做周期卷绕截取连续弧段，展开为 CSR 列索引 $\text{col\_idx}[e] = h_i \cdot \text{Lon}_{\text{in}} + w_{i,\text{ref}}$。
2. **周期经度卷绕收集与球面求积加权 Softmax 注意力**：
   对任意输出格点 $(h_o, w_o)$ 及第 $e \in [\text{row\_off}[h_o], \text{row\_off}[h_o + 1])$ 个邻域点，周期经度平移得输入坐标：
   $$
   h_i = \lfloor \text{col\_idx}[e] / \text{Lon}_{\text{in}} \rfloor, \qquad
   w_i = \bigl((\text{col\_idx}[e] \bmod \text{Lon}_{\text{in}}) + p \cdot w_o\bigr) \bmod \text{Lon}_{\text{in}}
   $$
   记缩放查询 $\tilde{Q} = s \cdot Q$（默认 $s = D_k^{-1/2}$），局部打分 $a_e = \langle \tilde{Q}_{b,h,h_o,w_o},\; K_{b,h,h_i,w_i} \rangle$，球面求积加权归一化注意力输出为：
   $$
   \alpha_e = w_{h_i}\,\exp\!\bigl(a_e - \max_{e'} a_{e'}\bigr), \qquad
   \text{out}_{b,h,h_o,w_o} = \frac{\sum_e \alpha_e\,V_{b,h,h_i,w_i}}{\sum_e \alpha_e}
   $$
   （若某纬圈邻域为空或分母为零，输出置 $0$，与上游 `_reciprocal_or_zero` 一致）。

## 契约与优化提示
- 支持自注意力（$\text{Lat}_{\text{in}} = \text{Lat}_{\text{out}}, \text{Lon}_{\text{in}} = \text{Lon}_{\text{out}}, p=1$）与球面下采样注意力（$\text{Lon}_{\text{in}} = p \cdot \text{Lon}_{\text{out}}$）。
- 按输出纬圈向量化并行处理全部 `(B, H, Lon_out, K_ho)` 邻域点积与加权聚合，无需经度双层循环；最大张量秩 5，无原地写入，支持对 `q`、`k`、`v`、`ring_weights` 的自动微分。
