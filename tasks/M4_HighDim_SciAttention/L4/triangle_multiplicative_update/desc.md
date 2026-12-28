# `M4-L4-01`: `triangle_multiplicative_update`

- **主分类 / 级别**：`M4_HighDim_SciAttention` / `L4`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：OpenFold (`aqlaboratory/openfold`, `TriangleMultiplicativeUpdate`)、AlphaFold 2 (*Jumper et al., Nature 2021*, Algorithm 11 & 12)、AlphaFold 3、Boltz-1/2、Protenix

## 数学定义

结构生物学 2D 残基对表征（Pair Representation）核心三角乘法更新算子，严格对齐 OpenFold `TriangleMultiplicativeUpdate`（含全部 6 路线性层偏置），通过在三元组 $(i, j, k)$ 上执行 $O(N^3)$ 门控双线性缩并强制距离/接触几何满足三角不等式约束，支持 **Outgoing（出边）** 与 **Incoming（入边）** 两种模式。

给定输入：
- 2D 对表征 $Z \in \mathbb{R}^{B \times N \times N \times C}$ 与二值对掩码 $m \in \{0, 1\}^{B \times N \times N}$；
- 输入层归一化参数 $\gamma_{\text{in}}, \beta_{\text{in}} \in \mathbb{R}^{C}$；
- 左右投影与门控权重及偏置 $W_{a,\text{proj}}, W_{a,\text{gate}}, W_{b,\text{proj}}, W_{b,\text{gate}} \in \mathbb{R}^{C \times C_h}$，$b_{a,\text{proj}}, b_{a,\text{gate}}, b_{b,\text{proj}}, b_{b,\text{gate}} \in \mathbb{R}^{C_h}$；
- 缩并后层归一化参数 $\gamma_{\text{out}}, \beta_{\text{out}} \in \mathbb{R}^{C_h}$；
- 输出投影权重/偏置 $W_{\text{out}} \in \mathbb{R}^{C_h \times C}, b_{\text{out}} \in \mathbb{R}^{C}$ 与输出门控权重/偏置 $W_{g,\text{out}} \in \mathbb{R}^{C \times C}, b_{g,\text{out}} \in \mathbb{R}^{C}$；
- 属性 `mode`（`"outgoing"` 或 `"incoming"`）与层归一化稳定项 `eps`（默认 `1e-5`）。

计算流程：
1. **输入层归一化**：$X = \mathrm{LayerNorm}(Z;\,\gamma_{\text{in}}, \beta_{\text{in}}, \epsilon)$
2. **掩码门控左右分支**：
   $$A = \bigl(m \odot \sigma(X W_{a,\text{gate}} + b_{a,\text{gate}})\bigr) \odot (X W_{a,\text{proj}} + b_{a,\text{proj}})$$
   $$B = \bigl(m \odot \sigma(X W_{b,\text{gate}} + b_{b,\text{gate}})\bigr) \odot (X W_{b,\text{proj}} + b_{b,\text{proj}})$$
3. **$O(N^3)$ 三角缩并**：
   - `mode == "outgoing"`：$T_{b,i,j,c} = \sum_{k=0}^{N-1} A_{b,i,k,c}\, B_{b,j,k,c}$
   - `mode == "incoming"`：$T_{b,i,j,c} = \sum_{k=0}^{N-1} A_{b,k,i,c}\, B_{b,k,j,c}$
4. **输出归一化、投影与门控**：
   $$Y = \bigl(\mathrm{LayerNorm}(T;\,\gamma_{\text{out}}, \beta_{\text{out}}, \epsilon)\, W_{\text{out}} + b_{\text{out}}\bigr) \odot \sigma(X W_{g,\text{out}} + b_{g,\text{out}})$$

## 契约与优化提示
- $O(N^3)$ 缩并可重排为按隐藏通道 $C_h$ 批处理的矩阵乘（Cube / Tensor Core 友好），融合前后 LayerNorm、Sigmoid 门控与投影可显著降低 $O(B N^2 C_h)$ 中间张量 HBM 峰值显存。
- 对称输入下 `outgoing` 与 `incoming` 严格等价；一般输入下满足转置对偶性（$T_{\text{in}}(Z^T) = T_{\text{out}}(Z)$）。
