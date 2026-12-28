# `M4-L3-07`: `enformer_relpos_dna_attention`

- **主分类 / 级别**：`M4_HighDim_SciAttention` / `L3`
- **来源模型与代表工作**：`lucidrains/enformer-pytorch`（`enformer_pytorch/modeling_enformer.py` 中 `Attention.forward`、`get_positional_embed`、`relative_shift`，*Avsec et al., Nature Methods 2021*），基因表达调控长序列 DNA Transformer（Enformer）核心多基函数相对位置多头自注意力算子

## 数学定义

与上游 `lucidrains/enformer-pytorch`（`modeling_enformer.py`）逐行对齐的 Enformer 多基函数相对位置自注意力层（确定性前向路径，`dropout=0`）：

1. **Q / K / V 线性投影与缩放**：
   给定序列特征 $x \in \mathbb{R}^{B \times N \times D_{\text{in}}}$ 与投影权重 $W_Q, W_K \in \mathbb{R}^{(H D_k) \times D_{\text{in}}}$、$W_V \in \mathbb{R}^{(H D_v) \times D_{\text{in}}}$：
   $$
   Q = \frac{1}{\sqrt{D_k}} \operatorname{reshape}(x W_Q^\top,\; [B, H, N, D_k]), \quad
   K = \operatorname{reshape}(x W_K^\top,\; [B, H, N, D_k]), \quad
   V = \operatorname{reshape}(x W_V^\top,\; [B, H, N, D_v])
   $$
2. **内容注意力打分**（带可学习内容偏置 $u \in \mathbb{R}^{1 \times H \times 1 \times D_k}$）：
   $$
   L^{\text{content}}_{b,h,i,j} = \langle Q_{b,h,i} + u_{h},\; K_{b,h,j} \rangle
   $$
3. **三类相对距离位置基函数编码**（`get_positional_embed`，距离向量 $d = (-N+1, \dots, N-1) \in \mathbb{Z}^{2N-1}$，特征数 $R$ 须为 6 的倍数，每类基函数个数 $m = R / 6$）：
   - **指数衰减基**（`exponential`）：半衰期 $h_k = 2^{\operatorname{linspace}(h_{\min},\; \log_2 N,\; m)}$，$\phi^{\text{exp}}_{p, k} = \exp\!\bigl(-\frac{\ln 2}{h_k}|d_p|\bigr)$；
   - **中心掩码基**（`central_mask`）：宽度 $c_k = 2^{k+1} - 1$，$\phi^{\text{mask}}_{p, k} = \mathbf{1}[|d_p| < c_k]$；
   - **Gamma 概率密度基**（`gamma`）：$\mu_k = \operatorname{linspace}(N/m, N, m)$，$\sigma = N/(2m)$，浓度 $\alpha_k = (\mu_k/\sigma)^2$，速率 $\beta_k = \mu_k/\sigma^2$，计算 $\text{GammaPDF}(|d_p|; \alpha_k, \beta_k) + \varepsilon$ 并按最后一维最大值归一化。
   将三类基拼接得对称特征 $E_{\text{sym}} \in \mathbb{R}^{(2N-1) \times (R/2)}$，再与反对称特征 $\operatorname{sign}(d) \odot E_{\text{sym}}$ 拼接得 $P \in \mathbb{R}^{(2N-1) \times R}$。
4. **相对位置投影与 Toeplitz 相对移位（`relative_shift`）**：
   $$
   K^{\text{rel}} = \operatorname{reshape}(P W_{\text{rel}}^\top,\; [H, 2N-1, D_k]), \qquad
   L^{\text{rel}} = \operatorname{relative\_shift}\!\bigl(\langle Q + v,\; K^{\text{rel}} \rangle\bigr)
   $$
   其中 `relative_shift` 通过左列零填充 + reshape 移位精确提取 Toeplitz 索引 $L^{\text{rel}}_{b,h,i,j} = \tilde{L}^{\text{rel}}_{b,h,i,\, (N-1) + j - i}$。
5. **Softmax 聚合与输出投影**：
   $$
   A = \operatorname{softmax}_j(L^{\text{content}} + L^{\text{rel}}), \qquad
   \text{out} = \operatorname{reshape}(A V,\; [B, N, H D_v]) W_{\text{out}}^\top + b_{\text{out}}
   $$

## 契约与优化提示
- 须满足 $R \bmod 6 = 0$，且 `w_q`/`w_k`/`w_rel_k` 行数为 $H D_k$、`w_v` 行数为 $H D_v$、`w_out` 形状为 $[D_{\text{in}}, H D_v]$。
- 位置基函数（含 `torch.xlogy` / `torch.lgamma`）与 Softmax 在低精度输入（FP16/BF16）时自动提升至 FP32 计算以保证数值稳定，全过程无 `einops` 依赖、最大张量秩 4、支持端到端自动微分。
