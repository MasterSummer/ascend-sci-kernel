# `M4-L3-06`: `hyena_short_long_gated_conv`

- **主分类 / 级别**：`M4_HighDim_SciAttention` / `L3`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：HazyResearch Safari (`HazyResearch/safari`, `standalone_hyena.py` :: `HyenaOperator` / `fftconv`, *Poli et al., ICML 2023*)、HyenaDNA、StripedHyena 2、Evo 2

## 数学定义

长序列/基因组大模型核心门控短-长卷积融合块，严格对齐 `HazyResearch/safari` `standalone_hyena.py`（order=2 `HyenaOperator` + `fftconv`）：对三路投影流 $(q, k, v)$ 执行 **PyTorch `Conv1d(padding=K_s-1)` 因果短深度卷积（含偏置）**、**前置逐元素门控**、**长度 $2L$ 的 `rfft`/`irfft(norm='forward')` 因果长卷积 + 跳跃连接**以及**后置逐元素门控**，全过程严格保持**自回归因果性**。

给定输入：
- 外门控、内门控、值三路序列流 $q, k, v \in \mathbb{R}^{B \times D \times L}$（对应 `HyenaOperator` 中的 $x_0, x_1, v$）；
- 三路因果短深度卷积核 $W_s \in \mathbb{R}^{3 \times D \times K_s}$ 与偏置 $b_s \in \mathbb{R}^{3 \times D}$（标准 PyTorch `Conv1d` 权重布局）；
- 因果长深度卷积核 $h \in \mathbb{R}^{D \times L}$ 与对角跳跃连接权重 $d_{\text{skip}} \in \mathbb{R}^{D}$；
- 属性 `use_short_conv`：布尔值，控制是否对 $(q, k, v)$ 施加因果短深度卷积（默认 `True`）。

计算公式：
1. **三路因果短深度卷积**（当 `use_short_conv=True` 时，对应 `nn.Conv1d(3D, 3D, K_s, padding=K_s-1, groups=3D)(cat(q,k,v))[..., :L]`）：
   $$\tilde{x}^{(m)}_{b,d,t} = b_{s,m,d} + \sum_{j=0}^{K_s-1} W_{s,m,d,j}\, x^{(m)}_{b,d,t-(K_s-1-j)},\quad m \in \{0, 1, 2\}$$
   负时刻索引补零；否则恒等映射 $\tilde{q}=q,\tilde{k}=k,\tilde{v}=v$。
2. **前置门控**：$u_{b,d,t} = \tilde{v}_{b,d,t} \cdot \tilde{k}_{b,d,t}$。
3. **因果长深度卷积 + 对角跳跃连接（`fftconv`，`fft_size = 2 * L`）**：
   $$k_f = \frac{\mathrm{rfft}(h, n=2L)}{2L},\quad u_f = \mathrm{rfft}(u, n=2L),\quad y = \mathrm{irfft}(u_f \cdot k_f, n=2L, \text{norm='forward'})[\dots, :L]$$
   $$z_{b,d,t} = y_{b,d,t} + d_{\text{skip}, d}\, u_{b,d,t}$$
4. **后置门控**：
   $$\text{out}_{b,d,t} = z_{b,d,t} \cdot \tilde{q}_{b,d,t}$$

## 契约与优化提示
- 严格满足因果性：时刻 $t$ 的输出仅依赖于 $[0, t]$ 的输入，任何未来时刻 $t' > t$ 的扰动不得影响 $\text{out}_{:,:,t}$。
- 融合短卷积、前置门控、长 FFT 卷积与后置门控可避免超长基因组序列（$L \ge 64\text{k}$）多份中间流写回 HBM。
