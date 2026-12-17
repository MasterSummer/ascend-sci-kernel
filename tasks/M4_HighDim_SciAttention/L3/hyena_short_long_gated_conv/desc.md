# `M4-L3-06`: `hyena_short_long_gated_conv`

- **主分类 / 级别**：`M4_HighDim_SciAttention` / `L3`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：Evo 2 (*Arc Institute / NVIDIA, Nature 2026*)、StripedHyena 2、HyenaDNA (*Nguyen et al., NeurIPS 2023*)

## 数学定义

基因组大模型（百万碱基上下文）的核心门控短-长卷积融合块：对三路投影流 $(q, k, v)$ 执行**深度可分离因果短卷积**、**前置逐元素门控**、**频域零填充因果长卷积 + 跳跃连接**以及**后置逐元素门控**，全过程严格保持**自回归因果性**。

给定输入：
- 外门控、内门控、值三路序列流 $q, k, v \in \mathbb{R}^{B \times D \times L}$；
- 三路因果短深度卷积核 $W_s \in \mathbb{R}^{3 \times D \times K_s}$（其中 $W_s[m, d, \tau]$ 为滞后 $\tau \in [0, K_s-1]$ 的因果脉冲响应系数）；
- 因果长深度卷积核 $h \in \mathbb{R}^{D \times L}$ 与对角跳跃连接权重 $d_{\text{skip}} \in \mathbb{R}^{D}$；
- 属性 `use_short_conv`：布尔值，控制是否对 $(q, k, v)$ 施加因果短深度卷积（默认 `True`）。

计算公式：
1. **三路因果短深度卷积**（当 `use_short_conv=True` 时，否则恒等映射 $\tilde{q}=q,\tilde{k}=k,\tilde{v}=v$）：
   $$\tilde{q}_{b,d,t} = \sum_{\tau=0}^{K_s-1} W_{s,0,d,\tau}\, q_{b,d,t-\tau},\quad \tilde{k}_{b,d,t} = \sum_{\tau=0}^{K_s-1} W_{s,1,d,\tau}\, k_{b,d,t-\tau},\quad \tilde{v}_{b,d,t} = \sum_{\tau=0}^{K_s-1} W_{s,2,d,\tau}\, v_{b,d,t-\tau}$$
   其中负时刻索引补零。
2. **前置门控**：$u_{b,d,t} = \tilde{k}_{b,d,t} \cdot \tilde{v}_{b,d,t}$。
3. **因果长深度卷积 + 对角跳跃连接**（通过长度 $N_{\text{fft}} = 2^{\lceil \log_2(2L-1) \rceil}$ 的零填充实数 FFT 精确计算线性因果卷积）：
   $$z_{b,d,t} = \sum_{\tau=0}^{t} h_{d,\tau}\, u_{b,d,t-\tau} + d_{\text{skip}, d}\, u_{b,d,t}$$
4. **后置门控**：
   $$y_{b,d,t} = \tilde{q}_{b,d,t} \cdot z_{b,d,t}$$

## 契约与优化提示
- 严格满足因果性：时刻 $t$ 的输出仅依赖于 $[0, t]$ 的输入，任何未来时刻 $t' > t$ 的扰动不得影响 $y_{:,:,t}$。
- 融合短卷积、前置门控、长 FFT 卷积与后置门控可避免超长基因组序列（$L \ge 64\text{k}$）多份中间流写回 HBM。
