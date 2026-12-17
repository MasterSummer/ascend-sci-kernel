# `M4-L4-04`: `atom_local_window_attention`

- **主分类 / 级别**：`M4_HighDim_SciAttention` / `L4`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：AlphaFold 3 (*Abramson et al., Nature 2024*, Algorithm 5 & 7 `AtomAttentionEncoder`/`Decoder`)、Boltz-1/2、Protenix

## 数学定义

全原子生物分子结构预测（涵盖蛋白、核酸、共价配体与金属离子）的**分块重叠局部窗口交叉注意力**：将 $N_{\text{atoms}}$ 个原子按查询块大小 $W_q$（如 32）划分为 $N_{\text{blk}} = \lceil N_{\text{atoms}} / W_q \rceil$ 块，每块查询原子仅关注以其为中心的局部键/值窗口 $W_{kv}$（如 128，$W_{kv} \ge W_q$），并注入局部 2D 原子对偏置与 Sigmoid 输出门控，将全原子复杂度由 $O(N_{\text{atoms}}^2)$ 降至线性 $O(N_{\text{atoms}} W_{kv})$。

给定输入：
- 原子级查询、键、值与输出门控 $Q, K, V, G \in \mathbb{R}^{B \times N_{\text{atoms}} \times H \times D}$；
- 分块局部原子对注意力偏置 $B_{\text{pair}} \in \mathbb{R}^{B \times N_{\text{blk}} \times H \times W_q \times W_{kv}}$；
- 二值原子有效掩码 $m \in \{0, 1\}^{B \times N_{\text{atoms}}}$；
- 属性：查询窗口大小 `w_q`（默认 `32`）、键值窗口大小 `w_kv`（默认 `128`，$W_{kv} \ge W_q$）、缩放系数 `scale`（`<= 0` 时自动取 $1/\sqrt{D}$）。

计算公式：
令 $N_{\text{blk}} = \lceil N_{\text{atoms}} / W_q \rceil$，左晕边 $\text{pad}_L = \lfloor (W_{kv} - W_q) / 2 \rfloor$。
对第 $m \in [0, N_{\text{blk}})$ 块内局部查询位置 $u \in [0, W_q)$（对应全局原子 $i = m W_q + u$）和局部键位置 $v \in [0, W_{kv})$（对应全局原子 $j = m W_q + v - \text{pad}_L$）：
$$S_{b,m,h,u,v} = \text{scale} \cdot \langle Q_{b,i,h}, K_{b,j,h} \rangle + B_{\text{pair}, b,m,h,u,v}$$
当键索引越界（$j < 0$ 或 $j \ge N_{\text{atoms}}$）或 $m_{b,j} < 0.5$ 时屏蔽该键，执行安全掩码 Softmax：
$$O_{b,i,h} = m_{b,i} \cdot \sigma(G_{b,i,h}) \odot \sum_{v=0}^{W_{kv}-1} P_{b,m,h,u,v}\, V_{b,j,h}$$

## 契约与优化提示
- 支持 $N_{\text{atoms}}$ 不被 $W_q$ 整除的任意全原子长度，尾部填充与边界越界键自动屏蔽且不产生 `NaN`。
- 与全局带状掩码致密注意力在数学上完全等价，片上滑窗加载 $K, V$ 可彻底避免数万原子级别 OOM。
