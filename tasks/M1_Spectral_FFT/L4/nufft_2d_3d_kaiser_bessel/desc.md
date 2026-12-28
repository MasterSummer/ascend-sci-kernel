# `M1-L4-02`: `nufft_2d_3d_kaiser_bessel`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L4`
- **来源模型与代表工作**：`mmuckley/torchkbnufft`（`torchkbnufft/functional/nufft.py` :: `kb_table_nufft`、`torchkbnufft/_nufft/fft.py` :: `fft_and_scale`、`torchkbnufft/_nufft/interp.py` :: `table_interp_one_batch`、`torchkbnufft/_nufft/utils.py` :: `build_table` / `compute_scaling_coefs`），磁共振成像（MRI）非笛卡尔 k 空间采样（径向/螺旋轨迹）与天体物理干涉成像核心 Type-2 Kaiser-Bessel NUFFT 算子

## 数学定义

与上游 `mmuckley/torchkbnufft`（`kb_table_nufft`）1:1 对齐的 2D Type-2 Kaiser-Bessel 非均匀快速傅里叶变换（均匀图像网格 $\to$ 非均匀频域轨迹 $\omega \in [-\pi, \pi]^2$）。全部复数乘加采用显式实虚双通道 `[..., 2]` 算术实现（零复数 MatMul/BMM，兼容昇腾 CANN 8.3）：

1. **空域去变迹（Scaling / Apodization）与过采样零填充**：
   给定复数图像 $x \in \mathbb{R}^{B \times C \times H \times W \times 2}$ 与实数去变迹系数 $s \in \mathbb{R}^{H \times W}$（为 1D Kaiser-Bessel 核傅里叶变换的倒数外积）：
   $$
   \tilde{x}_{b,c,h,w} = x_{b,c,h,w} \cdot s_{h,w}, \qquad
   \hat{x} = \operatorname{FFT2}\!\bigl(\operatorname{ZeroPad}(\tilde{x},\; (G_h, G_w)),\; \text{norm}=\text{norm}\bigr) \in \mathbb{C}^{B \times C \times G_h \times G_w}
   $$
   其中过采样网格尺寸 $(G_h, G_w)$ 通常取 $(2H, 2W)$ 或 $1.25\times \sim 2\times$。
2. **Kaiser-Bessel 查表可分离 2D 网格插值**（邻域点数 $J = \text{numpoints}$，查表过采样倍率 $L = \text{table\_oversamp}$，查表中心 $c = \lfloor J L / 2 \rfloor$）：
   对每个非均匀频域采样点 $(\omega_{b,0,m}, \omega_{b,1,m})$，计算归一化网格坐标与起始偏移：
   $$
   t^{(h)}_{b,m} = \frac{G_h}{2\pi}\,\omega_{b,0,m}, \qquad
   o^{(h)}_{b,m} = 1 + \left\lfloor t^{(h)}_{b,m} - \frac{J}{2} \right\rfloor
   $$
   （$w$ 轴同理）。对 $j_h, j_w \in \{0, \dots, J-1\}$，查表索引为
   $$
   d^{(h)} = \operatorname{round}\!\bigl((t^{(h)} - (o^{(h)} + j_h)) L\bigr) + c
   $$
   沿两轴分别查复数核表 `table_h[d^{(h)}]`、`table_w[d^{(w)}]`，并按周期边界 $\bigl((o^{(h)} + j_h) \bmod G_h,\; (o^{(w)} + j_w) \bmod G_w\bigr)$ 收集 $\hat{x}$ 执行可分离复数加权求和：
   $$
   \tilde{k}_{b,c,m} = \sum_{j_h=0}^{J-1} T_h[d^{(h)}_{j_h}] \sum_{j_w=0}^{J-1} T_w[d^{(w)}_{j_w}]\,\hat{x}_{b,c,\, i_h(j_h),\, i_w(j_w)}
   $$
3. **中心频移相位校正（FFT-shift 相位因子）**：
   设 $n_{\text{shift}} = (\lfloor H/2 \rfloor, \lfloor W/2 \rfloor)$，对每个采样点乘以复相位：
   $$
   k_{b,c,m} = \tilde{k}_{b,c,m} \cdot \exp\!\bigl(i(\omega_{b,0,m} \lfloor H/2 \rfloor + \omega_{b,1,m} \lfloor W/2 \rfloor)\bigr)
   $$

## 契约与优化提示
- `get_inputs` 利用阶数 $\beta=0$ 时 $I_0$（`torch.special.i0`）与 $J_{1/2}(z)/z^{1/2} = \sqrt{2/\pi}\,\sin(z)/z$ 的解析闭式表达式在纯 PyTorch 中构造 `scaling_coef`、`table_h`、`table_w`，无需 `scipy`/`numpy`，FP64 与 `torchkbnufft` 误差 `< 5e-14`。
- 利用 2D Kaiser-Bessel 核的可分离性，将 $J^2$ 次 2D 收集规约为 $J$ 次一维内轴聚合 + 外轴归约，大幅降低访存与中间张量峰值（最大张量秩 5）。
- 需支持对 `image`、`scaling_coef`、`table_h`、`table_w` 的反向梯度计算。
