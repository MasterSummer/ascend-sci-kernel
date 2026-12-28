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

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M1-L4-02` · `nufft_2d_3d_kaiser_bessel`（CANN 原型名：`Nufft2d3dKaiserBessel`） |
| **主线归属（Track / 范式 / 级别）** | **`Flagship_FFT`** · `M1_Spectral_FFT` · **`L4`** · 优先级 `P0` · 昇腾分批 `Batch2_NPU_Challenge` |
| **计算特征与求导需求** | 瓶颈模式：`Irregular_Sparse` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32/Complex64` |
| **适用科学域 & 业务需求映射** | 科学域：`BioImaging;Astronomy;GeneralPDE` · 潜在服务套件：`General_AI4Sci;CANN_ops-fft` |
| **从哪来（代表论文 / 项目）** | TorchKbNufft (Muckley et al., ISMRM 2020, 5.4k PyPI/30d) & CryoDRGN (Nature Methods 2021) — 纯 PyTorch 可微 Kaiser-Bessel NUFFT |
| **源模型与关联库 / Issues** | 源模型：`TorchKbNufft, CryoDRGN, Deep MRI Recon` · 关联库/Issue：`mmuckley/torchkbnufft, cufinufft` |
| **遴选理由** | 从非 PyTorch 库存成功升级回主基准（MIT 纯 Torch 实现），填补 MRI/射电天文非均匀谱变换核心 |
| **上游源码血统（Pinned SHA）** | 仓库：`mmuckley/torchkbnufft` · Commit：`bda32abfeb`（完整 SHA `bda32abfeb2d9f20945f0b7dfbdd13410547e000`） · 源文件：`torchkbnufft/functional/nufft.py` · 符号：`kb_table_nufft, fft_and_scale, table_interp_one_batch, calc_coef_and_indices, build_table, compute_scaling_coefs` · 协议：`MIT` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 4.063e-14`） |
| 开源仓库与活跃度 | `mmuckley/torchkbnufft` · Stars: **258★** · 累计 Issue/PR: **106** · 最近提交: `2024-12-04` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **5,438** · OpenAlex 实测引用: **24**（年均 8/年）· 验活分级: **`T2_Active`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`image` (['float32'], shape: `[B, C, H, W, 2]`); `omega` (['float32'], shape: `[B, 2, M]`); `scaling_coef` (['float32'], shape: `[H, W]`); `table_h` (['float32'], shape: `[J*L+1, 2]`); `table_w` (['float32'], shape: `[J*L+1, 2]`)
  * **输出（Outputs）**：`kspace` (['float32'], shape: `[B, C, M, 2]`)
  * **属性（Attrs）**：`grid_h` (default=`0`); `grid_w` (default=`0`); `numpoints` (default=`6`); `table_oversamp` (default=`1024`); `norm` (default=`ortho`)
* **防作弊红线**：底层谱变换/FFT 类算子严禁在候选实现中直接透传调用 `torch.fft.*` 或 `aclnnFft`（仅作性能基线参照），必须实现真实蝶形/矩阵化/融合谱算子核；禁止硬编码 case shape 或读取 `golden.py`。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
