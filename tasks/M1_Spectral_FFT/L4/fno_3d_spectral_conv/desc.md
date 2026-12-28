# `M1-L4-03`: `fno_3d_spectral_conv`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L4`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：`neuraloperator/neuraloperator` (`SpectralConv` 3D 路径, *Li et al., ICLR 2021*; *Kossaifi et al., TMLR 2024*)、NVIDIA `PhysicsNeMo`、华为 `MindFlow`

## 数学定义

与上游 `neuraloperator/neuraloperator`（`neuralop/layers/spectral_convolution.py` 中 `SpectralConv._forward_impl` 3D 稠密实数数据路径）逐行对齐的 3D 傅里叶神经算子谱卷积层。将输入三维体积物理场 $x \in \mathbb{R}^{B \times C_{\text{in}} \times D \times H \times W}$ 经三维实数 FFT 与 $(D, H)$ 轴 `fftshift` 居中后，与单张量三维复数权重执行居中低频通道缩并，再经 `ifftshift`、显式 Hermitian 对称逆 FFT 与通道偏置返回物理空间：

1. **3D 实数 FFT 与 $(D, H)$ 中心频移**（默认 `fft_norm="forward"`）：
   $$
   \hat{x} = \operatorname{fftshift}_{D, H}\!\bigl(\operatorname{RFFTN}(x, \text{dim}=(-3, -2, -1), \text{norm}=\text{fft\_norm})\bigr) \in \mathbb{C}^{B \times C_{\text{in}} \times D \times H \times (\lfloor W/2 \rfloor + 1)}
   $$
2. **单权重居中低频复数通道缩并**（`weight` $\in \mathbb{C}^{C_{\text{in}} \times C_{\text{out}} \times M_1 \times M_2 \times M_3}$，以 `[..., 2]` 实虚打包；在 $D, H$ 轴以 $\lfloor D/2 \rfloor, \lfloor H/2 \rfloor$ 为中心截取 $M_1, M_2$ 模式，在 $W$ 轴截取前 $M_3$ 模式）：
   $$
   \hat{y}_{:, :, S_D, S_H, S_W} = \operatorname{einsum}(\text{bidhw, iodhw} \to \text{bodhw},\; \hat{x}_{:, :, S_D, S_H, S_W}, W)
   $$
   其余高频分量置 $0$，随后执行 $\hat{y} \leftarrow \operatorname{ifftshift}_{D, H}(\hat{y})$。
3. **显式 Hermitian 对称逆 FFT 与通道偏置**：
   - 当 `enforce_hermitian_symmetry=True`（默认）：先沿 $(D, H)$ 执行 `ifftn(s=(D, H), dim=(-3, -2))`，显式将 $W$ 轴 0 频与（偶数 $W$ 时）Nyquist 频虚部置零，再沿 $W$ 执行 `irfft(n=W, dim=-1)`；
   - 否则直接执行 `irfftn(s=(D, H, W), dim=(-3, -2, -1))`；
   - 叠加输出通道偏置 $\text{out} = y + \text{bias}_{1, :, 1, 1, 1} \in \mathbb{R}^{B \times C_{\text{out}} \times D \times H \times W}$。

## 契约与优化提示
- 满足 $1 \le M_1 \le D$、$1 \le M_2 \le H$ 且 $1 \le M_3 \le \lfloor W/2 \rfloor + 1$（上游 `n_modes=(m_d, m_h, m_w)` 对应 $M_1 = m_d,\; M_2 = m_h,\; M_3 = \lfloor m_w/2 \rfloor + 1$）。
- **3D 显存与昇腾 Cube 优化**：三维全频谱体积庞大且 90% 以上高频系数被截断抛弃；在片上融合截断变换与 4 次实数 GEMM 通道缩并（无 `DT_COMPLEX64` BatchMatMul），可显著削减 HBM 访存与峰值显存。
- 需支持对 `x`、`weight`、`bias` 的反向梯度计算。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M1-L4-03` · `fno_3d_spectral_conv`（CANN 原型名：`Fno3dSpectralConv`） |
| **主线归属（Track / 范式 / 级别）** | **`Flagship_FFT`** · `M1_Spectral_FFT` · **`L4`** · 优先级 `P1` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Memory_Bound` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32/Complex64` |
| **适用科学域 & 业务需求映射** | 科学域：`Fluid;GeneralPDE` · 潜在服务套件：`MindFlow` |
| **从哪来（代表论文 / 项目）** | 3D-FNO (Li et al., ICLR 2021) / NVIDIA PhysicsNeMo — 直接在 3D 时空体积场学习全局频域算子映射 |
| **源模型与关联库 / Issues** | 源模型：`3D-FNO` · 关联库/Issue：`neuraloperator, MindFlow` |
| **遴选理由** | 3D湍流/CFD代理模型主力, 3D频域转置与显存占用远比2D严苛 |
| **上游源码血统（Pinned SHA）** | 仓库：`neuraloperator/neuraloperator` · Commit：`a6648eeeb6`（完整 SHA `a6648eeeb60fe0837f2d7d021517a945a159a0c8`） · 源文件：`neuralop/layers/spectral_convolution.py` · 符号：`SpectralConv._forward_impl (3D dense real-data path, order=3)` · 协议：`MIT` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 2.220e-16`） |
| 开源仓库与活跃度 | `neuraloperator/neuraloperator` · Stars: **4,047★** · 累计 Issue/PR: **774** · 最近提交: `2026-10-17` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **10,081** · OpenAlex 实测引用: **7,534**（年均 1507/年）· 验活分级: **`T1_HighUsage`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`x` (['float32'], shape: `[B, C_in, D, H, W]`); `weight` (['float32'], shape: `[C_in, C_out, M1, M2, M3, 2]`); `bias` (['float32'], shape: `[C_out]`)
  * **输出（Outputs）**：`out` (['float32'], shape: `[B, C_out, D, H, W]`)
  * **属性（Attrs）**：`enforce_hermitian_symmetry` (default=`True`); `fft_norm` (default=`forward`)
* **防作弊红线**：底层谱变换/FFT 类算子严禁在候选实现中直接透传调用 `torch.fft.*` 或 `aclnnFft`（仅作性能基线参照），必须实现真实蝶形/矩阵化/融合谱算子核；禁止硬编码 case shape 或读取 `golden.py`。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
