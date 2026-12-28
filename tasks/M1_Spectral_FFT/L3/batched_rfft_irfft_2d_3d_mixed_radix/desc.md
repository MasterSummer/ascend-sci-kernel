# `M1-L3-01`: `batched_rfft_irfft_2d_3d_mixed_radix`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L3`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：`Metal-Sci` (*ICML DL4Code*)、`FNO` (*ICLR 2021*)、`gpu4pyscf` (*JCTC 2025*)、`cuFFT`、华为 `CANN ops-fft`

## 数学定义

面向真实科学网格（如气象 $720 \times 1440$、分子模拟 PME $96^3 / 120^3 / 144^3$、3D 湍流与 DFT 网格）的通用 2D / 3D 批量混合基实数正逆 FFT（RFFT / IRFFT），利用实信号的共轭对称性将末维频谱压缩为 $W_f = \lfloor W/2 \rfloor + 1$，并采用实虚部打包布局 `[..., 2]`：

1. **正向多维 RFFT**（`inverse = False`，`ndim` $\in \{2, 3\}$）：
   - 2D：$x \in \mathbb{R}^{B \times H \times W} \mapsto \text{out} = \operatorname{view\_as\_real}(\operatorname{RFFT2}(x, \text{norm})) \in \mathbb{R}^{B \times H \times (\lfloor W/2 \rfloor + 1) \times 2}$
   - 3D：$x \in \mathbb{R}^{B \times D \times H \times W} \mapsto \text{out} = \operatorname{view\_as\_real}(\operatorname{RFFTN}(x, \text{dim}=(-3,-2,-1), \text{norm})) \in \mathbb{R}^{B \times D \times H \times (\lfloor W/2 \rfloor + 1) \times 2}$
2. **逆向多维 IRFFT**（`inverse = True`，`ndim` $\in \{2, 3\}$）：
   - 2D：$x \in \mathbb{R}^{B \times H \times W_f \times 2} \mapsto \text{out} = \operatorname{IRFFT2}(\operatorname{view\_as\_complex}(x), s=(H, W), \text{norm}) \in \mathbb{R}^{B \times H \times W}$
   - 3D：$x \in \mathbb{R}^{B \times D \times H \times W_f \times 2} \mapsto \text{out} = \operatorname{IRFFTN}(\operatorname{view\_as\_complex}(x), s=(D, H, W), \text{norm}) \in \mathbb{R}^{B \times D \times H \times W}$
   - 其中输出末维尺寸 $W = \text{last\_dim\_size}$（当 `last_dim_size == 0` 时默认取偶数重构 $W = 2(W_f - 1)$）。

## 契约与优化提示
- 混合基分解涵盖 $2^a 3^b 5^c 7^d$ 及任意素数/非对齐尺寸（如 $96, 120, 144, 181, 360, 720, 1440$）。
- **核心性能瓶颈**：多维 FFT 的跨轴转置与非连续访存占主要带宽开销；将各轴混合基 Stockham 蝶形与片上分块转置融合可大幅减少 HBM 往返。
- 需支持 `ortho` / `backward` / `forward` 归一化及反向传播梯度。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M1-L3-01` · `batched_rfft_irfft_2d_3d_mixed_radix`（CANN 原型名：`BatchedRfftIrfft2d3dMixedRadix`） |
| **主线归属（Track / 范式 / 级别）** | **`Flagship_FFT`** · `M1_Spectral_FFT` · **`L3`** · 优先级 `P0` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Memory_Bound` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32/Complex64` |
| **适用科学域 & 业务需求映射** | 科学域：`Fluid;Weather;MD;Quantum` · 潜在服务套件：`CANN_ops-fft;MindFlow;MindEarth;MindSPONGE` |
| **从哪来（代表论文 / 项目）** | Metal-Sci (ICML DL4Code) / FNO (ICLR 2021) / gpu4pyscf (JCTC 2025) — 2D/3D 科学网格通用正逆实数 FFT |
| **源模型与关联库 / Issues** | 源模型：`FNO, PME, DFT, Seismic/EM Solvers` · 关联库/Issue：`cuFFT, CANN ops-fft, Metal-Sci` |
| **遴选理由** | 所有多维谱方法/FNO/PME/DFT的底层公共底座, 直接填补华为CANN Bench纯FFT零覆盖空白 |
| **上游源码血统（Pinned SHA）** | 仓库：`—` · Commit：— · 源文件：— · 符号：— · 协议：`—` |
| **上游 1:1 对齐状态** | 未单独登记 `provenance.yaml`（标准数值/物理原语，通过内置 `self_test()` 解析解/守恒律/gradcheck 验证） |
| 上游库与生态引用 | `cuFFT, CANN ops-fft, Metal-Sci`（经典数值/科学计算标准原语，详见 `docs/authority_quant_summary.md`） |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`x` (['float32'], shape: `[B, (D,) H, W] or [B, (D,) H, W_f, 2]`)
  * **输出（Outputs）**：`out` (['float32'], shape: `[B, (D,) H, W_f, 2] or [B, (D,) H, W]`)
  * **属性（Attrs）**：`ndim` (default=`2`); `inverse` (default=`False`); `last_dim_size` (default=`0`); `norm` (default=`ortho`)
* **防作弊红线**：底层谱变换/FFT 类算子严禁在候选实现中直接透传调用 `torch.fft.*` 或 `aclnnFft`（仅作性能基线参照），必须实现真实蝶形/矩阵化/融合谱算子核；禁止硬编码 case shape 或读取 `golden.py`。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
