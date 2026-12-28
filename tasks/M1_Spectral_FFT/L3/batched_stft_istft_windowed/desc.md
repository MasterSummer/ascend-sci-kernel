# `M1-L3-09`: `batched_stft_istft_windowed`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L3`
- **来源模型与代表工作**：PyTorch 标准 `torch.stft` / `torch.istft`（`torch/functional.py`，参见昇腾 `Ascend/pytorch#194` STFT/ISTFT 算子适配需求），广泛用于声学/地震波形滤波、生物医学 EEG/ECG 频谱门控与科学时间序列谱降噪

## 数学定义

与 PyTorch 标准 `torch.stft(..., return_complex=True)` → 复数谱门控 → `torch.istft(...)` 1:1 逐位等价的批处理加窗短时傅里叶变换（STFT）、频域复数门控与重叠相加逆变换（OLA-ISTFT）融合算子。为规避昇腾 310P/CANN 缺失原生 `torch.stft` 算子及 `DT_COMPLEX64` 矩阵乘限制，参考实现采用显式实数分帧 + 加窗 + 1D `rfft`/`irfft` + 实虚拆分复数门控 + `F.fold` 重叠相加与 NOLA 窗平方包络归一化，在 FP64 下与 `torch.stft`/`torch.istft` 误差 `< 1e-15`：

1. **窗函数对称零填充**（输入窗 $w \in \mathbb{R}^{W}$，$1 \le W \le N_{\text{fft}}$）：
   $$
   \tilde{w} = \operatorname{pad}\!\left(w,\;\left(\lfloor (N_{\text{fft}} - W)/2 \rfloor,\; N_{\text{fft}} - W - \lfloor (N_{\text{fft}} - W)/2 \rfloor\right)\right) \in \mathbb{R}^{N_{\text{fft}}}
   $$
2. **反射填充（若 `center=True`）、分帧与实数 RFFT**：
   - 若 `center=True`：对 $x \in \mathbb{R}^{B \times L}$ 沿时间轴做两侧反射填充 $p = \lfloor N_{\text{fft}}/2 \rfloor$，得 $\tilde{x} \in \mathbb{R}^{B \times (L + 2p)}$；否则 $\tilde{x} = x$。
   - 按帧长 $N_{\text{fft}}$、帧移 $H$（`hop_length`）滑动分帧并乘以分析窗 $\tilde{w}$：
     $$
     X_{b, t, n} = \tilde{x}_{b,\, t H + n}\,\tilde{w}_n, \qquad t = 0, \dots, T-1,\; n = 0, \dots, N_{\text{fft}}-1
     $$
   - 沿帧内轴执行实数 1D FFT（`norm="ortho"` 若 `normalized=True`，否则 `"backward"`），转置得单边复数谱 $S \in \mathbb{C}^{B \times F \times T}$，其中 $F = \lfloor N_{\text{fft}}/2 \rfloor + 1$。
3. **显式实虚拆分复数频谱门控**（门控张量 $G \in \mathbb{R}^{B \times F \times T \times 2}$）：
   $$
   \operatorname{Re}(Y) = \operatorname{Re}(S) G_{\text{re}} - \operatorname{Im}(S) G_{\text{im}}, \qquad
   \operatorname{Im}(Y) = \operatorname{Re}(S) G_{\text{im}} + \operatorname{Im}(S) G_{\text{re}}
   $$
4. **逆 RFFT、综合加窗与 NOLA 重叠相加（OLA）**：
   - 沿频率轴执行 1D `irfft`（长度 $N_{\text{fft}}$）并乘以综合窗 $\tilde{w}$，得综合帧 $\hat{x}_{b, t, n}$。
   - 设 $L_{\text{pad}} = N_{\text{fft}} + H(T - 1)$，执行重叠相加与窗平方包络累加：
     $$
     y_{\text{ola}}[b, m] = \sum_{t, n:\, tH + n = m} \hat{x}_{b, t, n}, \qquad
     e[m] = \sum_{t, n:\, tH + n = m} \tilde{w}_n^2
     $$
   - 若 `center=True`，裁剪中心区间 $[p, p + L)$ 并归一化 $\text{out}[b, m] = y_{\text{ola}}[b, p + m] / e[p + m]$；否则取 $[0, L)$ 并归一化 $\text{out}[b, m] = y_{\text{ola}}[b, m] / e[m]$。

## 契约与优化提示
- 默认使用周期 Hann 窗（`center=True`）或 Hamming 窗（`center=False`），严格满足 NOLA（Nonzero Overlap-Add）条件 $e[m] > 10^{-11}$。
- **昇腾 CANN 适配**：全链路仅依赖 `F.pad`、`unfold`、`torch.fft.rfft`/`irfft`、实数逐元素乘加与 `F.fold`，零复数 MatMul/BMM，完全可微。
- 需支持对 `x`、`gate`、`window` 的反向梯度计算。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M1-L3-09` · `batched_stft_istft_windowed`（CANN 原型名：`BatchedStftIstftWindowed`） |
| **主线归属（Track / 范式 / 级别）** | **`Flagship_FFT`** · `M1_Spectral_FFT` · **`L3`** · 优先级 `P0` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Hybrid_Cube_Vector` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Geophysics;BioImaging;Acoustics` · 潜在服务套件：`CANN_ops-fft;General_AI4Sci` |
| **从哪来（代表论文 / 项目）** | Ascend/pytorch#194 (2026) & Standard Windowed STFT/ISTFT — 昇腾实报缺失 stft/istft/hann_window aclnn 核 |
| **源模型与关联库 / Issues** | 源模型：`Seismic/EEG Spectral Models, Torch STFT/ISTFT` · 关联库/Issue：`Ascend/pytorch#194, torch.fft` |
| **遴选理由** | 命中 Ascend/pytorch#194 真实缺失算子 Issue，补齐科学时频分析刚需 |
| **上游源码血统（Pinned SHA）** | 仓库：`pytorch/pytorch` · Commit：`pytorch-2.`（完整 SHA `pytorch-2.9.0-standard`） · 源文件：`torch/functional.py` · 符号：`stft/istft` · 协议：`BSD-3-Clause` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 8.882e-16`） |
| 上游库与生态引用 | `Ascend/pytorch#194, torch.fft`（经典数值/科学计算标准原语，详见 `docs/authority_quant_summary.md`） |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`x` (['float32'], shape: `[B, L]`); `gate` (['float32'], shape: `[B, F, T, 2]`); `window` (['float32'], shape: `[W]`)
  * **输出（Outputs）**：`out` (['float32'], shape: `[B, L]`)
  * **属性（Attrs）**：`n_fft` (default=`256`); `hop_length` (default=`64`); `center` (default=`True`); `normalized` (default=`False`)
* **防作弊红线**：底层谱变换/FFT 类算子严禁在候选实现中直接透传调用 `torch.fft.*` 或 `aclnnFft`（仅作性能基线参照），必须实现真实蝶形/矩阵化/融合谱算子核；禁止硬编码 case shape 或读取 `golden.py`。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
