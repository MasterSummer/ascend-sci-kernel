# `M1-L3-08`: `complex_spectral_trunc_mul`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L3`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：FNO (*ICLR 2021*)、TurboFNO (*SC 2025*)、AFNO (*ICLR 2022*)

## 数学定义

对二维实数频谱张量（以最后一维 `2` 显式打包实部/虚部，避免部分 NPU/硬件缺少原生复数张量支持）执行**低频模式截断 + 复数通道矩阵乘（CGEMM）**，并将截断区以外的高频模式置零：

给定输入频谱 $X \in \mathbb{R}^{B \times C_{\text{in}} \times H \times W_f \times 2}$（其中 $W_f = \lfloor W/2 \rfloor + 1$，最后一维 `[0]` 为实部、`[1]` 为虚部）与两块低频复数权重：
- 正频率（上角）权重 $W^{(1)} \in \mathbb{R}^{C_{\text{in}} \times C_{\text{out}} \times M_1 \times M_2 \times 2}$
- 负频率（下角）权重 $W^{(2)} \in \mathbb{R}^{C_{\text{in}} \times C_{\text{out}} \times M_1 \times M_2 \times 2}$

输出 $Y \in \mathbb{R}^{B \times C_{\text{out}} \times H \times W_f \times 2}$ 定义为：
$$
Y_{b, o, h, w} =
\begin{cases}
\sum_{i=0}^{C_{\text{in}}-1} X_{b, i, h, w} \odot_{\mathbb{C}} W^{(1)}_{i, o, h, w}, & 0 \le h < M_1,\; 0 \le w < M_2 \\
\sum_{i=0}^{C_{\text{in}}-1} X_{b, i, h, w} \odot_{\mathbb{C}} W^{(2)}_{i, o, h - (H - M_1), w}, & H - M_1 \le h < H,\; 0 \le w < M_2 \\
0, & \text{otherwise}
\end{cases}
$$
其中复数乘法 $(a + bi) \odot_{\mathbb{C}} (c + di) = (ac - bd) + (ad + bc)i$。

## 契约与优化提示
- 满足 $2 M_1 \le H$ 且 $M_2 \le W_f$。
- 实虚部打包布局 `[..., 2]` 可在 GPU/NPU 上直接映射为交错或分离实虚部 GEMM，并避免对高频零区做无效 HBM 读写。
- 需支持对 `x`、`w1`、`w2` 的前向与反向梯度计算。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M1-L3-08` · `complex_spectral_trunc_mul`（CANN 原型名：`ComplexSpectralTruncMul`） |
| **主线归属（Track / 范式 / 级别）** | **`Flagship_FFT`** · `M1_Spectral_FFT` · **`L3`** · 优先级 `P0` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Hybrid_Cube_Vector` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32/Complex64` |
| **适用科学域 & 业务需求映射** | 科学域：`Fluid;Weather;Genomics;MD` · 潜在服务套件：`CANN_ops-fft;MindFlow;MindEarth` |
| **从哪来（代表论文 / 项目）** | FNO (Li et al., ICLR 2021) / TurboFNO (SC 2025) — 在频域对低频模式做截断与复数权重乘法 |
| **源模型与关联库 / Issues** | 源模型：`FNO, AFNO, FlashFFTConv, PME` · 关联库/Issue：`neuraloperator, TurboFNO` |
| **遴选理由** | 所有频域神经算子与FFT卷积的公共内层原语, 解决PyTorch复数分步读写HBM问题, 含通道复数CGEMM(Cube+Vector), 按CANN硬件口径归L3 |
| **上游源码血统（Pinned SHA）** | 仓库：`neuraloperator/neuraloperator` · Commit：`a6648eeeb6`（完整 SHA `a6648eeeb60fe0837f2d7d021517a945a159a0c8`） · 源文件：`neuralop/layers/spectral_convolution.py`, `neuralop/layers/legacy_spectral_convolution.py`, `neuralop/layers/gno_block.py`, `neuralop/layers/integral_transform.py` · 符号：— · 协议：`MIT` |
| **上游 1:1 对齐状态** | 未单独登记 `provenance.yaml`（标准数值/物理原语，通过内置 `self_test()` 解析解/守恒律/gradcheck 验证） |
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
  * **输入（Inputs）**：`x` (['float32', 'bfloat16', 'float16'], shape: `[B, C_in, H, W_f, 2]`); `w1` (['float32', 'bfloat16', 'float16'], shape: `[C_in, C_out, M1, M2, 2]`); `w2` (['float32', 'bfloat16', 'float16'], shape: `[C_in, C_out, M1, M2, 2]`)
  * **输出（Outputs）**：`out` (['float32', 'bfloat16', 'float16'], shape: `[B, C_out, H, W_f, 2]`)
  * **属性（Attrs）**：无
* **防作弊红线**：底层谱变换/FFT 类算子严禁在候选实现中直接透传调用 `torch.fft.*` 或 `aclnnFft`（仅作性能基线参照），必须实现真实蝶形/矩阵化/融合谱算子核；禁止硬编码 case shape 或读取 `golden.py`。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001`, `bfloat16: 0.015625`, `float16: 0.00390625` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
