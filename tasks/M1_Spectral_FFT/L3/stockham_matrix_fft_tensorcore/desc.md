# `M1-L3-02`: `stockham_matrix_fft_tensorcore`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L3`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：`FlashFFTConv` (*Fu et al., ICLR 2024*)、华为 `CANN ops-fft`、矩阵核加速长序列谱求解器

## 数学定义

通过 **Bailey 四步法 / Stockham 矩阵分解**将长度 $N = N_1 \cdot N_2$ 的一维复数 FFT 映射为两次小尺寸 DFT 矩阵乘法（Tensor Core / 昇腾 Cube 单元高效执行）与一次片上旋转因子（Twiddle）逐点乘法融合。记输入 $X \in \mathbb{C}^{B \times N}$（以实虚部打包 `[B, N, 2]` 表示），重排为二维矩阵 $X[b, n_1, n_2]$（索引 $n = n_1 N_2 + n_2$，$0 \le n_1 < N_1,\; 0 \le n_2 < N_2$）：

1. **列方向 DFT GEMM**（长度 $N_1$）：
   $$
   A[b, k_1, n_2] = \sum_{n_1=0}^{N_1 - 1} F_{N_1}[k_1, n_1]\, X[b, n_1, n_2], \qquad F_{N_1}[k_1, n_1] = e^{\mp 2\pi i k_1 n_1 / N_1}
   $$
2. **旋转因子逐点融合**（Twiddle Multiplication）：
   $$
   \tilde{A}[b, k_1, n_2] = A[b, k_1, n_2]\, e^{\mp 2\pi i k_1 n_2 / N}
   $$
3. **行方向 DFT GEMM**（长度 $N_2$）：
   $$
   C[b, k_1, k_2] = \sum_{n_2=0}^{N_2 - 1} \tilde{A}[b, k_1, n_2]\, F_{N_2}[n_2, k_2], \qquad F_{N_2}[n_2, k_2] = e^{\mp 2\pi i n_2 k_2 / N_2}
   $$
4. **转置重排与归一化**：
   $$
   Y[b, k_2 N_1 + k_1] = s \cdot C[b, k_1, k_2]
   $$
   其中正向取指数负号、逆向取指数正号；`norm="ortho"` 时 $s = 1/\sqrt{N}$。

## 契约与优化提示
- $N$ 须可被 $N_1$ 整除（当 `n1 == 0` 时自动选取不超过 $\sqrt{N}$ 的最大因数作为 $N_1$，使 $N_1 \approx N_2 \approx \sqrt{N}$）。
- **Cube / TensorCore 映射核心**：复数 DFT 矩阵乘分解为 4 次实数 GEMM，可直接调用昇腾 Cube 矩阵指令并支持 FP16 / BF16 输入（内部以 FP32 累加避免长序列精度漂移）。
- 需支持正向与逆向变换及对 `x` 的反向梯度计算。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M1-L3-02` · `stockham_matrix_fft_tensorcore`（CANN 原型名：`StockhamMatrixFftTensorcore`） |
| **主线归属（Track / 范式 / 级别）** | **`Flagship_FFT`** · `M1_Spectral_FFT` · **`L3`** · 优先级 `P0` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Hybrid_Cube_Vector` · 求导要求：`Fwd_Bwd` · 主测精度：`FP16/BF16/FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Genomics;Fluid;Weather` · 潜在服务套件：`CANN_ops-fft;MindFlow;MindEarth` |
| **从哪来（代表论文 / 项目）** | FlashFFTConv (Fu et al., ICLR 2024) & 华为 CANN ops-fft — 用 Bailey 四步法/Stockham 矩阵分解把 FFT 搬上 Tensor Core/Cube |
| **源模型与关联库 / Issues** | 源模型：`FlashFFTConv, High-throughput Spectral Solvers` · 关联库/Issue：`CANN ops-fft, FlashFFTConv` |
| **遴选理由** | 将长序列FFT转化为矩阵乘+旋转因子融合以吃满Cube/Tensor Core算力, 直接对标华为CANN ops-fft技术路线 |
| **上游源码血统（Pinned SHA）** | 仓库：`HazyResearch/flash-fft-conv` · Commit：`b877102871`（完整 SHA `b8771028717f46d5b22cbb8e12833f35033d621b`） · 源文件：`flashfftconv/depthwise_1d.py`, `flashfftconv/conv.py` · 符号：— · 协议：`Apache-2.0` |
| **上游 1:1 对齐状态** | 未单独登记 `provenance.yaml`（标准数值/物理原语，通过内置 `self_test()` 解析解/守恒律/gradcheck 验证） |
| 开源仓库与活跃度 | `HazyResearch/flash-fft-conv` · Stars: **362★** · 累计 Issue/PR: **34** · 最近提交: `2024-12-28` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **—** · OpenAlex 实测引用: **70**（年均 35/年）· 验活分级: **`T3_Niche`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`x` (['float32', 'bfloat16', 'float16'], shape: `[B, N, 2]`)
  * **输出（Outputs）**：`out` (['float32', 'bfloat16', 'float16'], shape: `[B, N, 2]`)
  * **属性（Attrs）**：`n1` (default=`0`); `inverse` (default=`False`); `norm` (default=`ortho`)
* **防作弊红线**：底层谱变换/FFT 类算子严禁在候选实现中直接透传调用 `torch.fft.*` 或 `aclnnFft`（仅作性能基线参照），必须实现真实蝶形/矩阵化/融合谱算子核；禁止硬编码 case shape 或读取 `golden.py`。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001`, `bfloat16: 0.015625`, `float16: 0.00390625` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
