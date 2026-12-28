# `M1-L4-05`: `disco_spherical_conv`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L4`（P1，昇腾挑战 Batch2）
- **来源模型与代表工作**：`DISCO` (*Ocampo et al., ICLR 2023*)、`SFNO-local`、NVIDIA `torch-harmonics`（`DiscreteContinuousConvS2`）、华为 `MindEarth`

## 数学定义

离散-连续球面局部卷积（Discrete-Continuous Spherical Convolution, DISCO），兼顾全球经度旋转等变性（$SO(2)$ 等变）与局地强对流天气/局部精细特征提取。连续球面卷积核由 $K$ 个紧支局部角向基函数线性组合表示 $\kappa(\theta, \phi) = \sum_{k=0}^{K-1} W_{o, i, k}\, \psi_k(\theta, \phi)$。由于同一纬度圈上所有经度共享同一组稀疏角向支撑模板，经度步长 $s = \text{Lon}_{\text{in}} / \text{Lon}_{\text{out}}$，卷积分为两阶段：

1. **稀疏球面求积聚合（CSR 不规则稀疏支撑）**：
   以 CSR 格式存储第 $r = k \cdot \text{Lat}_{\text{out}} + p$ 行的紧支非零表项（`psi_row_ptr` 形状 $[K \cdot \text{Lat}_{\text{out}} + 1]$，`psi_col_lat`、`psi_col_dlon`、`psi_vals` 形状 $[\text{NNZ}]$）：
   $$
   y_{b, i, k, p, m} = \sum_{e = \text{ptr}[r]}^{\text{ptr}[r+1]-1} \text{psi\_vals}[e] \cdot x_{b, i,\, \text{col\_lat}[e],\, (s \cdot m + \text{col\_dlon}[e]) \bmod \text{Lon}_{\text{in}}}
   $$
   由于在靠近南北两极处固定测地半径覆盖更多经度格点、赤道处覆盖更少，各行非零数呈现显著不规则球面稀疏性。
2. **通道与局部基线性缩并（1x1 GEMM）**：
   $$
   \text{out}_{b, o, p, m} = \sum_{i=0}^{C_{\text{in}}-1} \sum_{k=0}^{K-1} W_{o, i, k}\, y_{b, i, k, p, m}
   $$

## 契约与优化提示
- $\text{Lon}_{\text{in}}$ 须能被 $\text{Lon}_{\text{out}}$ 整除；输出经度轴自动周期循环卷绕（$\bmod \text{Lon}_{\text{in}}$），严格满足经度平移等变性。
- **不规则稀疏优化核心**：`torch-harmonics` 为该算子手写了专用自定义 CUDA 核以避免显式物化 $[B, C_{\text{in}}, K, \text{Lat}_{\text{out}}, \text{Lon}_{\text{out}}]$ 稀疏矩阵；在昇腾 NPU 上需针对两极高密度行与赤道低密度行做好动态负载均衡与环形经度 Gather 融合。
- 需支持对 `x`、`weight`、`psi_vals` 的反向梯度计算。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M1-L4-05` · `disco_spherical_conv`（CANN 原型名：`DiscoSphericalConv`） |
| **主线归属（Track / 范式 / 级别）** | **`Flagship_FFT`** · `M1_Spectral_FFT` · **`L4`** · 优先级 `P1` · 昇腾分批 `Batch2_NPU_Challenge` |
| **计算特征与求导需求** | 瓶颈模式：`Irregular_Sparse` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Weather;Fluid` · 潜在服务套件：`MindEarth` |
| **从哪来（代表论文 / 项目）** | DISCO (Ocampo et al., ICLR 2023, 集成于 torch-harmonics) — 兼顾球面等变性与局部精细特征提取 |
| **源模型与关联库 / Issues** | 源模型：`SFNO-local` · 关联库/Issue：`NVIDIA torch-harmonics` |
| **遴选理由** | 处理局地强对流天气的球面局部卷积, torch-harmonics专门手写自定义CUDA核 |
| **上游源码血统（Pinned SHA）** | 仓库：`NVIDIA/torch-harmonics` · Commit：`4a1c0165b8`（完整 SHA `4a1c0165b8ea47bf6249306df32ff4cdfbd5e254`） · 源文件：`torch_harmonics/sht.py`, `torch_harmonics/legendre.py`, `torch_harmonics/quadrature.py`, `torch_harmonics/disco/convolution.py`, `torch_harmonics/attention/attention.py` · 符号：— · 协议：`BSD-3-Clause` |
| **上游 1:1 对齐状态** | 未单独登记 `provenance.yaml`（标准数值/物理原语，通过内置 `self_test()` 解析解/守恒律/gradcheck 验证） |
| 开源仓库与活跃度 | `NVIDIA/torch-harmonics` · Stars: **737★** · 累计 Issue/PR: **472** · 最近提交: `2026-12-16` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **82,651** · OpenAlex 实测引用: **527**（年均 176/年）· 验活分级: **`T1_HighUsage`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`x` (['float32'], shape: `[B, C_in, Lat_in, Lon_in]`); `weight` (['float32'], shape: `[C_out, C_in, K]`); `psi_row_ptr` (['int64'], shape: `[K * Lat_out + 1]`); `psi_col_lat` (['int64'], shape: `[NNZ]`); `psi_col_dlon` (['int64'], shape: `[NNZ]`); `psi_vals` (['float32'], shape: `[NNZ]`)
  * **输出（Outputs）**：`out` (['float32'], shape: `[B, C_out, Lat_out, Lon_out]`)
  * **属性（Attrs）**：`lat_out` (default=`0`); `lon_out` (default=`0`)
* **防作弊红线**：底层谱变换/FFT 类算子严禁在候选实现中直接透传调用 `torch.fft.*` 或 `aclnnFft`（仅作性能基线参照），必须实现真实蝶形/矩阵化/融合谱算子核；禁止硬编码 case shape 或读取 `golden.py`。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
