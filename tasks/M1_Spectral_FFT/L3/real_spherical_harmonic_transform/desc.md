# `M1-L3-05`: `real_spherical_harmonic_transform`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L3`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：`NVIDIA/torch-harmonics` (`RealSHT` / `InverseRealSHT`, `legpoly`, `clenshaw_curtiss_weights`, `legendre_gauss_weights`)、`SFNO` / `FourCastNet v2` (*Bonev et al., ICML 2023*)、华为 `MindEarth` / `CANN ops-fft`

## 数学定义

与上游 `NVIDIA/torch-harmonics`（`torch_harmonics/sht.py`, `legendre.py`, `quadrature.py`）逐行对齐的全球球面标量场正逆球面谐波变换（`RealSHT` / `InverseRealSHT`）。支持 `equiangular`（Waldvogel 2006 FFT Clenshaw-Curtis 求积及扩展折叠分析）与 `legendre-gauss`（Gauss-Legendre 求积）两种网格，默认采用正交归一化球谐基（`norm="ortho"`, `csphase=True`）：

1. **正向实数 SHT**（`inverse = False`，`leg_weights` 形状 $[M, L, \text{Lat}]$ 与 `RealSHT.weights` 一致，已吸收 $2\pi q_k$ 求积权重）：
   - 沿经度执行前向归一化实数 FFT 并截断至前 $M$ 个纬向波数，若 $\text{Lon}$ 为偶数且保留 Nyquist 波数 $m = \text{Lon}/2$ 则对该频点乘 $0.5$（`_scale_nyquist`）：
     $$
     \hat{f}_{b, c, k, m} = \operatorname{scale\_nyquist}_{0.5}\!\bigl(\operatorname{RFFT}(f, \text{dim}=-1, \text{norm}=\text{"forward"})[..., :M]\bigr)
     $$
   - 转置使纬度轴 `Lat` 连续，与实数基表 `leg_weights[m, l, k]` 执行纯实数缩并：
     $$
     a_{b, c, \ell, m} = \sum_{k=0}^{\text{Lat}-1} \hat{f}_{b, c, m, k}\, \text{leg\_weights}[m, \ell, k]
     $$

2. **逆向实数 ISHT**（`inverse = True`，`leg_weights` 形状 $[M, \text{Lat}, L]$ 与 `InverseRealSHT.pct` 一致，无求积权重且阶数轴 $L$ 连续）：
   - 转置系数后沿阶数 $\ell$ 执行纯实数 Legendre 综合：
     $$
     \hat{g}_{b, c, k, m} = \sum_{\ell=0}^{L-1} a_{b, c, m, \ell}\, \text{leg\_weights}[m, k, \ell]
     $$
   - 对偶数 `nlon` 下保留的 Nyquist 频点乘 $2.0$，显式将 DC（$m=0$）与偶数 Nyquist 频虚部置零，零填充至 $\lfloor \text{nlon}/2 \rfloor + 1$ 后执行 `irfft(..., n=nlon, dim=-1, norm="forward")` 重构实数球面标量场。

## 契约与优化提示
- 满足 $M \le \lfloor \text{Lon}/2 \rfloor + 1$；对于 $\ell < m$ 的上三角无效区，基表严格为零。
- **昇腾 Cube 适配**：前向与逆向基表布局分别将缩并轴 `Lat` 与 `L` 置于末维（stride-1），对实虚部分别执行按波数 $m$ 分组的实数批矩阵乘，天然契合昇腾 AI Core Cube 单元。
- 需支持正向、逆向变换及对 `x`、`leg_weights` 的反向梯度计算。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M1-L3-05` · `real_spherical_harmonic_transform`（CANN 原型名：`RealSphericalHarmonicTransform`） |
| **主线归属（Track / 范式 / 级别）** | **`Flagship_FFT`** · `M1_Spectral_FFT` · **`L3`** · 优先级 `P0` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Hybrid_Cube_Vector` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Weather;Fluid` · 潜在服务套件：`MindEarth;CANN_ops-fft` |
| **从哪来（代表论文 / 项目）** | SFNO / FourCastNet v2 (Bonev et al., ICML 2023, NVIDIA torch-harmonics) — 用球面谐波解决全球经纬网格两极奇点 |
| **源模型与关联库 / Issues** | 源模型：`FourCastNet v2 (SFNO)` · 关联库/Issue：`NVIDIA torch-harmonics, MindEarth` |
| **遴选理由** | 全球气象AI第一标志性算子, 消除经纬网格两极奇点, Legendre缩并极适配昇腾Cube |
| **上游源码血统（Pinned SHA）** | 仓库：`NVIDIA/torch-harmonics` · Commit：`4a1c0165b8`（完整 SHA `4a1c0165b8ea47bf6249306df32ff4cdfbd5e254`） · 源文件：`torch_harmonics/sht.py` · 符号：`RealSHT.forward, InverseRealSHT.forward, legpoly, clenshaw_curtiss_weights, legendre_gauss_weights` · 协议：`BSD-3-Clause` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 1.403e-13`） |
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
  * **输入（Inputs）**：`x` (['float32'], shape: `[B, C, Lat, Lon] or [B, C, L, M, 2]`); `leg_weights` (['float32'], shape: `[M, L, Lat] or [M, Lat, L]`)
  * **输出（Outputs）**：`out` (['float32'], shape: `[B, C, L, M, 2] or [B, C, Lat, Lon]`)
  * **属性（Attrs）**：`inverse` (default=`False`); `nlon` (default=`0`)
* **防作弊红线**：底层谱变换/FFT 类算子严禁在候选实现中直接透传调用 `torch.fft.*` 或 `aclnnFft`（仅作性能基线参照），必须实现真实蝶形/矩阵化/融合谱算子核；禁止硬编码 case shape 或读取 `golden.py`。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
