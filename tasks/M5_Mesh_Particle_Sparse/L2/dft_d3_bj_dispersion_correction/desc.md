# `M5-L2-02`: `dft_d3_bj_dispersion_correction`

- **主分类 / 级别**：`M5_Mesh_Particle_Sparse` / `L2`
- **来源模型与代表工作**：`dftd3/tad-dftd3` (*Grimme et al., J. Chem. Phys. 2010 / J. Comput. Chem. 2011*; `tad-dftd3` commit `d74ed3541fa07173cf1d607a11c33f8c1771e056`)

## 数学定义

给定批次中 $B$ 个分子体系的 $N$ 个原子三维坐标 $\mathbf{r} \in \mathbb{R}^{B \times N \times 3}$（Bohr）以及对称的原子对色散系数矩阵 $C_6 \in \mathbb{R}^{B \times N \times N}$、$C_8 \in \mathbb{R}^{B \times N \times N}$，在截断半径 $r_{\text{cut}} > 0$ 与 Becke-Johnson（BJ）有理阻尼参数 $(s_6, s_8, a_1, a_2)$ 下计算每原子色散能量与解析保守力：

1. **原子对距离与 BJ 截断半径**：
   $$r_{ij} = \|\mathbf{r}_i - \mathbf{r}_j\|_2, \qquad R_0^{ij} = \sqrt{\frac{C_8^{ij}}{C_6^{ij}}}, \qquad R_{\text{BJ}}^{ij} = a_1 R_0^{ij} + a_2$$
2. **Becke-Johnson 有理阻尼函数**（与 `tad_dftd3/damping/rational.py` 逐行一致）：
   $$f_{\text{damp}}^{(n)}(r_{ij}) = \frac{r_{ij}^n}{r_{ij}^n + (R_{\text{BJ}}^{ij})^n}, \qquad t_n(r_{ij}) = \frac{f_{\text{damp}}^{(n)}(r_{ij})}{r_{ij}^n} = \frac{1}{r_{ij}^n + (R_{\text{BJ}}^{ij})^n}, \quad n \in \{6, 8\}$$
   对 $i = j$、$r_{ij} > r_{\text{cut}}$ 或 $C_6^{ij} \le 0$ 的原子对置 $t_6 = t_8 = 0$。
3. **每原子两体色散能量**（与 `tad_dftd3/disp.py` `_dispersion2` 逐行一致）：
   $$E_i = -\frac{1}{2}\sum_{\substack{j \neq i \\ r_{ij} \le r_{\text{cut}}}} \Bigl(s_6 C_6^{ij}\, t_6(r_{ij}) + s_8 C_8^{ij}\, t_8(r_{ij})\Bigr), \qquad E_{\text{tot}} = \sum_{i=0}^{N-1} E_i$$
4. **解析保守力**（无 $1/r$ 奇点）：
   $$\mathbf{F}_i = -\nabla_{\mathbf{r}_i} E_{\text{tot}} = -\sum_{\substack{j \neq i \\ r_{ij} \le r_{\text{cut}}}} \Bigl(6 s_6 C_6^{ij}\, r_{ij}^4\, t_6(r_{ij})^2 + 8 s_8 C_8^{ij}\, r_{ij}^6\, t_8(r_{ij})^2\Bigr)(\mathbf{r}_i - \mathbf{r}_j)$$

## 契约与物理性质
- **保守力严格一致**：$\mathbf{F} = -\nabla_{\mathbf{r}} \sum_i E_i$，且通过二阶光滑中心差分与 `torch.autograd.gradcheck` 验证。
- **牛顿第三定律与平移/旋转等变性**：$\sum_i \mathbf{F}_i \equiv \mathbf{0}$；刚体平移不变、旋转下能量不变且力协变旋转。
- **零距离光滑性**：由于 $t_n(r) = (r^n + R_{\text{BJ}}^n)^{-1}$ 与力权重系数 $r^{n-2} t_n^2$ 均不含 $1/r$ 因子，即使在极短距离下仍严格有限无奇点。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M5-L2-02` · `dft_d3_bj_dispersion_correction`（CANN 原型名：`DftD3BjDispersionCorrection`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M5_Mesh_Particle_Sparse` · **`L2`** · 优先级 `P1` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Vector_Bound` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Materials;Chemistry;MD` · 潜在服务套件：`MindChemistry;MindSPONGE` |
| **从哪来（代表论文 / 项目）** | DFT-D3(BJ) (Grimme et al., JCC 2011) & tad-dftd3 (3.1k PyPI/30d, Apache-2.0) — 官方纯 PyTorch 可微色散实现 |
| **源模型与关联库 / Issues** | 源模型：`tad-dftd3, MACE-D3, TorchSim, FAIRChem` · 关联库/Issue：`dftd3/tad-dftd3, NVIDIA/nvalchemi-toolkit-ops` |
| **遴选理由** | 从 Fortran 库存成功升级回主基准（Apache-2.0 纯 Torch 实现），几乎所有实战 MLIP 标配色散核 |
| **上游源码血统（Pinned SHA）** | 仓库：`dftd3/tad-dftd3` · Commit：`d74ed3541f`（完整 SHA `d74ed3541fa07173cf1d607a11c33f8c1771e056`） · 源文件：`src/tad_dftd3/damping/rational.py; src/tad_dftd3/disp.py` · 符号：`rational_damping + _dispersion2` · 协议：`Apache-2.0` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 5.421e-20`） |
| 开源仓库与活跃度 | `dftd3/tad-dftd3` · Stars: **28★** · 累计 Issue/PR: **124** · 最近提交: `2026-12-21` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **3,126** · OpenAlex 实测引用: **66,509**（年均 4157/年）· 验活分级: **`T1_HighUsage`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`pos` (['float32'], shape: `[B, N, 3]`); `c6` (['float32'], shape: `[B, N, N]`); `c8` (['float32'], shape: `[B, N, N]`)
  * **输出（Outputs）**：`atom_energy` (['float32'], shape: `[B, N]`); `forces` (['float32'], shape: `[B, N, 3]`)
  * **属性（Attrs）**：`s6` (default=`1.0`); `s8` (default=`0.78981345`); `a1` (default=`0.49484001`); `a2` (default=`5.73083694`); `cutoff` (default=`60.0`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
