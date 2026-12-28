# `M5-L3-05`: `tridiagonal_batched_thomas_cr_solver`

- **主分类 / 级别**：`M5_Mesh_Particle_Sparse` / `L3`（P2，昇腾挑战型 Batch2）
- **来源模型与代表工作**：Berkeley 13 Dwarfs、cuSPARSE `gtsv`、华为 `MindFlow` / `MindEarth`（隐式 ADI 气象/海洋与紧致有限差分求解器）

## 数学定义

并行求解 $B$ 组相互独立的 $N \times N$ 严格对角占优三对角线性方程组 $A^{(b)} x^{(b)} = d^{(b)}$（$b = 0, \dots, B-1$）：

$$
a_{b, i} x_{b, i-1} + b_{b, i} x_{b, i} + c_{b, i} x_{b, i+1} = d_{b, i}, \qquad i = 0, 1, \dots, N-1
$$

其中边界满足 $a_{b, 0} = 0$、$c_{b, N-1} = 0$（输入 `lower[:, 0]` 与 `upper[:, -1]` 均按零处理），主对角元满足严格对角占优 $|b_{b, i}| > |a_{b, i}| + |c_{b, i}|$，保证无需选主元即唯一可解且数值稳定。

参考实现采用适用于任意正整数维度 $N \ge 1$（含奇数与质数）的**奇偶并行循环规约（Odd-Even Cyclic Reduction, CR）**：
1. **前向规约（$\lceil \log_2 N \rceil$ 层）**：利用奇数行 $x_{2k+1} = (d_{2k+1} - a_{2k+1} x_{2k} - c_{2k+1} x_{2k+2}) / b_{2k+1}$ 消去偶数行中的奇数未知量，得到规模减半（$M_e = \lceil M/2 \rceil$）且保持严格对角占优的新三对角系统；
2. **反向回代（$\lceil \log_2 N \rceil$ 层）**：求得偶数分量 $x_{\text{even}}$ 后，并行回代所有奇数分量 $x_{\text{odd}}$。

## 契约与物理/数值性质
- **残差精度**：FP64 精度下严格满足 $\|A x - \text{rhs}\|_\infty < 10^{-12}$，与稠密求解 `linalg.solve` 及串行 Thomas 追赶法结果一致。
- **任意长度支持**：支持 $N = 1, 2, 3$ 及非 2 幂次/质数长度（如 $63, 97, 127, 255, 513$）。
- **优化提示**：经典串行 Thomas 追赶法在维度 $N$ 上存在强数据依赖；硬件核需结合 Cyclic Reduction（CR）、Parallel Cyclic Reduction（PCR）或 Hybrid CR-Thomas 与跨 Batch 向量化（Vector Lane 映射 Batch 维）以打满计算单元与带宽。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M5-L3-05` · `tridiagonal_batched_thomas_cr_solver`（CANN 原型名：`TridiagonalBatchedThomasCrSolver`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M5_Mesh_Particle_Sparse` · **`L3`** · 优先级 `P2` · 昇腾分批 `Batch2_NPU_Challenge` |
| **计算特征与求导需求** | 瓶颈模式：`Vector_Bound` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Fluid;Weather;GeneralPDE` · 潜在服务套件：`MindFlow;MindEarth` |
| **从哪来（代表论文 / 项目）** | Berkeley 13 Dwarfs / cuSPARSE gtsv — 批量三对角方程组并行循环规约(Cyclic Reduction) |
| **源模型与关联库 / Issues** | 源模型：`Implicit PDE / ADI Weather Schemes` · 关联库/Issue：`Berkeley Dwarf` |
| **遴选理由** | 隐式PDE/气象ADI方案经典难并行原语, 考验并行算法重构能力 |
| **上游源码血统（Pinned SHA）** | 仓库：`—` · Commit：— · 源文件：— · 符号：— · 协议：`—` |
| **上游 1:1 对齐状态** | 未单独登记 `provenance.yaml`（标准数值/物理原语，通过内置 `self_test()` 解析解/守恒律/gradcheck 验证） |
| 上游库与生态引用 | `Berkeley Dwarf`（经典数值/科学计算标准原语，详见 `docs/authority_quant_summary.md`） |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`lower` (['float32'], shape: `[B, N]`); `diag` (['float32'], shape: `[B, N]`); `upper` (['float32'], shape: `[B, N]`); `rhs` (['float32'], shape: `[B, N]`)
  * **输出（Outputs）**：`x` (['float32'], shape: `[B, N]`)
  * **属性（Attrs）**：无
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.0005` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
