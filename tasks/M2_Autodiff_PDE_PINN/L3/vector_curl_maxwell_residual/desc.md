# `M2-L3-05`: `vector_curl_maxwell_residual`

- **主分类 / 级别**：`M2_Autodiff_PDE_PINN` / `L3`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：华为 `MindElec`（昇思电磁仿真套件）、MaxwellNet、PhysicsNeMo

## 数学定义

三维时谐麦克斯韦方程（Time-Harmonic Curl-Curl Maxwell Equation）的 PINN 物理残差算子。给定三维电场网络 $E_\theta: \mathbb{R}^3 \to \mathbb{R}^3$ 与批量三维空间坐标 $X = (x, y, z) \in \mathbb{R}^{N \times 3}$，以及角频率 $\omega$、磁导率 $\mu$ 与介电常数 $\varepsilon$，同步计算电场 $E_\theta(X)$、一阶旋度 $\nabla \times E$ 与二阶双旋度麦克斯韦残差：

$$
\nabla \times E = \begin{pmatrix}
\partial_y E_z - \partial_z E_y \\
\partial_z E_x - \partial_x E_z \\
\partial_x E_y - \partial_y E_x
\end{pmatrix} \in \mathbb{R}^{N \times 3}
$$

$$
r_{\text{Maxwell}}(x) = \nabla \times (\nabla \times E) - \omega^2 \mu \varepsilon\, E \in \mathbb{R}^{N \times 3}
$$

## 契约与优化提示
- 结合了一阶 3D 矢量旋度与二阶双旋度算子 $\nabla \times (\nabla \times E) = \nabla(\nabla \cdot E) - \Delta E$，直接服务于 5G/6G 天线辐射、芯片封装 EMC 与光子谐振腔电磁场 PINN 求解。
- 推荐以 SIREN (`sin`) 作为高频电磁波场激活函数，并支持对网络权重 `(w_in, b_in, w_hid, b_hid, w_out, b_out)` 的反向梯度传播。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M2-L3-05` · `vector_curl_maxwell_residual`（CANN 原型名：`VectorCurlMaxwellResidual`） |
| **主线归属（Track / 范式 / 级别）** | **`Flagship_PINN`** · `M2_Autodiff_PDE_PINN` · **`L3`** · 优先级 `P0` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Hybrid_Cube_Vector` · 求导要求：`2nd_Order_Autodiff` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Electromagnetics` · 潜在服务套件：`MindElec` |
| **从哪来（代表论文 / 项目）** | 华为 MindElec (昇思电磁仿真套件) & MaxwellNet — 3D 电磁场旋度与时谐/时域 Maxwell 方程残差 |
| **源模型与关联库 / Issues** | 源模型：`MindElec, Maxwell/Helmholtz PINNs` · 关联库/Issue：`MindElec, PhysicsNeMo, TorchPhysics` |
| **遴选理由** | 填补SciKernelBench电磁旋度空白, 直接打通华为MindScience五大套件之一的MindElec |
| **上游源码血统（Pinned SHA）** | 仓库：`Qewton-Labs/torchphysics` · Commit：`fc22194196`（完整 SHA `fc2219419686ed717a3e2840c505012f65394ad6`） · 源文件：`src/torchphysics/utils/differentialoperators/differentialoperators.py` · 符号：`rot` · 协议：`Apache-2.0` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 0.000e+00`） |
| 开源仓库与活跃度 | `Qewton-Labs/torchphysics` · Stars: **472★** · 累计 Issue/PR: **52** · 最近提交: `2026-06-12` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **195** · OpenAlex 实测引用: **452**（年均 452/年）· 验活分级: **`T2_Active`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`x` (['float32'], shape: `[N, 3]`); `w_in` (['float32'], shape: `[H, 3]`); `b_in` (['float32'], shape: `[H]`); `w_hid` (['float32'], shape: `[L_hid, H, H]`); `b_hid` (['float32'], shape: `[L_hid, H]`); `w_out` (['float32'], shape: `[3, H]`); `b_out` (['float32'], shape: `[3]`)
  * **输出（Outputs）**：`E` (['float32'], shape: `[N, 3]`); `curl_E` (['float32'], shape: `[N, 3]`); `maxwell_res` (['float32'], shape: `[N, 3]`)
  * **属性（Attrs）**：`omega` (default=`1.0`); `mu` (default=`1.0`); `eps` (default=`1.0`); `activation` (default=`sin`)
* **防作弊红线**：微分/PINN 类算子遵循 `SciKernelBench` 诚实度审计原则：候选实现严禁回退直接调用 `torch.autograd.grad` 偷懒绕过自定义融合导数核；禁止硬编码 case shape 或读取 `golden.py`。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
