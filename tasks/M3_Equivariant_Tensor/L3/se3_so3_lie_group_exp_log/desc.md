# `M3-L3-05`: `se3_so3_lie_group_exp_log`

- **主分类 / 级别**：`M3_Equivariant_Tensor` / `L3`（v1.1 源码落地）
- **来源模型与代表工作**：`pypose/pypose` (`se3_Exp`, `SE3_Log`, `so3_Exp`, `SO3_Log`, `so3_Jl`, `so3_Jl_inv`, `SE3_Matrix`, *Wang et al., CVPR 2023*)、SE(3)-Diffusion / FrameDiff / AlphaFold2 刚体框架、机器人 SLAM 位姿优化

## 数学定义

严格遵循 **`pypose/pypose`** (`pypose/lietensor/operation.py` 与 `pypose/lietensor/basics.py`) 约定实现批量 **$SO(3)$ 与 $SE(3)$ 李群-李代数指数映射（`Exp`）、对数映射（`Log`）及 $4 \times 4$ 齐次变换矩阵转换**：

- 李代数约定：$\mathfrak{so}(3)$ 旋转向量 $\boldsymbol{\phi} \in \mathbb{R}^3$，$\mathfrak{se}(3)$ 螺旋向量 $\boldsymbol{\xi} = [\boldsymbol{\tau}, \boldsymbol{\phi}] \in \mathbb{R}^6$（平移切向量在前，旋转向量在后）。
- 李群约定：$SO(3)$ 单位四元数 $\mathbf{q} = [q_x, q_y, q_z, q_w] \in \mathbb{R}^4$（`xyzw`），$SE(3)$ 位姿 $\mathbf{X} = [\mathbf{t}, \mathbf{q}] \in \mathbb{R}^7$。

1. **Taylor 稳定的 $SO(3)$ 指数与左雅可比矩阵**（$\theta = \|\boldsymbol{\phi}\|_2$，$K = [\boldsymbol{\phi}]_\times$，小角阈值 $\theta \le \varepsilon^{1/4}$ 采用截断 Taylor 展开以消除 $0/0$ 奇异与大数相消）：
   $$
   \mathrm{Exp}_{SO(3)}(\boldsymbol{\phi}) = \left[\frac{\sin(\theta/2)}{\theta}\boldsymbol{\phi},\; \cos(\theta/2)\right], \qquad
   J_l(\boldsymbol{\phi}) = I + \frac{1-\cos\theta}{\theta^2} K + \frac{\theta - \sin\theta}{\theta^3} K^2
   $$
   $$
   \mathrm{Exp}_{SE(3)}([\boldsymbol{\tau}, \boldsymbol{\phi}]) = \left[J_l(\boldsymbol{\phi})\,\boldsymbol{\tau},\; \mathrm{Exp}_{SO(3)}(\boldsymbol{\phi})\right]
   $$
2. **Taylor 稳定的 $SO(3)$ 对数与左雅可比逆矩阵**（$\mathbf{q} = [\mathbf{v}, w]$，$v = \|\mathbf{v}\|_2$）：
   $$
   \mathrm{Log}_{SO(3)}(\mathbf{q}) =
   \begin{cases}
   \dfrac{2\arctan(v / w)}{v}\,\mathbf{v}, & v > \varepsilon^{1/4},\; |w| > \varepsilon \\
   \dfrac{\operatorname{pm}(w)\,\pi}{v}\,\mathbf{v}, & v > \varepsilon^{1/4},\; |w| \le \varepsilon \\
   2\left(\dfrac{1}{w} - \dfrac{v^2}{3w^3}\right)\mathbf{v}, & v \le \varepsilon^{1/4}
   \end{cases}
   $$
   $$
   J_l^{-1}(\boldsymbol{\phi}) = I - \tfrac{1}{2} K + \frac{1 - \tfrac{\theta}{2}\cot(\theta/2)}{\theta^2} K^2, \qquad
   \mathrm{Log}_{SE(3)}([\mathbf{t}, \mathbf{q}]) = \left[J_l^{-1}(\boldsymbol{\phi})\,\mathbf{t},\; \boldsymbol{\phi}\right]
   $$
3. **四元数到旋转/刚体齐次矩阵**（`SO3_Matrix` / `SE3_Matrix`）：
   $$
   R(\mathbf{q}) = 2 w (w I + [\mathbf{v}]_\times) - I + 2 \mathbf{v}\mathbf{v}^\top, \qquad
   T(\mathbf{X}) = \begin{bmatrix} R(\mathbf{q}) & \mathbf{t} \\ \mathbf{0}^\top & 1 \end{bmatrix} \in \mathbb{R}^{4 \times 4}
   $$

## 契约与优化提示
- 支持四种模式 `mode` $\in \{\text{"se3\_exp"}, \text{"se3\_log"}, \text{"so3\_exp"}, \text{"so3\_log"}\}$ 与任意前导批维 `(*, D_in)`，统一返回 `(out, matrix)`（其中 `matrix` 为 `(*, 4, 4)` 齐次矩阵）。
- 严格满足矩阵指数恒等式 $T(\mathrm{Exp}_{SE(3)}(\boldsymbol{\xi})) = \exp([\boldsymbol{\xi}]^\wedge)$、主分支可逆性 $\mathrm{Log}(\mathrm{Exp}(\boldsymbol{\xi})) = \boldsymbol{\xi}$（$\|\boldsymbol{\phi}\| < \pi$）及正交性 $R^\top R = I, \det R = 1$。
- 全分支均可用无分支 `where` 掩码向量化融合在单次片上寄存器 Pass 内完成，避免多阶段小张量 HBM 写回。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M3-L3-05` · `se3_so3_lie_group_exp_log`（CANN 原型名：`Se3So3LieGroupExpLog`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M3_Equivariant_Tensor` · **`L3`** · 优先级 `P0` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Vector_Bound` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`StructuralBio;RoboticsSim;Materials` · 潜在服务套件：`MindSPONGE;General_AI4Sci` |
| **从哪来（代表论文 / 项目）** | PyPose (Wang et al., CVPR 2023, 10.0k PyPI/30d, 560 issues) & RFdiffusion (Nature 2023, 3,835 cites) |
| **源模型与关联库 / Issues** | 源模型：`PyPose, RFdiffusion, FrameFlow, Theseus` · 关联库/Issue：`pypose/pypose, RosettaCommons/RFdiffusion` |
| **遴选理由** | 3D 蛋白扩散生成与流形机器人共享核心原语，小角度奇点 Taylor 分支与三角函数融合对 NPU 极友好 |
| **上游源码血统（Pinned SHA）** | 仓库：`pypose/pypose` · Commit：`00c174f01c`（完整 SHA `00c174f01cb316d0a29ac47e13310d51eb117112`） · 源文件：`pypose/lietensor/operation.py` · 符号：`se3_Exp / SE3_Log / so3_Exp / SO3_Log / so3_Jl / so3_Jl_inv / SE3_Matrix / SO3_Matrix4x4` · 协议：`Apache-2.0` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 0.000e+00`） |
| 开源仓库与活跃度 | `pypose/pypose` · Stars: **1,631★** · 累计 Issue/PR: **560** · 最近提交: `2026-12-18` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **9,972** · OpenAlex 实测引用: **85**（年均 28/年）· 验活分级: **`T1_HighUsage`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`x` (['float32', 'bfloat16', 'float16'], shape: `[*, D_in]`)
  * **输出（Outputs）**：`out` (['float32', 'bfloat16', 'float16'], shape: `[*, D_out]`); `matrix` (['float32', 'bfloat16', 'float16'], shape: `[*, 4, 4]`)
  * **属性（Attrs）**：`mode` (default=`se3_exp`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001`, `bfloat16: 0.015625`, `float16: 0.00390625` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
