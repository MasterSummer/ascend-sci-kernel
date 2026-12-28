# `M5-L3-03`: `lbm_d3q19_collision_streaming`

- **主分类 / 级别**：`M5_Mesh_Particle_Sparse` / `L3`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：NVIDIA Warp / Metal-Sci、华为 `MindFlow`、Qian-d'Humières-Lallemand (*1992*) 可微格子玻尔兹曼 CFD 求解器

## 数学定义

在三维均匀周期网格 $(N_x, N_y, N_z)$ 上，采用 SoA（Structure-of-Arrays）布局的 D3Q19 粒子分布函数 $f \in \mathbb{R}^{B \times 19 \times N_x \times N_y \times N_z}$，在单算子内融合 **宏观矩提取 + BGK 碰撞松弛 + 周期拉取迁移（Pull Streaming）**。

1. **D3Q19 离散速度集与权系数**（声速平方 $c_s^2 = \frac{1}{3}$）：
   - $q = 0$：静止 $\mathbf{c}_0 = (0, 0, 0)$，$w_0 = \frac{1}{3}$
   - $q = 1 \dots 6$：6 个面邻 $\mathbf{c}_q \in \{(\pm 1,0,0), (0,\pm 1,0), (0,0,\pm 1)\}$，$w_q = \frac{1}{18}$
   - $q = 7 \dots 18$：12 个棱邻 $\mathbf{c}_q \in \{(\pm 1,\pm 1,0), (\pm 1,0,\pm 1), (0,\pm 1,\pm 1)\}$，$w_q = \frac{1}{36}$
2. **宏观密度与速度矩**：
   $$\rho(\mathbf{x}) = \sum_{q=0}^{18} f_q(\mathbf{x}), \qquad \mathbf{u}(\mathbf{x}) = \frac{1}{\rho(\mathbf{x})}\sum_{q=0}^{18} f_q(\mathbf{x})\,\mathbf{c}_q$$
3. **二阶 Hermite 平衡态分布与 BGK 碰撞**（松弛频率 $\omega = 1/\tau \in (0, 2)$，运动粘性 $\nu = c_s^2(\frac{1}{\omega} - \frac{1}{2})$）：
   $$f_q^{\text{eq}}(\rho, \mathbf{u}) = w_q\,\rho\left(1 + 3(\mathbf{c}_q \cdot \mathbf{u}) + \frac{9}{2}(\mathbf{c}_q \cdot \mathbf{u})^2 - \frac{3}{2}\|\mathbf{u}\|_2^2\right)$$
   $$f_q^*(\mathbf{x}) = (1 - \omega) f_q(\mathbf{x}) + \omega f_q^{\text{eq}}(\rho(\mathbf{x}), \mathbf{u}(\mathbf{x}))$$
4. **周期拉取迁移（Periodic Pull Streaming）**：
   $$f_q^{\text{next}}(\mathbf{x}) = f_q^*\bigl((\mathbf{x} - \mathbf{c}_q) \bmod (N_x, N_y, N_z)\bigr)$$

## 契约与物理性质
- **局部与全局质量/动量严格守恒**：由于 D3Q19 权系数满足 $\sum w_q = 1$、$\sum w_q c_{q,\alpha} c_{q,\beta} = \frac{1}{3}\delta_{\alpha\beta}$，碰撞前后局部质量与动量严格守恒，经周期迁移后全域总质量 $\sum_{\mathbf{x}} \rho$ 与总三维动量 $\sum_{\mathbf{x}} \rho\mathbf{u}$ 严格守恒。
- **均匀平衡态不动点**：若初始场为均匀平衡分布 $f_q^{\text{eq}}(\rho_0, \mathbf{u}_0)$，则任意 $\omega$ 下 $f^{\text{next}} \equiv f$。
- **优化提示**：重点考察 SoA 合并访存、片上寄存器一次性完成 19 通道矩规约与 BGK 碰撞，并融合 Pull/AA-pattern 迁移消除中间张量写回 HBM。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M5-L3-03` · `lbm_d3q19_collision_streaming`（CANN 原型名：`LbmD3q19CollisionStreaming`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M5_Mesh_Particle_Sparse` · **`L3`** · 优先级 `P1` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Memory_Bound` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Fluid` · 潜在服务套件：`MindFlow` |
| **从哪来（代表论文 / 项目）** | NVIDIA Warp / Metal-Sci & 经典可微 LBM 流体求解器 — 格子玻尔兹曼 D3Q19 碰撞-迁移融合核 |
| **源模型与关联库 / Issues** | 源模型：`Differentiable CFD / LBM` · 关联库/Issue：`Metal-Sci, NVIDIA Warp, MindFlow` |
| **遴选理由** | 流体仿真经典LBM融合核, 考验SoA/AA-pattern合并访存与带宽天花板 |
| **上游源码血统（Pinned SHA）** | 仓库：`—` · Commit：— · 源文件：— · 符号：— · 协议：`—` |
| **上游 1:1 对齐状态** | 未单独登记 `provenance.yaml`（标准数值/物理原语，通过内置 `self_test()` 解析解/守恒律/gradcheck 验证） |
| 上游库与生态引用 | `Metal-Sci, NVIDIA Warp, MindFlow`（经典数值/科学计算标准原语，详见 `docs/authority_quant_summary.md`） |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`f` (['float32'], shape: `[B, 19, Nx, Ny, Nz]`)
  * **输出（Outputs）**：`f_next` (['float32'], shape: `[B, 19, Nx, Ny, Nz]`); `rho` (['float32'], shape: `[B, Nx, Ny, Nz]`); `u` (['float32'], shape: `[B, 3, Nx, Ny, Nz]`)
  * **属性（Attrs）**：`omega` (default=`1.0`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.0005` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
