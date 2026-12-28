# `M3-L4-02`: `cg_fully_connected_tp_conv`

- **主分类 / 级别**：`M3_Equivariant_Tensor` / `L4`（P1，昇腾挑战 Batch2）
- **来源模型与代表工作**：DiffDock (*Corso et al., ICLR 2023*)、NequIP (*Nat. Commun. 2022*)、NVIDIA cuEquivariance、OpenEquivariance (*SIAM ACDA 2025*)

## 数学定义

将 3D 等变图网络中的**全连接（`"uvw"`）Clebsch-Gordan 张量积**与**边到节点图消息聚合（Scatter Sum / Mean）**深度融合，避免显式物化尺寸高达 $[E, (L_{\text{out}}+1)^2, C_{\text{out}}]$ 的边级中间张量导致显存溢出（OOM）。

给定节点不可约表示特征 $X \in \mathbb{R}^{N \times D_1 \times C_{\text{in}}}$（$D_1 = (L_1+1)^2$）、边球谐特征 $Y \in \mathbb{R}^{E \times D_2}$（$D_2 = (L_2+1)^2$）、每条边上的全连接通道耦合权重 $W \in \mathbb{R}^{E \times P \times C_{\text{in}} \times C_{\text{out}}}$，以及图拓扑边索引 `src_idx` $\in \{0, \dots, N-1\}^E$、`dst_idx` $\in \{0, \dots, N-1\}^E$：

1. **有效 $O(3)$ 宇称守恒路径集合** $\mathcal{P} = \{(l_1, l_2, l_3) : |l_1 - l_2| \le l_3 \le \min(l_1 + l_2, L_{\text{out}}),\; (l_1 + l_2 + l_3) \equiv 0 \pmod{2}\}$。
2. **全连接 CG 边消息构造**（对每条边 $e$，源节点 $s_e = \text{src}[e]$）：
   $$
   m^{(l_3)}_{e, m_3, o} = \sum_{p = (l_1, l_2, l_3) \in \mathcal{P}} \alpha_p \sum_{i=0}^{C_{\text{in}}-1} W_{e, p, i, o} \sum_{m_1, m_2} C^{(l_1, l_2, l_3)}_{m_1, m_2, m_3} \, X^{(l_1)}_{s_e, m_1, i} \, Y^{(l_2)}_{e, m_2}
   $$
   其中 $\alpha_p = 1 / \sqrt{N_{\text{paths}}(l_3)}$。
3. **融合边到节点图规约**（目标节点 $v \in \{0, \dots, N-1\}$）：
   $$
   \text{out}_{v} = \frac{1}{\text{norm}_v} \sum_{e:\, \text{dst}[e] = v} m_e, \qquad
   \text{norm}_v = \begin{cases} 1, & \text{reduce}=\text{"sum"} \\ \max(\deg(v), 1), & \text{reduce}=\text{"mean"} \end{cases}
   $$

## 契约与优化提示
- 严格满足全局 $SO(3)/O(3)$ 等变性及图节点置换等变性。
- 融合核可按目标节点或边分块在线执行 `gather -> CG -> uvw GEMM -> scatter_add`，将峰值显存由 $O(E \cdot D_{\text{out}} \cdot C_{\text{out}})$ 降至 $O(N \cdot D_{\text{out}} \cdot C_{\text{out}})$。
- 需支持对 `node_feats`、`edge_sh`、`edge_weights` 的前向与反向梯度计算。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M3-L4-02` · `cg_fully_connected_tp_conv`（CANN 原型名：`CgFullyConnectedTpConv`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M3_Equivariant_Tensor` · **`L4`** · 优先级 `P1` · 昇腾分批 `Batch2_NPU_Challenge` |
| **计算特征与求导需求** | 瓶颈模式：`Irregular_Sparse` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Materials;Chemistry;StructuralBio` · 潜在服务套件：`MindChemistry` |
| **从哪来（代表论文 / 项目）** | DiffDock (Corso et al., ICLR 2023) & NVIDIA cuEquivariance — 融合全连接 CG 张量积与边聚合以防显存溢出 |
| **源模型与关联库 / Issues** | 源模型：`NequIP, DiffDock` · 关联库/Issue：`cuEquivariance, OpenEquivariance` |
| **遴选理由** | 将张量积与图消息聚合融合, 避免物化巨型边中间特征触发OOM |
| **上游源码血统（Pinned SHA）** | 仓库：`e3nn/e3nn` · Commit：`2aa7f58440`（完整 SHA `2aa7f58440a06b15352a2cbce01fa4c26f824969`） · 源文件：`e3nn/o3/_spherical_harmonics.py`, `e3nn/o3/_wigner.py`, `e3nn/o3/_linear.py` · 符号：— · 协议：`MIT` |
| **上游 1:1 对齐状态** | 未单独登记 `provenance.yaml`（标准数值/物理原语，通过内置 `self_test()` 解析解/守恒律/gradcheck 验证） |
| 开源仓库与活跃度 | `e3nn/e3nn` · Stars: **1,295★** · 累计 Issue/PR: **543** · 最近提交: `2026-02-13` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **651,574** · OpenAlex 实测引用: **703**（年均 176/年）· 验活分级: **`T1_HighUsage`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`node_feats` (['float32', 'bfloat16', 'float16'], shape: `[N, (lmax_in + 1)^2, C_in]`); `edge_sh` (['float32', 'bfloat16', 'float16'], shape: `[E, (lmax_sh + 1)^2]`); `edge_weights` (['float32', 'bfloat16', 'float16'], shape: `[E, P, C_in, C_out]`); `src_idx` (['int64'], shape: `[E]`); `dst_idx` (['int64'], shape: `[E]`)
  * **输出（Outputs）**：`out` (['float32', 'bfloat16', 'float16'], shape: `[N, (lmax_out + 1)^2, C_out]`)
  * **属性（Attrs）**：`lmax_in` (default=`2`); `lmax_sh` (default=`2`); `lmax_out` (default=`2`); `reduce` (default=`sum`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001`, `bfloat16: 0.015625`, `float16: 0.00390625` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
