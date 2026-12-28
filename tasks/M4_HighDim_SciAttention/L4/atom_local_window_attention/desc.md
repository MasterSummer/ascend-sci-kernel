# `M4-L4-04`: `atom_local_window_attention`

- **主分类 / 级别**：`M4_HighDim_SciAttention` / `L4`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：AlphaFold 3 (*Abramson et al., Nature 2024*, Algorithm 5 & 7 `AtomAttentionEncoder`/`Decoder`)、Boltz-1/2、Protenix

## 数学定义

全原子生物分子结构预测（涵盖蛋白、核酸、共价配体与金属离子）的**分块重叠局部窗口交叉注意力**：将 $N_{\text{atoms}}$ 个原子按查询块大小 $W_q$（如 32）划分为 $N_{\text{blk}} = \lceil N_{\text{atoms}} / W_q \rceil$ 块，每块查询原子仅关注以其为中心的局部键/值窗口 $W_{kv}$（如 128，$W_{kv} \ge W_q$），并注入局部 2D 原子对偏置与 Sigmoid 输出门控，将全原子复杂度由 $O(N_{\text{atoms}}^2)$ 降至线性 $O(N_{\text{atoms}} W_{kv})$。

给定输入：
- 原子级查询、键、值与输出门控 $Q, K, V, G \in \mathbb{R}^{B \times N_{\text{atoms}} \times H \times D}$；
- 分块局部原子对注意力偏置 $B_{\text{pair}} \in \mathbb{R}^{B \times N_{\text{blk}} \times H \times W_q \times W_{kv}}$；
- 二值原子有效掩码 $m \in \{0, 1\}^{B \times N_{\text{atoms}}}$；
- 属性：查询窗口大小 `w_q`（默认 `32`）、键值窗口大小 `w_kv`（默认 `128`，$W_{kv} \ge W_q$）、缩放系数 `scale`（`<= 0` 时自动取 $1/\sqrt{D}$）。

计算公式：
令 $N_{\text{blk}} = \lceil N_{\text{atoms}} / W_q \rceil$，左晕边 $\text{pad}_L = \lfloor (W_{kv} - W_q) / 2 \rfloor$。
对第 $m \in [0, N_{\text{blk}})$ 块内局部查询位置 $u \in [0, W_q)$（对应全局原子 $i = m W_q + u$）和局部键位置 $v \in [0, W_{kv})$（对应全局原子 $j = m W_q + v - \text{pad}_L$）：
$$S_{b,m,h,u,v} = \text{scale} \cdot \langle Q_{b,i,h}, K_{b,j,h} \rangle + B_{\text{pair}, b,m,h,u,v}$$
当键索引越界（$j < 0$ 或 $j \ge N_{\text{atoms}}$）或 $m_{b,j} < 0.5$ 时屏蔽该键，执行安全掩码 Softmax：
$$O_{b,i,h} = m_{b,i} \cdot \sigma(G_{b,i,h}) \odot \sum_{v=0}^{W_{kv}-1} P_{b,m,h,u,v}\, V_{b,j,h}$$

## 契约与优化提示
- 支持 $N_{\text{atoms}}$ 不被 $W_q$ 整除的任意全原子长度，尾部填充与边界越界键自动屏蔽且不产生 `NaN`。
- 与全局带状掩码致密注意力在数学上完全等价，片上滑窗加载 $K, V$ 可彻底避免数万原子级别 OOM。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M4-L4-04` · `atom_local_window_attention`（CANN 原型名：`AtomLocalWindowAttention`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M4_HighDim_SciAttention` · **`L4`** · 优先级 `P1` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Cube_Bound` · 求导要求：`Fwd_Bwd` · 主测精度：`BF16/FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`StructuralBio` · 潜在服务套件：`MindSPONGE` |
| **从哪来（代表论文 / 项目）** | AlphaFold 3 (Nature 2024) & Boltz-1 / Protenix (2024–2025) — 桥接残基 Token 与数万原子坐标的局部窗口注意力 |
| **源模型与关联库 / Issues** | 源模型：`AlphaFold3, Boltz-1/2, Protenix` · 关联库/Issue：`Boltz, Protenix, VitaKernels` |
| **遴选理由** | AF3全原子建模(配体/核酸)引入的新瓶颈, 原子数达数万级极易触发OOM |
| **上游源码血统（Pinned SHA）** | 仓库：`jwohlwend/boltz` · Commit：`b1ebfc46ec`（完整 SHA `b1ebfc46ecf57f5414e0d1a6f9027bbb122c53bc`） · 源文件：`src/boltz/model/layers/pairformer.py` · 符号：— · 协议：`MIT` |
| **上游 1:1 对齐状态** | 未单独登记 `provenance.yaml`（标准数值/物理原语，通过内置 `self_test()` 解析解/守恒律/gradcheck 验证） |
| 开源仓库与活跃度 | `jwohlwend/boltz` · Stars: **4,401★** · 累计 Issue/PR: **780** · 最近提交: `2026-05-29` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **31,526** · OpenAlex 实测引用: **21,409**（年均 10704/年）· 验活分级: **`T1_HighUsage`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`q` (['float32', 'bfloat16', 'float16'], shape: `[B, N_atoms, H, D]`); `k` (['float32', 'bfloat16', 'float16'], shape: `[B, N_atoms, H, D]`); `v` (['float32', 'bfloat16', 'float16'], shape: `[B, N_atoms, H, D]`); `pair_bias` (['float32', 'bfloat16', 'float16'], shape: `[B, N_blk, H, w_q, w_kv]`); `gate` (['float32', 'bfloat16', 'float16'], shape: `[B, N_atoms, H, D]`); `atom_mask` (['float32', 'bfloat16', 'float16'], shape: `[B, N_atoms]`)
  * **输出（Outputs）**：`out` (['float32', 'bfloat16', 'float16'], shape: `[B, N_atoms, H, D]`)
  * **属性（Attrs）**：`w_q` (default=`32`); `w_kv` (default=`128`); `scale` (default=`0.0`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001`, `bfloat16: 0.015625`, `float16: 0.00390625` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
