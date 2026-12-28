# `M4-L4-05`: `earth_3d_shifted_window_attention`

- **主分类 / 级别**：`M4_HighDim_SciAttention` / `L4`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：Microsoft Aurora (`microsoft/aurora`, `aurora/model/swin3d.py` :: `WindowAttention` / `Swin3DTransformerBlock`, *Bodnar et al., Nature 2025*)、Pangu-Weather、MindEarth

## 数学定义

全球三维大气（气压层 $P \times$ 纬度 $H \times$ 经度 $W$）**3D 移位窗口多头自注意力（3D Shifted-Window Attention）**，严格对齐 `microsoft/aurora` `aurora/model/swin3d.py`（`roll` → `pad_3d` → `window_partition_3d` → `WindowAttention` → `window_reverse_3d` → `crop_3d` → 反向 `roll`），精确刻画地球球面物理拓扑：
1. **经度周期环绕（`warped=True`）**：通过 `get_3d_merge_groups()` 合并经度方向跨界区域编号，沿经度轴 $W$ 移位 `-shift_w` 后跨越 $0^\circ / 360^\circ$ 本初子午线的窗口不施加跨界掩码；
2. **气压层与纬度非周期屏蔽**：高空/地表与南北两极并非周期连通，移位后落入同一窗口但来自相对边界或填充区域的 Token 通过 `-100.0` 加性注意力掩码屏蔽；
3. **双侧对称填充与裁切（`pad_3d` / `crop_3d`）**：先循环移位再对不足窗口整倍数的 $(P, H, W)$ 维做前后/上下/左右双侧对称零填充，并将填充区域分配独立分组号防止真实 Token 注意到填充位置。

给定输入：
- 3D 大气网格查询、键、值 $Q, K, V \in \mathbb{R}^{B \times P \times H \times W \times H_{\text{heads}} \times D}$；
- 属性：窗口尺寸 `(wp, wh, ww)`、移位量 `(shift_p, shift_h, shift_w)`、缩放系数 `scale`（`<= 0` 时自动取 $1/\sqrt{D}$）。

计算流程（全过程合并 $(H_{\text{heads}}, D) \to C_{\text{total}}$，严格保证中间张量秩 $\le 8$ 以适配 Ascend CANN 8.3）：
1. 若存在非零移位，先沿 $(P, H, W)$ 循环移位 `(-shift_p, -shift_h, -shift_w)` 并由 `compute_3d_shifted_window_mask(P, H, W, ws, ss, warped=True)` 生成形状 $[n_W, M, M]$ 的加性掩码（有效同组为 `0.0`，跨组/填充为 `-100.0`）。
2. 对 $(P, H, W)$ 执行 `pad_3d` 双侧对称零填充至窗口整倍数 $(P_{\text{pad}}, H_{\text{pad}}, W_{\text{pad}})$，并通过 8D `window_partition_3d` 切分为 $B \cdot n_W$ 个尺寸为 $M = w_p w_h w_w$ 的 3D 窗口。
3. 在每个窗口内执行多头缩放点积注意力：
   $$P = \mathrm{softmax}\!\bigl(\text{scale} \cdot (Q_w K_w^T) + M_{\text{attn}}\bigr),\qquad O_w = P V_w$$
4. 通过 8D `window_reverse_3d` 反拼装、`crop_3d` 裁回 $(P, H, W)$、反向循环移位 `(+shift_p, +shift_h, +shift_w)`，恢复形状 $[B, P, H, W, H_{\text{heads}}, D]$。

## 契约与优化提示
- 禁止构造 9D 张量（昇腾 CANN 8.3 限制张量最大维度为 8 维）；窗口切分与反拼装阶段必须将 `(NumHeads, D)` 合并为单通道维 `C_total`。
- 沿经度轴平移 $k \cdot w_w$ 时输出严格等变；当 `shift_w > 0` 时东经末列与西经首列存在非零梯度耦合，而北极首行与南极末行被 `-100.0` 掩码隔离。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M4-L4-05` · `earth_3d_shifted_window_attention`（CANN 原型名：`Earth3dShiftedWindowAttention`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M4_HighDim_SciAttention` · **`L4`** · 优先级 `P0` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Cube_Bound` · 求导要求：`Fwd_Bwd` · 主测精度：`BF16/FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Weather` · 潜在服务套件：`MindEarth` |
| **从哪来（代表论文 / 项目）** | Pangu-Weather 盘古气象 (Bi et al., Nature 2023, 华为云) & Aurora (Bodnar et al., Nature 2025, 微软) — 3D 地球专属移位窗口注意力 |
| **源模型与关联库 / Issues** | 源模型：`Pangu-Weather, Aurora` · 关联库/Issue：`MindEarth, Aurora, Pangu-Weather` |
| **遴选理由** | 同时命中华为盘古气象与微软Aurora, 原生3D移位切片严重浪费HBM带宽 |
| **上游源码血统（Pinned SHA）** | 仓库：`microsoft/aurora` · Commit：`52c7c1ef00`（完整 SHA `52c7c1ef001a20a9bd128ed232173014de0cc583`） · 源文件：`aurora/model/swin3d.py` · 符号：`WindowAttention / Swin3DTransformerBlock` · 协议：`MIT` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 4.441e-16`） |
| 开源仓库与活跃度 | `microsoft/aurora` · Stars: **1,060★** · 累计 Issue/PR: **217** · 最近提交: `2026-12-21` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **8,575** · OpenAlex 实测引用: **1,044**（年均 1044/年）· 验活分级: **`T1_HighUsage`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`q` (['float32', 'bfloat16', 'float16'], shape: `[B, P, H, W, NumHeads, D]`); `k` (['float32', 'bfloat16', 'float16'], shape: `[B, P, H, W, NumHeads, D]`); `v` (['float32', 'bfloat16', 'float16'], shape: `[B, P, H, W, NumHeads, D]`)
  * **输出（Outputs）**：`out` (['float32', 'bfloat16', 'float16'], shape: `[B, P, H, W, NumHeads, D]`)
  * **属性（Attrs）**：`wp` (default=`2`); `wh` (default=`6`); `ww` (default=`12`); `shift_p` (default=`1`); `shift_h` (default=`3`); `shift_w` (default=`6`); `scale` (default=`0.0`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001`, `bfloat16: 0.015625`, `float16: 0.00390625` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->
