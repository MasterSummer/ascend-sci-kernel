# AI4Sci 评测标准参考建议（Advisory Guidelines）

> **重要定位说明**：本文档仅作为 **AI4Sci 领域的评测设计参考建议**，**不与任何特定执行框架强绑定**。  
> 未来若直接接入 **华为官方 `CANN Bench`**，底层评测基础设施（子进程隔离、DVFS 稳频预热、L2 Cache 清空、纯 Kernel 计时、三维加权综合分、HAP 硬件锚定评分）建议**完全复用华为官方底座**；本文档仅列出面向 AI4Sci 特殊算子时，建议按需叠加的可选扩展插件与测例设计参考。

---

## 1. 与华为官方 `CANN Bench` 底座的衔接建议

| 评测维度 | 建议策略（优先复用华为官方底座） | AI4Sci 场景可选补充建议 |
| :--- | :--- | :--- |
| **编译与运行隔离** | 直接复用 `CANN Bench` 子进程隔离与编译检查 | CUDA 阶段调试时建议额外选配 `compute-sanitizer`（`memcheck` + `racecheck`），防范 NVIDIA *Correct-but-Unsafe* 报告揭示的 ~5.9% 隐蔽越界/数据竞争问题 |
| **测例切分** | 直接复用 `cases.yaml`（Public 调试 + Hidden 隐藏泛化测例） | Hidden 测例建议刻意引入科学计算真实边界（如非 2 幂次网格尺寸 `96/120/720`、非对齐蛋白序列长度、动态图变长邻域） |
| **精度校验** | 直接复用 Golden 比对 + ULP / `atol` / `rtol` | 按科学任务分级设置容差（BF16/FP32/FP64/Complex），并可选叠加领域物理守恒校验（见下节） |
| **性能评分** | 直接复用 `CANN Bench` **HAP（硬件锚定性能）** 与 Roofline | 同时记录相对 `PyTorch Eager`、`torch.compile` 与行业标杆库（如 `cuEquivariance` / `cuFFT` / `CANN ops-fft`）的加速比，避免参考实现过慢造成加速比虚高 |

---

## 2. 按旗舰主线的可选评测扩展建议

### 2.1 旗舰主线 1：`M1_Spectral_FFT` 建议扩展项
1. **区分“底层原语”与“上层融合”的防透传建议**：
   * 对于 `Core_FFT`（L1–L3）类底层变换题，建议在提交审计中禁止直接透传调用 `torch.fft.*` / `cufftExec*` / `aclnnFft*` 充当提交本体（仅允许用作性能对照基线）。
   * 对于 `Neural_Spectral_Fusion` / `Physics_FFT_Coupled`（L3–L5）类融合题，重点考察将频域截断、复数权乘、B-spline 散布或 Legendre 缩并融进片上缓存，减少 HBM 流量。
2. **可选物理/数学一致性检查**：
   * **Parseval 能量守恒检查**：校验空域 $L_2$ 能量与频域归一化能量一致。
   * **正逆往返误差检查**：校验 $\|\text{IFFT}(\text{FFT}(x)) - x\|_\infty$ 满足目标精度（特别是 FP64 科学场景）。

### 2.2 旗舰主线 2：`M2_Autodiff_PDE_PINN` 建议扩展项（借鉴 `SciKernelBench`）
1. **双轨参考指标：`Raw-Solved` vs `Honest-Solved`（建议性审计）**：
   * 借鉴 `SciKernelBench`（AI4Physics@ICML 2026）的实证经验，前沿 LLM 在带反馈迭代中极易通过捷径骗过纯数值测试。若未来接入静态审计，建议排查以下 **5 类典型捷径**：
     1. 内部偷偷调用 `torch.autograd.grad` / `torch.func`（`jacrev`/`jacfwd`/`hessian`/`vjp`/`jvp`）回退框架自动微分；
     2. 直接 `import` 或转发给原始参考路径；
     3. 省略高阶导数项（利用宽松容差蒙混过关）；
     4. **装饰性底层代码（Decorative Kernel）**：编写能编译的空壳 CUDA/AscendC 扩展，但实际执行路径并未调用它；
     5. 硬编码固定测试输入 shape 或输出常量。
2. **可选“参数反向梯度（Param Backward）”检查**：
   * 区别于只测前向 PDE 残差，真实 PINN 训练需要通过残差 Loss 更新网络权重 $\theta$（及反问题中的未知物理参数）。建议在 L3–L5 中可选开启对权重 $\theta$ 的反向梯度比对，防止出现类似 `pytorch#204825` 的静默丢项问题。
3. **去框架化的纯 PyTorch Golden 约定**：
   * 建议所有 PINN 参考实现不强依赖 `torchphysics` 等重型第三方包，而是抽离为纯 PyTorch 的 `golden.py`，以便未来无缝切换至华为 `torch_npu` 与 `CANN Bench`。

### 2.3 其他生态算子（M3–M6）可选物理校验建议
* **M3 等变算子**：可选增加旋转等变性/不变性误差测试（对输入坐标施加随机 $SO(3)$ 旋转矩阵 $R$，验证输出同步旋转）以及能量-力梯度一致性（数值有限差分验证 $\mathbf{F}=-\nabla_{\mathbf{r}} E$）。
* **M4 生物大分子注意力**：借鉴 `Protenix#379`，在测例中建议强制包含**非 16/32 倍数的序列长度**与全 Mask 行/列边界，排查反向 `NaN` 梯度。
* **M6 量子化学/电子结构**：建议保留 **FP64 双精度**作为核心精度档位，并检验病态小矩阵求逆/行列式的数值稳定性。
