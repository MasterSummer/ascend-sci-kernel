# `M1-L3-10`: `differentiable_radon_fbp_ct`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L3`
- **来源模型与代表工作**：`deepinv/deepinv`（`deepinv/physics/tomography.py` 中 `Tomography.A` / `Tomography.fbp` 与 `deepinv/physics/functional/radon.py` 中 `Radon` / `RampFilter` / `IRadon`），医学与工业平行束计算机断层扫描（CT）可微物理正反演核心算子

## 数学定义

与上游 `deepinv/deepinv` 平行束 CT 算子（`Radon` 正向投影 + `RampFilter` 频域斜坡滤波 + `IRadon` 滤波反投影 FBP）逐行对齐的纯 PyTorch 可微实现。给定正方形图像批次 $x \in \mathbb{R}^{B \times C \times W \times W}$ 与扫描角度 $\theta \in \mathbb{R}^{A}$（单位：度）：

1. **几何预处理与平行束 Radon 正向投影**（`Radon.forward`）：
   - 若 `circle=False`：按对角线尺寸 $N_{\text{det}} = \lceil \sqrt{2}\,W \rceil$ 对图像四周做中心对齐零填充（`pad_before = (W + pad)//2 - W//2`）；
   - 若 `circle=True`：$N_{\text{det}} = W$，乘以内切圆掩码 $\mathbf{1}[u^2 + v^2 \le 1]$。
   - 对每个角度 $\theta_a$（弧度 $\alpha_a = \pi \theta_a / 180$）构造仿射旋转矩阵
     $$
     R(\alpha_a) = \begin{bmatrix} \cos\alpha_a & \sin\alpha_a & 0 \\ -\sin\alpha_a & \cos\alpha_a & 0 \end{bmatrix}
     $$
     经 `F.affine_grid(..., align_corners=True)` 与双线性 `F.grid_sample(..., align_corners=True)` 旋转图像后沿射线轴求和，得正弦图（Sinogram）$y \in \mathbb{R}^{B \times C \times N_{\text{det}} \times A}$。
2. **频域 Ramp（Ram-Lak）斜坡滤波**（`RampFilter.forward`）：
   - 沿探测器维零填充至 $P = \max\bigl(64,\; 2^{\lceil \log_2(2 N_{\text{det}}) \rceil}\bigr)$。
   - 构造 Ram-Lak 空域滤波核 $f \in \mathbb{R}^P$：$f[0] = 0.25$，$f[2k+1] = -1 / (\pi n_k)^2$（其余偶索引为 $0$），计算实对称频域滤波器 $H(\omega) = 2\operatorname{Re}\!\bigl(\operatorname{RFFT}(f)\bigr)$。
   - 经 1D `rfft`、频域实虚分别标量乘法与 `irfft` 裁剪回前 $N_{\text{det}}$ 点，得滤波正弦图 $\tilde{y} \in \mathbb{R}^{B \times C \times N_{\text{det}} \times A}$。
3. **滤波反投影（FBP）重构**（`IRadon.forward`）：
   - 在 $[-1, 1]^2$ 均匀网格 $(x_g, y_g)$ 上计算各角度投影坐标 $T_a = x_g \cos\alpha_a - y_g \sin\alpha_a$ 与归一化角度坐标 $X_a = \frac{2a}{A-1} - 1$（$A=1$ 时取 $0$），用 `F.grid_sample(..., align_corners=True)` 从 $\tilde{y}$ 采样并沿 $A$ 维求和。
   - 若 `circle=False`，裁回原尺寸 $W \times W$；若 `circle=True`，对圆外像素置零；随后乘以常数 $\frac{\pi}{2A}$。
   - 若 `fbp_interpolate_boundary=True` 且 `circle=False`（按 `Tomography.fbp`），裁去最外两圈像素后执行 `replicate` 边界填充以消除条纹伪影。

## 契约与优化提示
- 输入图像需为正方形（$H = W \ge 4$），扫描角度 $A \ge 2$；若 `fbp_interpolate_boundary=True` 且 `circle=False`，需满足 $W \ge 5$。
- 全链路仅使用批量 `F.affine_grid`、`F.grid_sample`、`torch.fft.rfft`/`irfft` 与实数运算，无复数矩阵乘，无原地修改，支持对 `x` 的端到端自动微分。
