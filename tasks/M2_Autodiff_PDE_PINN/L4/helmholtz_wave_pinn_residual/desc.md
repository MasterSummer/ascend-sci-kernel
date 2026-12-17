# `M2-L4-04`: `helmholtz_wave_pinn_residual`

- **主分类 / 级别**：`M2_Autodiff_PDE_PINN` / `L4`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：SIREN (*Sitzmann et al., NeurIPS 2020*)、华为 `MindElec`、SciKernelBench (*AI4Physics@ICML 2026*)、TorchPhysics

## 数学定义

高频复数标量波场（声学散射、地震频域波场、电磁谐振腔）Helmholtz 方程 PINN 物理残差算子。采用实/虚双通道复数耦合表示 $u_\theta(x) = u_r(x) + i\, u_i(x) \in \mathbb{R}^{N \times 2}$ 与复波数项 $k^2 + i\gamma$（波数 $k$，阻尼/吸收衰减系数 $\gamma$），以及复源项 $f(x) = [f_r(x), f_i(x)] \in \mathbb{R}^{N \times 2}$：

$$
\Delta u(x) + (k^2 + i\gamma)\, u(x) - f(x) = 0
$$

展开为耦合实部与虚部残差：

$$
r_r(x) = \Delta u_r(x) + k^2 u_r(x) - \gamma u_i(x) - f_r(x)
$$

$$
r_i(x) = \Delta u_i(x) + k^2 u_i(x) + \gamma u_r(x) - f_i(x)
$$

其中首层支持 SIREN 高频缩放 $\sin(\omega_0 (W_{\text{in}} x + b_{\text{in}}))$ 以有效拟合高波数振荡波场。

## 契约与优化提示
- 采用双通道 FP32 实数张量显式表达复波场实虚耦合，天然适配 NPU 硬件；单次共享网络主干同步提取实部与虚部的二阶空间拉普拉斯。
- 支持对网络权重 `(w_in, b_in, w_hid, b_hid, w_out, b_out)` 的反向梯度传播。
