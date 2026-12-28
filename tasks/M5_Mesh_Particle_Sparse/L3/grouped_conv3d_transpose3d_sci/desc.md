# `M5-L3-08`: `grouped_conv3d_transpose3d_sci`

- **主分类 / 级别**：`M5_Mesh_Particle_Sparse` / `L3`
- **来源模型与代表工作**：`MIC-DKFZ/nnUNet` (*Isensee et al., Nature Methods 2021*; commit `f672540abfed7dbb76e99974192ee09f6a4abdcd`)、昇腾痛点 `Ascend/pytorch#52` & `#85`（3D 分组卷积与 3D 转置卷积上采样组合）

## 数学定义

在三维医学影像分割（CT / MRI 体积分割，如 nnU-Net 3D FullRes 解码器）与三维科学体数据重建中，对五维体特征张量 $x \in \mathbb{R}^{B \times C_{\text{in}} \times D \times H \times W}$ 连续执行标准 nnU-Net 3D 解码上采样块：

1. **分组 3D 空间卷积**（`groups` $\in \{1, 2, 4, 8\}$）：
   $$h_1 = \operatorname{Conv3d}\bigl(x;\; W_{\text{conv}}, b_{\text{conv}}, \text{stride}=1, \text{padding}=p_{\text{conv}}, \text{groups}=g\bigr) \in \mathbb{R}^{B \times C_{\text{mid}} \times D' \times H' \times W'}$$
2. **3D 实例归一化**（每样本每通道在 $(D', H', W')$ 空间维独立计算均值与有偏方差，含仿射缩放偏移）：
   $$\mu_{b,c} = \frac{1}{D'H'W'}\sum_{d,h,w} h_1[b,c,d,h,w], \qquad \sigma^2_{b,c} = \frac{1}{D'H'W'}\sum_{d,h,w}\bigl(h_1[b,c,d,h,w] - \mu_{b,c}\bigr)^2$$
   $$h_2[b,c,d,h,w] = \gamma_c \frac{h_1[b,c,d,h,w] - \mu_{b,c}}{\sqrt{\sigma^2_{b,c} + \varepsilon}} + \beta_c$$
3. **LeakyReLU 激活**：
   $$h_3 = \operatorname{LeakyReLU}(h_2;\; \alpha)$$
4. **3D 转置卷积上采样**（`up_stride` $= 2$ 典型 2x 体素上采样，支持分组 `up_groups`）：
   $$y = \operatorname{ConvTranspose3d}\bigl(h_3;\; W_{\text{deconv}}, b_{\text{deconv}}, \text{stride}=s_{\text{up}}, \text{padding}=0, \text{groups}=g_{\text{up}}\bigr)$$

## 契约与物理性质
- **严格等价于标准 PyTorch 模块序列**：与 `nn.Sequential(nn.Conv3d, nn.InstanceNorm3d(affine=True), nn.LeakyReLU, nn.ConvTranspose3d)` 在 FP64 下实现 1:1 精确对齐（`< 1e-12`）。
- **多形态硬件覆盖**：覆盖 `groups` $\in \{1, 2, 4, 8\}$、步长 2 的 3D 转置卷积、非对齐素数/奇数 $(D, H, W)$ 体尺寸以及 FP32 / BF16 混合精度。
- **融合与内存优化提示**：将 `InstanceNorm3d` + `LeakyReLU` 融合至 `Conv3d` 输出片上写回路径，并在 `ConvTranspose3d` 中采用隐式 GEMM / Winograd / col2im 融合可显著降低 5D 特征图 HBM 流量。
