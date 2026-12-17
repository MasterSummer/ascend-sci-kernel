# `M4-L4-05`: `earth_3d_shifted_window_attention`

- **主分类 / 级别**：`M4_HighDim_SciAttention` / `L4`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：Pangu-Weather 盘古气象 (*Bi et al., Nature 2023*, 华为云)、Aurora (*Bodnar et al., Nature 2025*, 微软)、MindEarth

## 数学定义

全球三维大气（气压层 $P \times$ 纬度 $H \times$ 经度 $W$）专属 **3D 移位窗口多头自注意力（3D Earth-Specific Shifted-Window Attention）**，精确刻画地球球面物理拓扑：
1. **经度周期环绕（Cyclic Longitude Wrap）**：沿经度轴 $W$ 移位 `-shift_w` 后跨越 $0^\circ / 360^\circ$ 本初子午线的窗口**不施加跨界掩码**，允许东西经边界自然交互；
2. **气压层与纬度非周期屏蔽（Non-Cyclic P/H Masking）**：高空/地表与南北两极并非周期连通，移位后落入同一窗口但来自相对边界的 Token 通过区域编号掩码严格禁止跨界注意；
3. **地球专属 3D 位置偏置（Earth-Specific 3D Bias）**：偏置表显式依赖于**绝对气压窗口索引 $p_w$ 与绝对纬度窗口索引 $h_w$** 以及窗口内 3D 相对坐标 $(\Delta p, \Delta h, \Delta w)$，而沿**经度窗口索引 $w_w$ 严格平移不变**。

给定输入：
- 3D 大气网格查询、键、值 $Q, K, V \in \mathbb{R}^{B \times P \times H \times W \times H_{\text{heads}} \times D}$；
- 地球专属 3D 偏置表 $B_{\text{earth}} \in \mathbb{R}^{N_{pw} \times N_{hw} \times H_{\text{heads}} \times (2 w_p - 1) \times (2 w_h - 1) \times (2 w_w - 1)}$，其中 $N_{pw} = \lceil P / w_p \rceil$，$N_{hw} = \lceil H / w_h \rceil$；
- 属性：窗口尺寸 `(wp, wh, ww)`、移位量 `(shift_p, shift_h, shift_w)`、缩放系数 `scale`（`<= 0` 时自动取 $1/\sqrt{D}$）。

计算流程：
1. 对非周期维 $P, H$ 尾部补零至 $(P_{\text{pad}}, H_{\text{pad}}) = (N_{pw} w_p, N_{hw} w_h)$ 并记录有效点掩码 `valid`；经度维满足 $W \bmod w_w = 0$。
2. 沿 $(P, H, W)$ 循环移位 `(-shift_p, -shift_h, -shift_w)` 并切分为 $(N_{pw}, N_{hw}, N_{ww})$ 个尺寸为 $M = w_p w_h w_w$ 的 3D 窗口。
3. 在每个窗口 $(p_w, h_w, w_w)$ 内计算注意力：
   $$S_{b,p_w,h_w,w_w,h,u,v} = \text{scale} \cdot \langle Q_u, K_v \rangle + B_{\text{earth}}[p_w, h_w, h, \Delta p_{uv}, \Delta h_{uv}, \Delta w_{uv}]$$
   仅允许满足 `reg_p[u] == reg_p[v]`、`reg_h[u] == reg_h[v]` 且 `valid[v]` 的键参与 Softmax。
4. 窗口反拼装、反向循环移位 `(+shift_p, +shift_h, +shift_w)` 并裁回 $[B, P, H, W, H_{\text{heads}}, D]$。

## 契约与优化提示
- 沿经度轴平移 $k \cdot w_w$ 时输出严格等变；当 `shift_w > 0` 时东经末列（$w = W - 1$）与西经首列（$w = 0$）存在非零梯度耦合，而北极首行（$h = 0$）与南极末行（$h = H - 1$）耦合严格为零。
- 原生 PyTorch `torch.roll` + 3D 切片拼接会产生多次全网格 HBM 拷贝；将 3D 坐标移位索引映射直接融合至注意力核内可大幅降低带宽占用。
