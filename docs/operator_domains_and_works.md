# 79 个 AI4Sci 标准算子：70 个昇腾原生主线 + 9 个 FP64 拓展（暂不做）

> 本表与 [`catalog/operators_v2.csv`](../catalog/operators_v2.csv) 保持 100% 同步。主线 **70 题**（`Core_NPU_Native`）全部面向昇腾 NPU 原生支持的 `FP32 / BF16 / FP16 / Complex64` 执行（宿主机 CPU 仍可用 FP64 算参考真值）；强依赖 FP64 的 **9 题**（`Extended_FP64_Deferred`）单列在文末拓展区，**当前阶段不做**，保留作为后续 Emulated-FP64（双 FP32 / Ozaki）或 GPU 拓展储备。

## M1. 谱变换与 FFT 家族（★ 旗舰主线 1）（主线 16 个）

| 编号 | 算子名 | 级别 | 优先级 | 金标准模式 | 精度 | 适用科学领域与具体场景 | 知名代表工作（顶刊/顶会/年份）及用途 |
| :--- | :--- | :-: | :-: | :-: | :--- | :--- | :--- |
| `M1-L2-01` | `batched_fft_1d_mixed_radix` | L2 | **P0** | `Mode_A` | `FP32/Complex64` | 全球气象网格(720×1440)、分子模拟 PME 网格(96/120/144)、射电天文与医疗成像 | FourCastNet (Pathak et al., 2022) / OpenMM & MindSPONGE PME — 非 2 幂次真实物理网格的混合基数 FFT |
| `M1-L2-03` | `batched_fft_1d_small_shared` | L2 | **P0** | `Mode_A` | `FP32/Complex64` | 所有多维 FFT 底座、音频/雷达/地震波信号处理、电磁频谱分析、气象经度变换 | cuFFT / 华为 CANN ops-fft (Stockham NPU FFT) — 片上小尺寸 1D 蝶形变换构成多维谱方法基石 |
| `M1-L3-01` | `batched_rfft_irfft_2d_3d_mixed_radix` | L3 | **P0** | `Mode_A` | `FP32/Complex64` | 3D 湍流仿真、分子动力学长程静电(PME)、量子化学 DFT、地震波正演与医学成像 | Metal-Sci (ICML DL4Code) / FNO (ICLR 2021) / gpu4pyscf (JCTC 2025) — 2D/3D 科学网格通用正逆实数 FFT |
| `M1-L3-02` | `stockham_matrix_fft_tensorcore` | L3 | **P0** | `Mode_A` | `FP16/BF16/FP32` | 超长基因组序列、高分辨率气象/流体谱求解器、昇腾 NPU/GPU 矩阵核加速信号处理 | FlashFFTConv (Fu et al., ICLR 2024) & 华为 CANN ops-fft — 用 Bailey 四步法/Stockham 矩阵分解把 FFT 搬上 Tensor Core/Cube |
| `M1-L3-03` | `dct_dst_fast_poisson_solver` | L3 | **P0** | `Mode_A` | `FP32` | 不可压缩流体 CFD 压力投影、芯片热/静电场泊松求解、图像处理无缝融合 | 不可压缩 Navier-Stokes 投影法求解器 / MindFlow — 在 Neumann/Dirichlet 壁面边界下 O(N log N) 解泊松方程 |
| `M1-L3-04` | `fno_2d_spectral_conv` | L3 | **P0** | `Mode_A` | `FP32/Complex64` | 2D 流体力学(Darcy/Navier-Stokes)、地下水渗流、气象短临预报、工业物理场代理模型 | FNO (Li et al., ICLR 2021) & TurboFNO (SC 2025) — 标志性神经算子，SC 2025 提出片上融合 FFT-CGEMM-iFFT |
| `M1-L3-05` | `real_spherical_harmonic_transform` | L3 | **P0** | `Mode_A` | `FP32` | 全球中短期气象预报、气候长期模拟、天体物理宇宙微波背景(CMB)与行星大气仿真 | SFNO / FourCastNet v2 (Bonev et al., ICML 2023, NVIDIA torch-harmonics) — 用球面谐波解决全球经纬网格两极奇点 |
| `M1-L3-06` | `afno_block_diag_spectral_mlp` | L3 | P1 | `Mode_A` | `FP16/FP32/Complex64` | 全球高分辨率气象预报、多通道视觉/遥感科学图像、大规模物理场时空预测 | AFNO (Guibas et al., ICLR 2022) & FourCastNet (2022) — 频域块对角 MLP + 软阈值实现全球 0.25° 气象预报 |
| `M1-L3-07` | `wavelet_2d_3d_dwt_wno` | L3 | P1 | `Mode_A` | `FP32` | 含激波/裂纹/不连续介质的流体与固体 PDE、地震勘探反演、天文图像去噪 | Wavelet Neural Operator / WNO (Tripura & Chakraborty, 2022) & WDNO (ICLR 2025) — 用局部化小波克服 FNO 周期性缺陷 |
| `M1-L3-08` | `complex_spectral_trunc_mul` | L3 | **P0** | `Mode_A` | `FP32/Complex64` | 流体/气象神经算子、基因组长卷积、分子长程静电、地震波频域滤波 | FNO (Li et al., ICLR 2021) / TurboFNO (SC 2025) — 在频域对低频模式做截断与复数通道 CGEMM 权重乘法 |
| `M1-L4-01` | `flash_fft_long_conv` | L4 | **P0** | `Mode_A_CacheLarge` | `BF16/FP32` | 全基因组 DNA 建模(百万碱基上下文)、长周期气象/天文时序、长音频与生物信号 | Evo 2 (Arc Institute / NVIDIA, Nature 2026) & FlashFFTConv (ICLR 2024) — 支撑 1M–4M 碱基单核苷酸分辨率基因组大模型 |
| `M1-L4-02` | `nufft_2d_3d_kaiser_bessel` | L4 | **P0** | `Mode_B` | `FP32/Complex64` | 冷冻电镜(Cryo-EM)三维蛋白重构、非笛卡尔 MRI 快速重建、射电天文干涉成像(VLBI) | CryoDRGN (Zhong et al., Nature Methods 2021) & cuFINUFFT (Shih et al., IPDPSW 2021 Best Paper) — 非均匀采样点的可微频域重建 |
| `M1-L4-03` | `fno_3d_spectral_conv` | L4 | P1 | `Mode_A_CacheLarge` | `FP32/Complex64` | 3D 湍流演化解算、航空航天 3D 流场代理模型、3D 弹性波/地震传播预测 | 3D-FNO (Li et al., ICLR 2021) / NVIDIA PhysicsNeMo — 直接在 3D 时空体积场学习全局频域算子映射 |
| `M1-L4-04` | `vector_spherical_harmonic_transform` | L4 | P1 | `Mode_A` | `FP32` | 全球大气风场(经向/纬向风)、海洋表层环流、地磁场与太阳表面矢量场建模 | SFNO (Bonev et al., ICML 2023) / NVIDIA torch-harmonics — 保持球面切向矢量场的旋转协变性 |
| `M1-L4-05` | `disco_spherical_conv` | L4 | P1 | `Mode_A` | `FP32` | 局地强对流极端天气、球面遥感/全天空天文巡天、球面局部几何流体仿真 | DISCO (Ocampo et al., ICLR 2023, 集成于 torch-harmonics) — 兼顾球面等变性与局部精细特征提取 |
| `M1-L5-01` | `pme_full_bspline_fft_force` | L5 | **P0** | `Mode_A_CacheLarge` | `FP32` | 生物大分子动力学(蛋白/膜/水体系)、电解液/电池离子传输、长程机器学习力场 | torch-pme (Loche et al., JCP 2025) & MindSPONGE (Zhang et al., 2022) — 工业标准粒子网格 Ewald 长程静电求解 |

## M2. 微分算子与 PINN / ODE / PDE 求解家族（★ 旗舰主线 2）（主线 18 个）

| 编号 | 算子名 | 级别 | 优先级 | 金标准模式 | 精度 | 适用科学领域与具体场景 | 知名代表工作（顶刊/顶会/年份）及用途 |
| :--- | :--- | :-: | :-: | :-: | :--- | :--- | :--- |
| `M2-L1-01` | `pinn_activation_deriv_fused` | L1 | **P0** | `Mode_A` | `FP32` | 所有 PINN 物理场网络、隐式神经表示(INR)、高频波场(声学/电磁/地震波)拟合 | SIREN (Sitzmann et al., NeurIPS 2020) & PINNs (Raissi et al., JCP 2019) — 光滑激活及一二阶导是 PINN 精度基石 |
| `M2-L3-01` | `batched_laplacian_autodiff` | L3 | **P0** | `Mode_A` | `FP32` | 热传导、泊松/静电场、流体粘性扩散项、量子薛定谔方程与几乎所有二阶椭圆/抛物 PDE | PINNs (Raissi et al., JCP 2019) & SciKernelBench (ICML 2026 Workshop) — 二阶 PDE 最核心算子，也是 torch.compile 最大盲区 |
| `M2-L3-02` | `batched_jacobian_autodiff` | L3 | P1 | `Mode_A` | `FP32` | 连续介质力学变形梯度、多变量耦合流体/等离子体方程、动力学系统稳定性分析 | DeepXDE (Lu et al., SIAM Review 2021) & SciKernelBench (ICML 2026 Workshop) — 矢量物理场全 Jacobian 计算 |
| `M2-L3-03` | `vector_convection_divergence` | L3 | P1 | `Mode_A` | `FP32` | 不可压缩流体质量守恒、气动外形绕流、大气对流与激波 Burgers 方程 | MindFlow (华为昇思流体套件) & SciKernelBench (ICML 2026 Workshop) — Navier-Stokes 非线性对流与散度项 |
| `M2-L3-04` | `symmetric_gradient_matrix_divergence` | L3 | P1 | `Mode_A` | `FP32` | 航空结构应力分析、土木/机械弹性变形、生物软组织超弹性与断裂力学仿真 | TorchPhysics / SciKernelBench (ICML 2026 Workshop) — 连续介质力学应变张量与应力平衡方程核心算子 |
| `M2-L3-05` | `vector_curl_maxwell_residual` | L3 | **P0** | `Mode_A` | `FP32` | 芯片封装电磁兼容(EMC)、5G/6G 天线辐射、光子晶体与超表面电磁波仿真 | 华为 MindElec (昇思电磁仿真套件) & MaxwellNet — 3D 电磁场旋度与时谐/时域 Maxwell 方程残差 |
| `M2-L3-06` | `mesh_cotangent_laplacian_gradient` | L3 | P2 | `Mode_A` | `FP32` | CAD 复杂曲面流体/热仿真、计算机图形学几何处理、心脏电生理曲面 PDE | NVIDIA PhysicsNeMo-Mesh (原 Modulus) — 直接在三角/四面体网格上定义离散微分算子 |
| `M2-L3-07` | `time_dependent_burgers_heat_residual` | L3 | **P0** | `Mode_A` | `FP32` | 瞬态热传导演化、1D/2D 粘性激波 Burgers 方程、对流-扩散瞬态输运问题 | PINNs (Raissi et al., JCP 2019) & SciKernelBench (AI4Physics@ICML 2026) — 空间二阶导与时间一阶导耦合的轻量化时变 PDE 标杆 |
| `M2-L3-08` | `fourier_feature_encoding_deriv` | L3 | P1 | `Mode_A` | `FP32` | 多尺度湍流/传热、高频电磁散射、高频地质波场与复杂几何物理场建模 | Fourier Features (Tancik et al., NeurIPS 2020) & Wang et al. (CMAME 2021) — 克服 PINN 低频谱偏差(Spectral Bias) |
| `M2-L3-09` | `batched_spatial_gradient_jvp` | L3 | **P0** | `Mode_A` | `FP32` | 热传导通量计算、一阶平流/输运方程、势能场求保守力、所有物理场梯度提取 | PINNs (Raissi et al., JCP 2019) & SciKernelBench (AI4Physics@ICML 2026) — 最基础的一阶空间物理导数算子 |
| `M2-L3-10` | `normal_derivative_boundary` | L3 | P1 | `Mode_A` | `FP32` | 散热片/发动机热流边界(Neumann)、固体力学表面载荷、声学硬壁面反射条件 | TorchPhysics / SciKernelBench (AI4Physics@ICML 2026) — 物理边值问题法向导数约束的标准原语 |
| `M2-L4-01` | `pinn_navier_stokes_residual` | L4 | **P0** | `Mode_A` | `FP32` | 工业管道/机翼/汽车流场重建、心血管血流仿真、涡激振动流体预测 | PINNs (Raissi et al., JCP 2019) & 华为 MindFlow / SciKernelBench (ICML 2026) — 流体力学最具代表性的完整 PINN 残差 |
| `M2-L4-02` | `deep_ritz_contact_interface_residual` | L4 | P1 | `Mode_A` | `FP32` | 材料相场演化、齿轮/轴承接触力学、多相流与复合材料不连续界面 PDE | Deep Ritz Method (Weinan E & Yu, Commun. Math. Stat. 2018) & SciKernelBench (ICML 2026) — 变分能量最小化与界面/接触约束 |
| `M2-L4-03` | `inverse_pinn_param_identification_step` | L4 | P1 | `Mode_A` | `FP32` | 地震波地下介质波速反演、无损探伤缺陷识别、流体粘性系数与边界热源反推 | Hidden Fluid Mechanics (Raissi et al., Science 2020) — 仅靠少量浓度观测反演完整 3D 速度与压力场 |
| `M2-L4-04` | `helmholtz_wave_pinn_residual` | L4 | P1 | `Mode_A` | `FP32/Complex64` | 高频声学散射、地震频域波场正演、微波/光子谐振腔电磁场求解 | SIREN (NeurIPS 2020) & SciKernelBench (AI4Physics@ICML 2026) — 高波数 Helmholtz 方程需 SIREN/复数耦合拉普拉斯求解 |
| `M2-L4-05` | `multi_subdomain_xpinn_interface_residual` | L4 | P1 | `Mode_A` | `FP32` | 复杂工业几何分区仿真(多子域 XPINN)、多材料拼接热/力学场、参数化几何代理求解 | XPINNs (Jagtap & Karniadakis, CiCP 2020) & SciKernelBench (AI4Physics@ICML 2026) — 多子域交界面通量连续性与参数化 PDE 拼装 |
| `M2-L5-01` | `forward_mode_laplacian_propagation` | L5 | **P0** | `Mode_A` | `FP32` | 多电子量子波函数(数十上百维)、高维 HJB 最优控制方程、高维金融 Black-Scholes PDE | Forward Laplacian / folx (Li et al., Nature Machine Intelligence 2024) — 解决高维拉普拉斯 O(D) 维度灾难的里程碑算法 |
| `M2-L5-02` | `neural_ode_adjoint_rk4_step` | L5 | P2 | `Mode_A` | `FP32` | 连续时间物理系统演化、化学反应轨迹学习、气候降尺度与可控动力学最优控制 | Neural ODE (Chen et al., NeurIPS 2018 Best Paper) — 用连续伴随法以 O(1) 显存反传长时域 ODE 梯度 |

## M3. 对称群等变与高阶张量缩并（主线 10 个）

| 编号 | 算子名 | 级别 | 优先级 | 金标准模式 | 精度 | 适用科学领域与具体场景 | 知名代表工作（顶刊/顶会/年份）及用途 |
| :--- | :--- | :-: | :-: | :-: | :--- | :--- | :--- |
| `M3-L1-01` | `radial_bessel_cutoff_basis` | L1 | **P0** | `Mode_A` | `FP32` | 固态电池/催化剂/合金材料势函数、有机小分子构象能量预测、分子对接 | DimeNet (Gasteiger et al., ICLR 2020) & MACE (NeurIPS 2022) — 用贝塞尔径向基与平滑截断编码原子间距 |
| `M3-L2-01` | `spherical_harmonics_3d` | L2 | **P0** | `Mode_A` | `FP32` | 所有 3D 旋转等变分子/材料 GNN、蛋白质 3D 结构表征、点云 3D 几何感知 | Tensor Field Networks (Thomas et al., 2018) & NVIDIA cuEquivariance — 将 3D 方向矢量投影到 SO(3) 球谐基 |
| `M3-L2-02` | `wigner_d_rotation` | L2 | P1 | `Mode_A` | `FP32` | 大规模异相催化材料筛选(OC20/OC22)、通用原子基础模型、高阶角动量分子力场 | eSCN (Passaro & Zitnick, ICML 2023) & EquiformerV2 (ICLR 2024) — 动态旋转特征以将 SO(3) 卷积降阶为 SO(2) |
| `M3-L3-01` | `deepmd_tabulate_descriptor` | L3 | P1 | `Mode_B` | `FP32` | 亿级原子大规模分子动力学(水相变、合金凝固、核材料辐照损伤模拟) | DeePMD-kit (Lu et al., Gordon Bell Prize 2020 / CPC 2021) — 多项式查表压缩核支撑破纪录的亿原子第一性原理精度 MD |
| `M3-L3-02` | `irreps_layout_transpose_linear` | L3 | P1 | `Mode_A` | `BF16/FP32` | 高通量材料计算、大规模分子动力学 MLIP 推理加速 | NVIDIA cuEquivariance (2024–2025) — 改变不可约表示内存排布(ir_mul)以释放 GPU 合并访存带宽 |
| `M3-L4-01` | `cg_channelwise_tensor_product` | L4 | **P0** | `Mode_A_CacheLarge` | `FP32` | 通用机器学习力场(电池/催化/MOF/药物分子)、分子对接与 3D 分子生成 | NequIP (Batzner et al., Nature Communications 2022) & OpenEquivariance (SIAM ACDA 2025) — 等变 GNN 核心算子，占时常超 50% |
| `M3-L4-02` | `cg_fully_connected_tp_conv` | L4 | P1 | `Mode_A_CacheLarge` | `FP32` | 蛋白质-小分子盲对接、多体催化剂力场、3D 等变扩散生成模型 | DiffDock (Corso et al., ICLR 2023) & NVIDIA cuEquivariance — 融合全连接 CG 张量积与边聚合以防显存溢出 |
| `M3-L4-03` | `mace_symmetric_contraction` | L4 | **P0** | `Mode_A_CacheLarge` | `FP32` | 跨元素周期表通用原子势(MACE-MP-0)、有机分子力场(MACE-OFF)、极化材料模拟 | MACE (Batatia et al., NeurIPS 2022) — 通过高阶对称张量缩并仅用两层消息传递即可达到超高力场精度 |
| `M3-L4-04` | `so2_equivariant_conv` | L4 | **P0** | `Mode_A` | `BF16/FP32` | 全周期表通用原子基础模型、催化表面吸附能预测、金属有机框架(MOF)筛选 | EquiformerV2 (Liao et al., ICLR 2024) & Meta FAIRChem UMA (2025) — SO(2) 降阶使高阶 L>=6 大规模训练可行 |
| `M3-L5-01` | `equivariant_mp_force_backward` | L5 | **P0** | `Mode_A_CacheLarge` | `FP32` | 分子动力学轨迹积分、晶格热导率/弹性模量/相图计算、反应过渡态搜索 | MACE (NeurIPS 2022) & Meta FAIRChem UMA (2025) — 能量对坐标求导算保守力与位力应力是 MD 模拟的绝对核心 |

## M4. 科学高维交互与物理注意力（主线 13 个）

| 编号 | 算子名 | 级别 | 优先级 | 金标准模式 | 精度 | 适用科学领域与具体场景 | 知名代表工作（顶刊/顶会/年份）及用途 |
| :--- | :--- | :-: | :-: | :-: | :--- | :--- | :--- |
| `M4-L2-01` | `protein_k_nearest_edge_features` | L2 | P2 | `Mode_A` | `FP32` | 从头蛋白质序列设计(逆折叠)、酶改造与抗体亲和力优化 | ProteinMPNN (Dauparas et al., Science 2022) — 提取蛋白骨架 k-NN 局部几何特征指导高成功率蛋白设计 |
| `M4-L3-01` | `attention_with_pair_bias` | L3 | **P0** | `Mode_A` | `BF16/FP32` | 蛋白-配体-核酸全生物分子复合物结构预测、药物靶点结合构象生成 | AlphaFold 3 (Abramson et al., Nature 2024) & Boltz-1 (MIT, 2024) — Pairformer 与扩散模块核心注意力层 |
| `M4-L3-02` | `outer_product_mean` | L3 | **P0** | `Mode_A` | `BF16/FP32` | 多序列比对(MSA)共进化信息提取、蛋白质单体与多聚体结构预测 | AlphaFold 2 (Jumper et al., Nature 2021, 2024 诺贝尔化学奖) & OpenFold (Nature Methods 2024) — 将 MSA 投影到 2D Pair 残基对表征 |
| `M4-L3-03` | `msa_pair_weighted_averaging` | L3 | P1 | `Mode_A` | `BF16/FP32` | 轻量化 MSA 进化信息融合、大型生物分子复合物结构预测 | AlphaFold 3 (Nature 2024) & Protenix (ByteDance Seed, 2025) — 替代 AF2 昂贵 MSA 行注意力的精简核心模块 |
| `M4-L3-04` | `fape_rigid_frame_loss` | L3 | P1 | `Mode_A` | `FP32` | 蛋白质 3D 折叠监督训练、抗体环区精修与刚体结构对齐评估 | AlphaFold 2 (Nature 2021) & 华为 MindSPONGE — SE(3) 不变刚体框架点误差损失，决定折叠 3D 精度 |
| `M4-L3-05` | `transolver_physics_attention` | L3 | **P0** | `Mode_A` | `BF16/FP32` | 百万网格工业汽车外气动阻力、飞机机翼升力、工业结构力学与通用非规则几何 PDE | Transolver (Wu et al., ICML 2024) — 物理切片注意力突破百万级非规则网格 Transformer 算力瓶颈 |
| `M4-L3-06` | `hyena_short_long_gated_conv` | L3 | P1 | `Mode_A` | `BF16/FP32` | 长上下文 DNA/RNA 基因调控元件预测、全基因组变异致病性评估与合成生物学设计 | Evo 2 (Nature 2026) & HyenaDNA (Nguyen et al., NeurIPS 2023) — 紧邻长 FFT 卷积的高频门控短卷积融合块 |
| `M4-L4-01` | `triangle_multiplicative_update` | L4 | **P0** | `Mode_A_CacheLarge` | `BF16/FP32` | 蛋白质折叠、蛋白-小分子药物对接、RNA/DNA 复合物三维结构预测 | AlphaFold 2/3 (Nature 2021/2024) & GPU MODE BioML TriMul 竞赛 — 强制 2D 残基距离满足三角不等式，结构生物头号算子 |
| `M4-L4-02` | `triangle_self_attention` | L4 | **P0** | `Mode_A_CacheLarge` | `BF16/FP32` | 超长蛋白复合物结构预测、大分子药物研发(抗体-抗原复合物) | AlphaFold 2/3 (Nature 2021/2024) & DeepSpeed4Science (Microsoft, 2023) — 显存爆炸核心点，定制核可降显存 13× |
| `M4-L4-03` | `invariant_point_attention` | L4 | **P0** | `Mode_A` | `FP32/BF16` | 蛋白质 3D 骨架生成(扩散/流匹配)、从头设计功能蛋白与结合体 | AlphaFold 2 (Nature 2021) & RFdiffusion (Watson et al., Nature 2023) — 在 3D 刚体局部坐标系下做几何等变注意力 |
| `M4-L4-04` | `atom_local_window_attention` | L4 | P1 | `Mode_A_CacheLarge` | `BF16/FP32` | 含化学修饰、共价配体、金属离子与核酸的全原子级生物分子结构预测 | AlphaFold 3 (Nature 2024) & Boltz-1 / Protenix (2024–2025) — 桥接残基 Token 与数万原子坐标的局部窗口注意力 |
| `M4-L4-05` | `earth_3d_shifted_window_attention` | L4 | **P0** | `Mode_A` | `BF16/FP32` | 全球中期天气预报、台风路径预测、空气质量与海洋波浪全球大气基础模型 | Pangu-Weather 盘古气象 (Bi et al., Nature 2023, 华为云) & Aurora (Bodnar et al., Nature 2025, 微软) — 3D 地球专属移位窗口注意力 |
| `M4-L4-06` | `bi_directional_ssm_scan_genomics` | L4 | P2 | `Mode_A` | `BF16/FP32` | 双链 DNA 基因表达预测、表观遗传学与非编码区突变效应分析 | Caduceus (Schiff et al., ICML 2024) — 引入 DNA 双螺旋反向互补等变性的双向长序列状态空间扫描 |

## M5. 网格、粒子力场与稀疏数值计算（主线 13 个）

| 编号 | 算子名 | 级别 | 优先级 | 金标准模式 | 精度 | 适用科学领域与具体场景 | 知名代表工作（顶刊/顶会/年份）及用途 |
| :--- | :--- | :-: | :-: | :-: | :--- | :--- | :--- |
| `M5-L1-01` | `lennard_jones_coulomb_pair_force` | L1 | **P0** | `Mode_A` | `FP32` | 经典生物大分子动力学(蛋白/脂膜/溶剂)、液体/气体热力学性质与软物质模拟 | OpenMM (Eastman et al.) & 华为 MindSPONGE (2022) — 分子模拟最经典的短程范德华与截断库仑相互作用核 |
| `M5-L1-02` | `md_velocity_verlet_fire_step` | L1 | P2 | `Mode_A` | `FP32` | 分子动力学微正则/正则系综时间步演化、晶体结构弛豫与药效团几何优化 | NVIDIA ALCHEMI / nvalchemiops & TorchSim (2025) — 消除 MD 积分步小 Kernel 调度延迟 |
| `M5-L2-01` | `bonded_angle_dihedral_force` | L2 | P1 | `Mode_A` | `FP32` | 蛋白质/核酸全原子力场(AMBER/CHARMM)、高分子聚合物链动力学模拟 | 华为 MindSPONGE (CUDA & Ascend 原生定制核) & OpenMM — 维持共价键长、键角与二面角扭转的经典力学项 |
| `M5-L2-02` | `dft_d3_bj_dispersion_correction` | L2 | P1 | `Mode_B` | `FP32` | 有机分子晶体堆积、层状二维材料(石墨烯/MoS2)、主客体分子识别与 MOF 气体吸附 | DFT-D3(BJ) (Grimme et al., JCC 2011) & NVIDIA nvalchemiops (2025) — 弥补 DFT 与 MLIP 缺失的长程范德华色散力 |
| `M5-L2-03` | `segmented_scatter_reduce` | L2 | **P0** | `Mode_A` | `FP32` | 所有 3D 分子/晶体 GNN、非结构化网格 CFD/FEM 代理模型、气象图网络消息聚合 | PyTorch Geometric / torch-scatter (Fey & Lenssen, ICLR Workshop 2019) — 不规则变长邻域特征聚合与原子力累加底座 |
| `M5-L2-04` | `stencil_3d_high_order_fd` | L2 | **P0** | `Mode_A` | `FP32` | 石油地震波正演与逆时偏移(RTM)、航空声学/CFD 有限差分、电磁 FDTD 时域仿真 | Metal-Sci (ICML DL4Code) & 经典 3D 有限差分 CFD/地震波求解器 — 衡量 GPU/NPU 片上 Halo 缓存与带宽极限 |
| `M5-L3-01` | `pbc_cell_list_neighbor_search` | L3 | **P0** | `Mode_B` | `FP32` | 所有短程分子动力学、机器学习力场(MACE/NequIP/DeePMD)、光滑粒子流体(SPH) | vesin / NVIDIA nvalchemiops (2025) & MindSPONGE — O(N) 周期边界 GPU 空间哈希邻域搜索，杜绝 CPU 同步与 O(N^2) OOM |
| `M5-L3-02` | `fused_edge_graph_attention_sddmm_spmm` | L3 | **P0** | `Mode_A` | `BF16/FP32` | 全球 10 天高分辨率气象预报、飞机/血管非结构化网格流体力学与布料/弹性体物理仿真 | GraphCast (Lam et al., Science 2023) & MeshGraphNets (Pfaff et al., ICLR 2021) — 二十面体/非结构化网格边注意力消息传递 |
| `M5-L3-03` | `lbm_d3q19_collision_streaming` | L3 | P1 | `Mode_A` | `FP32` | 多孔介质渗流(岩石/燃料电池)、微流控芯片、汽车整车瞬态外气动噪声仿真 | NVIDIA Warp / Metal-Sci & 经典可微 LBM 流体求解器 — 格子玻尔兹曼 D3Q19 碰撞-迁移融合核 |
| `M5-L3-04` | `ewald_reciprocal_sum` | L3 | P1 | `Mode_A` | `FP32` | 离子液体、电化学固液界面、电池电解质与含电荷转移的机器学习力场 | CACE-LES (Cheng, Nature Communications / arXiv 2024) & torch-pme (JCP 2025) — 潜在 Ewald 求和免 DFT 电荷标签捕捉长程静电 |
| `M5-L3-05` | `tridiagonal_batched_thomas_cr_solver` | L3 | P2 | `Mode_A` | `FP32` | 气象/海洋隐式 ADI 时间推进、紧致高阶有限差分滤波、流体边界层隐式求解 | Berkeley 13 Dwarfs / cuSPARSE gtsv — 批量三对角方程组并行循环规约(Cyclic Reduction) |
| `M5-L4-01` | `mpm_p2g_g2p_bspline_transfer` | L4 | P1 | `Mode_B` | `FP32` | 雪/沙/泥石流大变形连续介质仿真、软体机器人可微控制与逆向物理参数辨识 | DiffTaichi (Hu et al., ICLR 2020) & NVIDIA Warp — 物质点法粒子-网格双向 B-spline 传递与可微物理仿真 |
| `M5-L5-01` | `bvh_spatial_query_barycentric_interp` | L5 | P2 | `Mode_B` | `FP32` | 工业复杂 CAD 汽车/涡轮叶片 3D 流场代理模型、点云与体网格跨模态几何映射 | GINO (Li et al., NeurIPS 2023) & NVIDIA PhysicsNeMo-Mesh — BVH 空间查询将任意非结构化网格映射到规整潜空间 |

## 拓展区：强依赖 FP64 算子（`Extended_FP64_Deferred`，共 9 个，当前暂不做）

| 编号 | 算子名 | 原分类 | 级别 | 金标准模式 | 精度需求 | 适用场景 | 知名代表工作 |
| :--- | :--- | :--- | :-: | :-: | :--- | :--- | :--- |
| `M1-L2-02` | `chebyshev_spectral_diff_transform` | `M1_Spectral_FFT` | L2 | `Mode_A` | `FP64/FP32` | 壁面湍流边界层、流体管道仿真、固体力学高精度非周期 PDE 谱元法(SEM) | Dedalus / Shen 等 Chebyshev 伪谱法框架 — 在非周期边界利用 Chebyshev-Gauss-Lobatto 点实现指数级收敛 |
| `M1-L5-02` | `batched_fft_3d_fp64_high_precision` | `M1_Spectral_FFT` | L5 | `Mode_A_CacheLarge` | `FP64/Complex128` | 量子化学周期性 DFT 密度拟合、流体直接数值模拟(DNS)、高精度天体物理谱仿真 | gpu4pyscf (JCTC 2025) FFTDF 模块 — 周期体系电子密度与库仑势变换刚需 FP64 3D FFT |
| `M2-L3-11` | `stiff_ode_chemical_kinetics_residual` | `M2_Autodiff_PDE_PINN` | L3 | `Mode_A` | `FP64/FP32` | 航空燃烧化学反应动力学、大气化学演化、药代动力学与细胞代谢网络(刚性 ODE) | Stiff-PINN (Ji et al., JPCA 2021) — 解决多组分化学反应时间尺度跨越数个量级的刚性 ODE 求解 |
| `M3-L4-05` | `tensor_network_hyper_contraction` | `M3_Equivariant_Tensor` | L4 | `Mode_B` | `FP64/Complex128/FP32` | 量子多体凝聚态物理(磁性/超导)、大规模量子电路张量模拟、高维物理场压缩 | NVIDIA cuQuantum / cuTensorNet (2023–2025) — 支撑超算级随机量子电路与二维量子自旋系统模拟 |
| `M5-L4-02` | `matrix_free_pcg_spmv_step` | `M5_Mesh_Particle_Sparse` | L4 | `Mode_A` | `FP64/FP32` | 隐式非线性有限元(FEM)结构力学、大型不可压缩 CFD 压力泊松与拓扑优化 | NVIDIA AmgX / Warp & 隐式可微物理求解器 — 无矩阵 SpMV + 伴随隐式微分实现 O(1) 显存反向传播 |
| `M6-L3-01` | `batched_slater_logdet_inverse` | `M6_SciLinAlg_Quantum` | L3 | `Mode_A` | `FP64/FP32` | 原子/小分子电子基态与激发态第一性原理精确求解、键断裂化学反应能垒计算 | FermiNet (Pfau et al., PRR 2020, DeepMind) & Psiformer (ICLR 2023) — 神经网络量子蒙特卡洛 Slater 行列式核心算子 |
| `M6-L3-02` | `statevector_fused_multiqubit_gate` | `M6_SciLinAlg_Quantum` | L3 | `Mode_B` | `Complex64/Complex128` | 变分量子本征求解(VQE)量子化学模拟、量子算法验证与含噪量子线路仿真 | NVIDIA cuQuantum / cuStateVec & 华为 MindQuantum — 共享内存多比特门融合大幅减少 2^n 态矢量显存读写 |
| `M6-L4-01` | `dft_xc_grid_orbital_contraction` | `M6_SciLinAlg_Quantum` | L4 | `Mode_B` | `FP64/FP32` | 大分子(千原子级)密度泛函理论(DFT)计算、AI 神经交换关联泛函(Neural XC)研发 | gpu4pyscf (Wu et al., JCTC 2025) & DM21 (DeepMind, Science 2021) — 实空间数值积分网格与高斯轨道的密度/势能缩并 |
| `M6-L5-01` | `gaussian_eri_4center_integral` | `M6_SciLinAlg_Quantum` | L5 | `Mode_B` | `FP64` | 从头算量子化学(Hartree-Fock / 杂化 DFT)、药物小分子精准构象能量与反应机理 | gpu4pyscf (Wu et al., JCTC 2025) — 量子化学最耗时的 4 中心双电子排斥积分 CUDA 定制内核 |
