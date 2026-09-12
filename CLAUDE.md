# CLAUDE.md

项目级记忆文档：记录项目定位、当前状态、V1-MT 融合任务目标与关键实现事实，供后续会话快速重建上下文。

## 一句话定位

`visual-wheel-imu-PJ` 是一个 EKF 多传感器融合定位系统（命名空间 `WPJ`），融合**轮速计 + IMU（z 轴角速度）+ 视觉（KLT 特征）**。目标是接入类脑视觉前端 **V1-MT**，做**非语义动态物体检测与过滤**（仿生前庭眼动反射 VOR），提升动态场景下的轨迹精度。

## 顶层结构

- `app/` `src/` `include/` `config/` — C++ 融合端（本 repo 主代码）
- `v1mt/` — 类脑视觉前端（CARLsim 脉冲神经网络，两个模块）
- `docs/` — 设计文档（融合方案 + 背景调研）
- `result/` — 里程计轨迹输出 txt
- `Thirdparty/GeographicLib` — GPS 经纬高→ENU 转换

## 融合端现状（visual-wheel-imu-PJ）

### 活跃路径（当前能跑）
`src/FilterFusionSystem.cpp::FeedWheelData()` 是主流程：

```
轮速脉冲 → EFK_Predict::wheelpropagator()（左右轮 → delta_dist / delta_yaw）
        → predict()（2D/3D 位姿预测）
        → EKFUpdate(err, Q, &state_)（用 IMU z 轴角速度观测修正 yaw）
        → 写轨迹到 result/*.txt
```

即当前只有 **轮速 + IMU 的 EKF 里程计**在跑（状态为 xy + yaw 的 2D/SE2 模型）。

### 视觉管线（代码完整，但被注释）
`FilterFusionSystem.cpp` 第 126–169 行整条视觉管线被注释：

```
AugmentState（增广相机状态）
→ TrackImage（KLT 特征追踪 + F 矩阵外点剔除）
→ VisualUpdater::UpdateState（三角化 + 视觉残差雅可比 + EKF 更新）
→ MargOldestState（边缘化最老相机状态）
→ PlaneUpdater（地面平面约束，可选）
```

这些模块的 `.cpp` 实现**全部完整**（`FeatureTracker.cpp` / `VisualUpdater.cpp` / `StateAugmentor.cpp` / `StateMarginalizer.cpp` / `Triangulator.cpp`），只是没接进主循环。视觉状态模型是 SE3（滑窗 = 当前轮速位姿 + N 帧相机位姿，见 `include/State.h`）。

### 数据集与入口
- `RunCQUData`：自采车数据，Bayer 格式相机，640×480，`config/CQU.yaml`
- `RunKAISATData`：KAIST（xsens IMU + encoder + GPS），1280×560，`config/KAIST.yaml`

## V1-MT 前端（v1mt/，CARLsim 类脑网络）

分两个模块：

1. **V1→MT 光流**（`v1mt/v1mt_wyq/src/main_v1toCDS1.cpp`）：CARLsim + MotionEnergy 库（Simoncelli & Heeger 1998 运动能量模型）把视频帧转成 V1 复细胞响应，再连到 MT 方向选择性神经元。
   - V1 群：`80×80×84`（28 时空滤波 × 3 尺度）
   - MT1CDS 群：`80×80×8`（每像素 8 方向，45° 间隔）→ 输出 `spk_MT1CDS.dat`
   - 连接权重用 `motionProj1[28][8]` 矩阵（Simoncelli-Heeger 模型的 28→8 投影）

2. **MT→MST 航向**（`v1mt/main_MST-heading-stdp.cpp`）：读 MT 发放率，用 E-STDP/STDP 学习航向（heading），MST 群 4×4，通过 ECJ/PTI 做参数演化。

### 关键实现事实（融合接口，重要）
- V1-MT 的**输出是二进制 spike `.dat`**（CARLsim SpikeMonitor 格式），**不是**设计文档 M2 假设的"每帧一行 80×80×8 的 TXT 发放率"。融合前需先把 binary spike → 逐帧 8 方向发放率矩阵（该解析脚本尚不存在）。
- 代码里分辨率 `#define nrX 80`（80×80），但存在 `v1mt/v1mt_wyq/v1mt_108x108.dat`（411MB，2025-05-05），说明可能已改用 108×108，需确认。
- 输入 `.dat` 是 VisualStimulus 二进制格式（header + 帧数据），由 `scripts/createStimFromImage.m` 等 MATLAB 脚本生成。

## 融合任务目标（VOR 仿生前庭眼动反射）

```
轮速+IMU（本体感觉）→ 预期光流方向 θ_expected
V1-MT（视觉皮层）  → 观测光流方向 θ_observed
cos(θ_expected − θ_observed) < 阈值 → 动态像素 → Mask
用 Mask 过滤动态特征点 → 只用静态点做视觉 EKF 更新
```

关键技巧：只比**方向**不比模长，规避了对场景深度 Z 的依赖（旋转分量方向只依赖像素坐标，平移分量从 FOE 辐射）。

设计文档已规划 M0–M7 八个模块，核心结论：**M0 是闸门**——先用 Python 验证"方向余弦残差能精确标出动态物体"，通过后再动 C++。

## 关键设计文档（docs/）

- `V1MT-Fusion-Design.md` — 最完整的融合设计（M0-M7 模块、数据流、风险、文件清单）
- `类脑多传感器与 V1-MT 融合架构指南….md` — 与 neuroSLAM 前端区别、嵌入点、4 个防坑事项
- `neuroSLAM+v1mt….md` — 背景调研、4 个问题回答、Step1-3 路线
- `IMU_MT光流融合算法设计.pdf` — 光流融合算法设计（即文档里提到的 MT-IMU_Fusion_Algorithm.md）
- `202213021096t-卫丕甲-删减版.pdf` — 毕设/论文删减版

## 已定决策（2026-09-12）

- **v1 不加 MST 层**：用 IMU（ωz）+ 轮速（Vx）当自运动先验；MST 层留作后续"纯类脑"升级（论文未来工作）。
- **验证数据集：KAIST**（有真值 FOG/GPS，满足 M7 评估）。
- **运行环境：Linux 服务器（CUDA + CARLsim）**；本机（Windows）只做方案设计 / 写代码。
- **分辨率：v1 先定 80×80**（mask 只服务稀疏特征点，够用；后续按需升 108/128）。

## 待办（按顺序）

- [ ] 确认 KAIST 片段（26/29/39）里有明显动态物体（否则 mask 全零无法验证）
- [ ] 写 binary spike → 逐帧 8 方向发放率 的解析脚本（M2 前置）
- [ ] M1 补充：用"有效内参"在 80×80 网格上算 θ_expected（见下方 KAIST 各向异性问题）
- [ ] M0 Python 冒烟验证 → 逐步接 KAIST
- [ ] 后续：恢复视觉管线（M6）+ 特征过滤（M5）+ ATE 对比（M7）

## KAIST 特有的关键坑（各向异性降采样）

KAIST 相机 1280×560 → V1-MT 80×80，缩放比 x:16 / y:7，**非均匀压缩会扭曲光流方向**。
解决：M1 用"有效内参" `(fx/16, fy/7, cx/16, cy/7)` 直接在 80×80 网格算 θ_expected，
让 θ_expected 与 θ_observed 同处一个坐标系，再比方向余弦。（CQU 640×480→80×80 是 8×/6×，同病但较轻）
