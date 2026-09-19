# CLAUDE.md

项目级记忆文档：记录项目定位、**当前进度**、关键实现事实与决策，供新会话快速重建上下文。
最后更新：2026-09-13。

## 一句话定位

`visual-wheel-imu-PJ` 是一个 EKF 多传感器融合定位系统（命名空间 `WPJ`），融合**轮速计 + IMU（z 轴角速度）+ 视觉（KLT 特征）**。目标是接入类脑视觉前端 **V1-MT**，做**非语义动态物体检测与过滤**（仿生前庭眼动反射 VOR），提升动态场景下的轨迹精度。最终为神经形态 SLAM（neuroSLAM）的空间细胞/头方向细胞/经验地图提供更可靠的位姿输入。

## 当前进度（最重要，先看这里）

权威指南是 **`docs/融合方案落地指南-v2.md`**（V2 已取代 V1，V1 可归档）。它把项目分成阶段 A~F。

- **基线 A（纯轮速 + IMU）**：✅ 已完成并归档。
  - urban31-gangnam（轨迹约 11.2 km）上：位置 ATE RMSE **109.336 m**、航向误差 RMSE **42.132 °**（均值 -27.6°）、RPE RMSE **0.110 m**，漂移占比 0.85%。
  - 距离准（轨迹长度差仅 0.2%），误差主要来自**航向漂移**。
- **阶段 B（轮速 + IMU + 视觉，无 V1-MT）**：🔄 进行中。
  - 视觉管线已**从注释恢复**，由配置开关 `sys_config.enable_visual_update` 控制（默认 false）。
  - **B0**（视觉开、平面约束关）：失败——ATE RMSE 239.162 m，z 从 0 漂到 2636.33 m。原因：视觉状态是 6-DOF，而轮速+单轴 IMU 约束不了 roll/pitch/z。
  - **B1**（视觉开 + 平面约束开，`enable_visual_update: 1` + `enable_plane_update: 1`）：当前配置，待验证。
  - 运行细节见 `docs/B组视觉基线运行指南.md`。
- **阶段 C（+V1-MT mask）**：未开始。
- **阶段 D~F**：未开始（F 空间细胞需先拿到空间细胞代码）。

## 运行环境与工作流

- **代码在 Linux 服务器跑**（`superuser@Rocket`，`~/WYQ/neuroSLAM/code-PJ/visual-wheel-imu-PJ`）；**Windows 本机（`D:\A_Gorger\program\visual-wheel-imu-PJ`）只做设计/改代码**。
- **git 仓库在 Windows**，已推送到 `git@github.com:GogerousMe/neuroSLAM.git`（分支 `main`）。服务器代码用 `git pull` 或手动同步。
- KAIST 数据在 `/media/superuser/LXM1/SLAM数据/KAIST/`。
- 服务器编译：`cmake -S . -B build && cmake --build build -j$(nproc)`（不要复用别处拷贝来的 CMakeCache.txt）。无显示器用 `xvfb-run -a`。

## KAIST 数据（关键格式，务必记住）

```
KAIST/urbanXX/urbanXX-name/          ← 这才是 data_folder
├── global_pose.csv                   ← 真值（在 urbanXX-name/ 层，不在 sensor_data/！）
├── sensor_data/
│   ├── encoder.csv                   ← 无表头：timestamp, left, right
│   ├── xsens_imu.csv                 ← 17 列，见下
│   ├── gps.csv / vrs_gps.csv / fog.csv / data_stamp.csv
└── image/stereo_left/{ns_timestamp}.png   ← 单通道 Bayer，1280×560
```

- **`xsens_imu.csv` 是 17 列**（不是 7 列！之前踩过截断的坑）：
  `[0]=ts, [1..4]=四元数, [5..7]=roll/pitch/yaw(度), [8..10]=陀螺 wx/wy/wz(rad/s), [11..13]=加速度 ax/ay/az(m/s²), [14..16]=磁力计`
  - **wz 在第 10 列**（`line_data_vec[10]`）。曾误改成 `[6]`（那是俯仰角），已修正回 `[8][9][10]`。
  - 判据：`[13]≈9.75≈重力` → `[11..13]` 是加速度 → `[8..10]` 是陀螺。
- **`global_pose.csv`**：`timestamp(ns), R11,R12,R13, x, R21,R22,R23, y, R31,R32,R33, z`（UTM 坐标，13 列）。
- **时间戳单位**：EKF 输出是**秒**（`*1e-9` 转换过），`global_pose.csv`/`xsens_imu.csv` 是**纳秒**。评估脚本已自动 `÷1e9`。

## 融合端代码（visual-wheel-imu-PJ）

- 主流程：`src/FilterFusionSystem.cpp::FeedWheelData()`。
- 轮速+IMU：`EKFPredict`（轮速差分 → delta_dist/delta_yaw）+ `EKFUpdate`（IMU ωz 观测修 yaw）。
- 视觉（已恢复，受 `enable_visual_update` 开关控制）：`AugmentState → KLFTrackImage → VisualUpdater::UpdateState（三角化+视觉残差 EKF）→ MargOldestState → PlaneUpdater`。
- 轨迹输出：`result/trajectory.txt`，格式 `timestamp x y z yaw`（5 列）。
  - **yaw 必须从 `atan2(R_G_O(1,0), R_G_O(0,0))` 提取，不能用 `x_n`**——视觉 `UpdateVW` 只更新 `R_G_O` 不同步 `x_n`。
- 两个入口：`RunCQUData`（自采车 640×480）、`RunKAISATData`（KAIST 1280×560）。

## V1-MT 前端（v1mt/，CARLsim 类脑网络）

- 模块 1 **V1→MT 光流**（`v1mt/v1mt_wyq/src/main_v1toCDS1.cpp`）：MotionEnergy 库（Simoncelli & Heeger 1998）+ CARLsim。MT1CDS 群 `80×80×8`（每像素 8 方向），输出二进制 spike `spk_MT1CDS.dat`。
- 模块 2 **MT→MST 航向**（`v1mt/main_MST-heading-stdp.cpp`）：E-STDP/STDP 学习航向。**v1 暂不用**，留作"纯类脑"扩展。
- **V1-MT 输出是二进制 spike `.dat`**，不是逐帧发放率 TXT。V2 建议优先用 MATLAB `readSpikes()` 或改 C++ 用 SpikeMonitor API 导出，不逆向解析二进制。
- 分辨率代码里 `#define nrX 80`（80×80），另有 `v1mt_108x108.dat`（411MB），需确认实际用哪个。

## V2 指南的核心技术决策（与 V1 的重要区别）

1. **两层融合**：第一层定位融合（轮速+IMU+静态视觉→EKF→位姿）；第二层运动分离融合（V1-MT 观测 + 轮速/IMU 自运动 → 动态 Mask → 过滤第一层特征）。
2. **深度问题**：V1 的"总方向余弦规避深度"是错的。V2 改为**先算旋转光流 → 从观测去除旋转 → 再比平移 FOE/极线方向**（旋转光流不依赖深度，平移方向不依赖深度，只有平移模长依赖深度）。
3. **各向异性降采样**：KAIST 1280×560 不能直接拉成 80×80。V2 用**等比例缩放 + padding**（1280×560→80×35→pad 80×80），`cy'=cy*scale+pad_top`。
4. **三态 Mask**：STATIC / DYNAMIC / UNKNOWN（低响应不硬判静态）。
5. **动态特征分离**：动态 ID 必须走独立 `dynamic_discard_ids`，**不能并入 `lost_pt_ids`**（`VisualUpdater` 会把 lost_pt_ids 拿去三角化）。
6. **帧间相对运动**：用 [t(k-1), t(k)] 帧间积分，不能最近邻取单个 Vx/wz。
7. **实验组**：A=轮速+IMU、B=+视觉、C=+V1-MT mask、D=B+人工理想 Mask（判断理论上限）。
8. **评估**：ATE-2D、航向用**绝对误差**（不用带符号均值）、RPE 用 SE(2) 相对变换（当前脚本的 RPE 太简陋，需按 V2 重写）。

## 评估流程

- `scripts/evaluate_trajectory.py`：加载 `result/trajectory.txt` + `global_pose.csv` → 时间戳对齐（真值 ns÷1e9）→ Umeyama 2D 对齐 → 输出 ATE / 航向误差 / RPE。
- `scripts/inspect_kaist.py`：解析 KAIST 数据目录结构。
- 生成物：`aligned_est.txt`、`aligned_gt.txt`、`trajectory_comparison.svg`（已加入 .gitignore）。

## 已知问题 / 待办

- [ ] **B1 验证**：视觉+平面约束能否跑出比 A 组（109m）更好的结果、且 z 不漂移。
- [ ] **航向误差大（42°，均值 -27.6°）**：可能来源 gyro 零偏、`Q=125`（`FilterFusionSystem.cpp:137`，CQU 用 0.5）、`0.52` 系数（应为 0.5）。待排查。
- [ ] **RANSAC 标签疑点**：`B组视觉基线运行指南.md` 说"未发现 RANSAC"，但 `src/FeatureTracker.cpp` 里确有 `cv::findFundamentalMat(..., FM_RANSAC, ...)`。建议核对实验组标签。
- [ ] 评估脚本的航向"带符号均值"、RPE 需按 V2 修正。
- [ ] V1-MT 二进制 spike 解析、分辨率确认、KAIST 动态片段选取。
- [ ] 把基线 A 数字和 B 组进展回填进 `docs/实验记录.md` 与 V2 状态表。

## 文档索引

- `docs/融合方案落地指南-v2.md` — **权威方案**（阶段 A~F、技术决策、评估体系、风险排查表）。
- `docs/融合方案落地指南-v1.md` — 旧版，可归档。
- `docs/实验记录.md` — 阶段进度与指标台账。
- `docs/B组视觉基线运行指南.md` — B 组编译/运行/验收步骤。
- `docs/V1MT-Fusion-Design.md` — 早期 M0-M7 设计（部分被 V2 修正）。
- `docs/类脑多传感器与 V1-MT 融合架构指南….md`、`docs/neuroSLAM+v1mt….md` — 背景调研。
- `scripts/` — 评估与数据解析脚本。
