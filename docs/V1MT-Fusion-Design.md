# V1-MT 动态特征过滤融合方案 —— 技术设计文档

## 一、方案总览

### 1.1 目标

将 V1-MT 类脑光流网络与现有轮速+IMU 里程计融合，在 SLAM 前端实现**非语义的动态物体检测与过滤**，提升动态环境下的轨迹精度。

### 1.2 核心原理（仿生前庭-眼动反射 VOR）

```
轮速计+IMU (本体感觉)  →  预测"背景应该怎么流"  →  预期光流场
                                                      │
                                                 方向余弦对比
                                                      │
V1-MT 网络 (视觉皮层)   →  提取"实际图像怎么流"  →  观测光流场
                                                      │
                                               差异 = 动态物体 → Mask
```

### 1.3 整体数据流

```
┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐
│ 里程计    │    │ 相机图像  │    │ V1-MT    │    │ GPS      │
│ 100Hz    │    │ 10Hz     │    │ 离线运行  │    │ 1Hz      │
└────┬─────┘    └────┬─────┘    └────┬─────┘    └────┬─────┘
     │               │               │               │
     ▼               ▼               ▼               │
┌────────────┐  ┌────────────┐  ┌────────────┐       │
│ EKF 预测   │  │ 图像序列    │  │ 8方向响应   │       │
│ Vx, ωz     │  │ 640×480    │  │ 80×80×8    │       │
└─────┬──────┘  └──────┬─────┘  └──────┬─────┘       │
      │                │               │              │
      ▼                │               ▼              │
┌──────────────┐       │       ┌──────────────┐       │
│ 预期光流计算  │       │       │ 观测光流计算  │       │
│ θ_expected   │       │       │ θ_observed   │       │
│ (80×80)      │       │       │ (80×80)      │       │
└──────┬───────┘       │       └───────┬──────┘       │
       │               │               │              │
       └───────────────┼───────────────┘              │
                       ▼                              │
               ┌──────────────┐                       │
               │ Mask 生成    │                       │
               │ cosΔθ < 阈值  │                       │
               │ (80×80)      │                       │
               └──────┬───────┘                       │
                      │                               │
                      ▼                               │
               ┌──────────────┐                       │
               │ 上采样       │                       │
               │ 80×80→640×480│                       │
               └──────┬───────┘                       │
                      │                               │
                      ▼                               ▼
               ┌──────────────────────────────────────────┐
               │         SLAM 前端 (特征提取+追踪)          │
               │    if Mask(u,v)==1 → 丢弃该特征点          │
               └──────────────────┬───────────────────────┘
                                  │
                                  ▼
               ┌──────────────────────────────────────────┐
               │         ESKF 视觉更新 + 平面约束           │
               │    只用静态特征点计算位姿修正               │
               └──────────────────┬───────────────────────┘
                                  │
                                  ▼
               ┌──────────────────────────────────────────┐
               │         可视化 + 轨迹输出                  │
               └──────────────────────────────────────────┘
```

---

## 二、功能模块总览

从功能层面，整个方案分为 **4 个功能块 + 1 个验证块**。每个功能块有独立的目标和验收方式。

### 功能架构图

```
┌─────────────────────────────────────────────────────────────────────┐
│                        输入数据源                                    │
│   [视频帧序列]    [轮速+IMU数据]    [V1-MT脉冲响应]    [GPS数据]     │
└───────┬──────────────┬────────────────┬───────────────┬─────────────┘
        │              │                │               │
        ▼              ▼                ▼               │
┌──────────────┐ ┌──────────────┐ ┌──────────────┐      │
│  ★ 功能块A   │ │  ★ 功能块B   │ │  ★ 功能块C   │      │
│  V1-MT       │ │  Odom        │ │  Flow        │      │
│  光流提取    │ │  自运动估计  │ │  对比&Mask   │      │
│              │ │              │ │  生成        │      │
│ 目标: 从脉冲 │ │ 目标: 输出每 │ │ 目标: 标记   │      │
│ 响应得到每个 │ │ 帧的Vx,ωz   │ │ 动态像素     │      │
│ 像素的光流   │ │              │ │              │      │
│ 方向         │ │ 验证: Vx/ωz │ │ 验证: 残差   │      │
│              │ │ 与真值对比   │ │ 高亮区=动态  │      │
│ 验证: quiver │ │ (KITTI)      │ │ 物体         │      │
│ 图与物体运   │ │              │ │              │      │
│ 动一致       │ │              │ │              │      │
└──────┬───────┘ └──────┬───────┘ └──────┬───────┘      │
       │                │                │               │
       │   观测光流      │   预期光流      │               │
       │   θ_observed   │   θ_expected   │               │
       │   (80×80)      │   (80×80)      │               │
       └────────┬───────┴────────────────┘               │
                │                                        │
                │  Mask (80×80, 二值)                     │
                ▼                                        │
        ┌──────────────┐                                 │
        │  ★ 功能块D   │                                 │
        │  SLAM        │                                 │
        │  Mask感知    │◄────────────────────────────────┘
        │  视觉融合    │
        │              │
        │ 目标: 用静   │
        │ 态特征点做   │
        │ 位姿优化     │
        │              │
        │ 验证: ATE    │
        │ 有Mask <     │
        │ 无Mask       │
        └──────┬───────┘
               │
               ▼
        ┌──────────────┐
        │  ★ 验证块E   │
        │  轨迹评估    │
        │              │
        │ 目标: 量化   │
        │ Mask带来的   │
        │ 精度提升     │
        │              │
        │ 输出: ATE/   │
        │ RPE对比表    │
        │ + 轨迹图     │
        └──────────────┘
```

### 功能块 A：V1-MT 光流提取

| 项目 | 内容 |
|------|------|
| **做什么** | 将 CARLsim V1-MT 网络的 8 方向脉冲响应，转换为每个像素的观测光流方向角 `θ_observed` |
| **输入** | V1-MT TXT 输出（每帧一行，80×80×8 个放电频率值） |
| **输出** | `θ_observed[80][80]` 观测光流方向角 + `magnitude[80][80]` 响应强度 |
| **关键步骤** | ① reshape → (80,80,8) ② permute 对齐图像坐标系 ③ 8方向加权向量合成 ④ atan2 取方向角 |
| **完成目标** | 对任意视频帧，得到与图像空间对齐的光流方向场 |
| **如何验证** | 取已知运动方向的视频帧（如纯向右平移的光栅），检查：① 主导方向通道是否匹配 ② quiver 图箭头方向是否与肉眼一致 ③ 与 `direction_opticlflow.m` 输出对比 |
| **对应技术模块** | M2 V1MTObservedFlow |
| **代码位置** | `scripts/v1mt_to_flow.py`（Python），Phase 2 后迁移到 C++ |

### 功能块 B：Odom 自运动估计

| 项目 | 内容 |
|------|------|
| **做什么** | 基于当前已有的轮速+IMU EKF，输出每一帧图像时刻的自运动先验 (Vx, ωz) |
| **输入** | 轮速脉冲 (left/right encoder counts)、IMU z轴角速度 |
| **输出** | 每帧的 `Vx`（前进速度）和 `ωz`（偏航角速度），在相机坐标系下 |
| **关键步骤** | ① `EKFPredict::wheelpropagator()` 得到 delta_p、delta_θ ② 除以 dt 得到 Vx_odom、ωz_odom ③ 乘以 R_O_C 转到相机坐标系 ④ 计算所有网格像素的预期光流方向 `θ_expected` |
| **完成目标** | 可靠地输出自运动估计，误差 < 5% |
| **如何验证** | ① 用 KITTI 数据集（有真值 IMU/DGPS）对比 Vx/ωz ② 直行场景 ωz≈0，转弯场景 Vx 与轮速物理模型一致 ③ 可视化 `θ_expected` HSV 图：直行时呈放射状，转弯时叠加旋转 |
| **对应技术模块** | M1 OdomExpectedFlow（预期光流计算）+ 现有 EKF 预测代码 |
| **代码位置** | 现有 `src/EKFPredict.cpp` + 新增 `src/ExpectedFlowCalculator.cpp` |

### 功能块 C：Flow 对比 & Mask 生成

| 项目 | 内容 |
|------|------|
| **做什么** | 逐像素对比预期光流方向 `θ_expected` 和 V1-MT 观测光流方向 `θ_observed`，方向差异大的像素标记为动态 |
| **输入** | `θ_expected[80][80]` + `θ_observed[80][80]` + `magnitude[80][80]` |
| **输出** | `mask[80][80]` 二值图（1=动态/丢弃，0=静态/保留），上采样到 `mask[480][640]` |
| **关键步骤** | ① 逐像素计算 `cos_sim = cos(θ_expected - θ_observed)` ② `cos_sim < cos_threshold` → mask=1 ③ `magnitude < mag_threshold` → mask=0（抑制噪声） ④ 最近邻上采样 80→640 |
| **完成目标** | Mask=1 的区域精确覆盖动态物体，静态背景 mask=0 |
| **如何验证** | ① 定性：mask 红色叠加原图，人眼确认对齐 ② 半定量：在动态物体 bounding box 内/外各采样 100 像素，框内 mask=1 比例应 >70%，框外 mask=1 比例应 <10% ③ 参数扫描：变更 cos_threshold 观察 mask 变化 |
| **对应技术模块** | M0 CosineResidualValidation + M3 MaskGenerator + M4 MaskUpsampler |
| **代码位置** | `scripts/validate_cosine_residual.py`（M0 验证）→ `src/MaskGenerator.cpp`（C++） |

### 功能块 D：SLAM Mask 感知视觉融合

| 项目 | 内容 |
|------|------|
| **做什么** | 恢复被注释的视觉 SLAM 管线，在特征追踪阶段用 mask 过滤动态特征点，仅用静态特征点做 EKF 位姿修正 |
| **输入** | 相机图像 (640×480) + `mask[480][640]` + 现有 EKF 预测状态 |
| **输出** | 修正后的车辆位姿 (R_G_O, P_G_O) + 优化后的轨迹 |
| **关键步骤** | ① 恢复 `AugmentState`（滑窗加新相机状态）② 恢复 `KLTFeatureTracker::TrackImage()` ③ 新增：`TrackImageWithMask()`——对每个跟踪点查 mask，若=1 则丢弃 ④ 恢复 `VisualUpdater::UpdateState()`（三角化+EKF残差）⑤ 恢复 `StateMarginalizer`（边缘化老状态）⑥ 恢复 `PlaneUpdater`（可选） |
| **完成目标** | 在动态场景下，SLAM 轨迹精度显著优于无 mask 版本 |
| **如何验证** | ① 静态场景：有 mask 和无 mask 轨迹应一致（无退化）② 动态场景：有 mask 轨迹 ATE 显著低于无 mask ③ 特征点可视化：绿色（保留）= 静态背景，红色（丢弃）= 动态物体 |
| **对应技术模块** | M5 FeatureFilter + M6 VisualSLAMPipeline |
| **代码位置** | 恢复+修改 `src/FilterFusionSystem.cpp:127-165` + `src/FeatureTracker.cpp` |

### 验证块 E：轨迹评估

| 项目 | 内容 |
|------|------|
| **做什么** | 量化对比三组实验（纯轮速 / 轮速+视觉无Mask / 轮速+视觉+Mask）的轨迹精度 |
| **输入** | 三组实验输出的轨迹文件（timestamp, x, y, z, yaw）+ 真值轨迹（如有） |
| **输出** | ATE/RPE 对比表 + 轨迹对比图 + 过滤精度统计 |
| **关键步骤** | ① 轨迹时间对齐 ② 计算 ATE (RMSE) 和 RPE (平移+旋转) ③ 绘制 XY 轨迹叠加图 + 误差随时间变化图 ④ 统计 mask 过滤的特征点中真阳/假阳比例 |
| **完成目标** | 用数据证明：轮速+视觉+Mask 的 ATE < 轮速+视觉无Mask 的 ATE |
| **如何验证** | 对比实验表 + 图表，论文级呈现 |
| **对应技术模块** | M7 OfflineValidation |
| **代码位置** | `scripts/evaluate_trajectory.py` |

### 功能块间数据流

```
  [A] V1-MT          [B] Odom
  观测光流             预期光流
  θ_observed           θ_expected
  80×80                80×80
       │                   │
       └───────┬───────────┘
               │
               ▼
          [C] Flow对比
          余弦相似度
          Mask[80×80]
               │
         最近邻上采样
          Mask[480×640]
               │
               ▼
          [D] SLAM
          Mask过滤特征
          EKF视觉更新
               │
               ▼
          [E] 评估
          ATE对比
```

### 开发顺序（按依赖关系）

```
[C] Flow对比&验证  ←── 先做!!! 核心假设验证 (M0)
    │
    ├── 依赖 [A] V1-MT 跑出测试帧的 TXT
    └── 依赖 [B] Odom 跑出对应帧的 Vx/ωz
    │
    ▼  (M0 通过后)
    
[A][B][C] 完整实现 (M1-M4)
    │
    ▼
[D] SLAM Mask集成 (M5-M6)
    │
    ▼
[E] 轨迹评估 (M7)
```

---

## 三、模块详细设计（技术级）

### 模块 0： 核心数学假设验证

> **这是整个方案的第一个关卡。此模块不通过，不进入任何 C++ 代码修改。**

**功能：** 不碰 SLAM 代码，用纯 Python/MATLAB 脚本验证"方向余弦残差能精确标记动态物体"这一核心假设。

**输入：**
- 一段包含动态物体的视频帧序列（如 KITTI 数据集片段，或自有采集数据）
- 对应的里程计数据（Vx, ωz，来自轮速+IMU EKF 输出）
- 对应的 V1-MT 8 方向响应（TXT 格式，CARLsim 离线运行得到）
- 相机内参 K 和外参 R_O_C

**输出：**
- **余弦残差热力图**：每个像素的 `1 - cos(θ_expected - θ_observed)`，叠加到原图上
- **结论判断**：残差高亮区域是否精确覆盖视频中移动的物体（车、行人等）

**脚本流程（Python）：**

```
Step A: 加载里程计数据
    从当前项目输出的 log 或 CSV 中读取每帧对应的 Vx, ωz, timestamp

Step B: 计算预期光流方向 θ_expected
    对每一帧，用 Module 1 的简化算法：
        对 80×80 网格的每个像素：
            du = -fx/Z_c * Vx_cam + v' * ωz_cam
            dv = -u' * ωz_cam
            取方向角 θ_expected = atan2(dv_sign, du_sign)  ← 符号即可，不用 Z_c

Step C: 计算观测光流方向 θ_observed
    从 V1-MT TXT 加载每帧的 (80,80,8) 响应
    用 Module 2 的 8方向加权合成：
        dx = Σ response[d] × cos(d × 45°)
        dy = Σ response[d] × sin(d × 45°)
        θ_observed = atan2(dy, dx)

Step D: 计算余弦残差
    对每个像素：
        cos_sim = cos(θ_expected - θ_observed)
        residual = 1 - cos_sim     // 0=完全一致, 2=完全相反
        if magnitude < mag_threshold: residual = 0  // 无纹理区域抑制

Step E: 可视化
    Figure 1: 原始视频帧 + 残差热力图叠加（jet colormap, alpha=0.5）
    Figure 2: 残差直方图（静态像素 vs 动态像素的分布）
    Figure 3: 对一帧标注动态物体的 bounding box，统计框内/框外平均残差
    Figure 4: 阈值扫描（cos_threshold 从 0.5 到 0.95 变化时 mask 的变化）
```

**验收标准（量化）：**

| 指标 | 通过线 | 说明 |
|------|--------|------|
| 框内平均残差 / 框外平均残差 | **> 3:1** | 动态物体区域残差应显著高于背景 |
| 残差直方图双峰性 | 可见双峰 | 动态像素和静态像素应形成两个分布 |
| 肉眼判定 | 高亮区域与移动物体空间对齐 | 不存在系统性偏移 |

**如果验收不通过：**
- 检查相机外参 R_O_C 是否正确（方向系统偏差）
- 检查 V1-MT permute 方向对齐（x/y 轴互换会导致方向整体偏移 90°）
- 检查 Vx 的正负号（前进方向 vs 后退方向导致方向整体翻转 180°）
- 如果直行时残差无区分度而转弯时有 → 说明模型正确但数据不够丰富，换一段转弯多的视频

**代码修改：**
- 不需要修改任何 C++ 代码
- 新建 Python 脚本：`scripts/validate_cosine_residual.py`

**完成事项：**
- [ ] 选定 3-5 帧有代表性动态物体的测试数据（包含：直行+他车、转弯+行人）
- [ ] 导出对应帧的里程计数据（Vx, ωz, timestamp）
- [ ] 运行 V1-MT 得到对应帧的 TXT 输出
- [ ] 实现 `validate_cosine_residual.py`
- [ ] 生成残差可视化图（Figure 1-4）
- [ ] **人工审核：高亮处是否 = 动态物体？** 通过 → 进入 Module 1

---

### 模块 1：  里程计预期光流计算

**功能：** 根据 EKF 输出的自运动 (Vx, ωz)，计算每个像素理论上应该看到的光流方向角。

**输入：**
- 里程计瞬时速度 `V_odom = [Vx, 0, 0]`（车体坐标系，前进方向）
- 偏航角速度 `ω_odom = [0, 0, ωz]`
- 相机内参 `K`（fx, fy, cx, cy）
- 外参旋转 `R_O_C`（车体→相机坐标系）
- 目标网格分辨率 `(H=80, W=80)` 或 `(H=480, W=640)`

**输出：**
- `θ_expected[H][W]` —— 每个像素位置的预期光流方向角（弧度，范围 0~2π）

**算法：**

```
Step 1: 速度转到相机坐标系
    V_cam = R_O_C · V_odom
    ω_cam = R_O_C · ω_odom

Step 2: 对每个像素 (u, v) 计算预期光流
    使用针孔相机模型下的刚体运动光流方程：
    
    [du]     [ -fx/Z_c    0       u'/Z_c    u'·v'/fx    -(fx²+u'²)/fx    v'  ]
    [dv]  =  [                                          ]  ·  [Vx_cam ]
             [    0      -fy/Z_c   v'/Z_c   (fy²+v'²)/fy   -u'·v'/fy     -u'  ]     [Vy_cam ]
                                                                                   [Vz_cam ]
                                                                                   [ωx_cam]
                                                                                   [ωy_cam]
                                                                                   [ωz_cam]
    其中 u' = u - cx, v' = v - cy

Step 3: 简化（车载 2-DOF 模型：只有 Vx_cam 和 ωz_cam）
    du = -fx/Z_c · Vx_cam + (u'·v'/fx) · ωx_cam - ((fx²+u'²)/fx) · ωy_cam + v' · ωz_cam
    dv = -v'/Z_c · Vx_cam + ((fy²+v'²)/fy) · ωx_cam - (u'·v'/fy) · ωy_cam - u' · ωz_cam
    
    进一步简化（ωx≈0, ωy≈0, Vz≈0, Vy≈0）：
    du = -fx/Z_c · Vx_cam + v' · ωz_cam
    dv =  0          - u' · ωz_cam

Step 4: 方向角（深度 Z_c 被约掉，因为只比方向不比模长）
    平移分量方向: θ_trans = atan2(0, -fx · Vx_cam) = {0 (Vx<0), π (Vx>0)}
    旋转分量方向: θ_rot  = atan2(-u', v')
    
    合成方向: 
    du_total = -fx · Vx_cam / Z_c + v' · ωz_cam
    dv_total = -u' · ωz_cam
    
    θ_expected = atan2(dv_total · |Vx_cam|, du_total · |Vx_cam|)
               = atan2(-u' · ωz_cam · |Vx_cam|, -fx · Vx_cam · sign(Vx_cam)/Z_c + v' · ωz_cam · |Vx_cam|)
    
    ★ 关键技巧：由于我们只关心方向，可以在不考虑 Z_c 的情况下用以下近似：
    
    定义焦点展开中心 (FOE): (u_foe, v_foe) = (cx, cy)（当纯平移时）
    
    平移方向从 FOE 辐射: θ_trans(u,v) = atan2(v-cy, u-cx)
    旋转方向是切向:     θ_rot(u,v)   = atan2(-(u-cx), v-cy)  ← 绕图像中心
    
    混合权重取决于 |Vx| / |ωz| 比值：
    - 直行（ωz≈0）：所有像素流向外辐射，θ ≈ atan2(v-cy, u-cx)
    - 原地转（Vx≈0）：所有像素绕中心旋转，θ ≈ atan2(-(u-cx), v-cy)
    - 转弯（都有）：每个像素不同，叠加产生丰富的方向变化
```

**验证方法：**
1. 用已知的运动（如纯前进、纯旋转、匀速转弯）手算几个像素的预期方向，与代码输出对比
2. 对直行场景，检查 FOE 附近像素方向是否呈放射状
3. 对转弯场景，检查左右两侧像素方向是否不对称
4. 可视化 `θ_expected` 为 HSV 色轮图，肉眼确认合理性

**代码修改：**
- 新建文件：`src/ExpectedFlowCalculator.cpp` / `include/ExpectedFlowCalculator.h`
- 在 `FilterFusionSystem::FeedWheelData()` 中，每次获得 Vx、ωz 后调用
- 不需要修改已有代码，仅新增调用点

**完成事项：**
- [ ] 实现 `ExpectedFlowCalculator` 类
- [ ] 单元测试：已知运动的预期方向
- [ ] 可视化验证：HSV 方向图
- [ ] 集成到主循环

---

### 模块 2：V1MTObservedFlow —— V1-MT 观测光流提取

**功能：** 将 V1-MT 8 方向响应转换为每个像素的观测光流方向角。

**输入：**
- V1-MT 输出数据（TXT 格式）：`(frameCount, 80×80×8)` 矩阵
- 每帧 reshape 为 `(80, 80, 8)` 后，`permute` 为 `(80, 80, 8)` 保证 x/y 与图像对齐

**输出：**
- `θ_observed[80][80]` —— 每个像素的观测光流方向角（弧度）
- `magnitude[80][80]` —— 响应强度（用于后续阈值辅助判断）

**算法：**

```
对每帧 k：
    data = reshape(s(k,:), 80, 80, 8)     // 重构为 (H, W, 8)
    data = permute(data, [2, 1, 3])       // MATLAB 列优先→行优先对齐
    
    对每个像素 (x, y)：
        responses[0..7] = data[x, y, :]
        
        // 加权向量合成
        dx = Σ responses[d] × cos(d × 45° × π/180)   // d=0..7
        dy = Σ responses[d] × sin(d × 45° × π/180)
        
        θ_observed[x][y] = atan2(dy, dx)
        magnitude[x][y] = sqrt(dx² + dy²)
```

**8 方向对照表：**

| d | 角度 | 标签 | cos | sin |
|---|------|------|-----|-----|
| 0 | 0°   | → | 1 | 0 |
| 1 | 45°  | ↗ | √2/2 | √2/2 |
| 2 | 90°  | ↑ | 0 | 1 |
| 3 | 135° | ↖ | -√2/2 | √2/2 |
| 4 | 180° | ← | -1 | 0 |
| 5 | 225° | ↙ | -√2/2 | -√2/2 |
| 6 | 270° | ↓ | 0 | -1 |
| 7 | 315° | ↘ | √2/2 | -√2/2 |

**验证方法：**
1. 对已知运动方向的视频帧（如纯向右运动的光栅），验证 8 方向中 d=0 响应最强
2. 检查合成后的方向角是否与肉眼判断的物体运动方向一致
3. 与 `direction_opticlflow.m` 中的 quiver 图对比，确保 dx/dy 一致

**代码修改：**
- 离线 Python 脚本：`scripts/v1mt_to_flow.py`
- 读取 CARLsim TXT 输出，逐帧转换为 `θ_observed` + `magnitude`
- 保存为 `.npy` 或 `.csv` 供 C++ 端读取
- 后续实时阶段：改为 C++ 内直接读取 TXT

**完成事项：**
- [ ] 确认 V1-MT TXT 输出格式（帧数×51200 的精确排列）
- [ ] Python 脚本：TXT → `θ_observed` + `magnitude`
- [ ] 与原始 quiver 图对比验证
- [ ] 保存中间结果（npy/csv）

---

### 模块 3：MaskGenerator —— 动态 Mask 生成

**功能：** 对比预期光流方向与 V1-MT 观测光流方向，标记动态像素。

**输入：**
- `θ_expected[80][80]` —— 预期光流方向角
- `θ_observed[80][80]` —— 观测光流方向角
- `magnitude[80][80]` —— 观测响应强度
- 参数：`cos_threshold`（默认 0.7，对应 ~45°夹角）
- 参数：`mag_threshold`（响应强度下限，滤除噪声）

**输出：**
- `mask[80][80]` —— 二值 mask，1=动态（应丢弃），0=静态背景

**算法：**

```
对每个像素 (x, y)：
    if magnitude[x][y] < mag_threshold：
        mask[x][y] = 0   // 响应太弱，视为噪声/无纹理区域，不标记
        continue
    
    cos_sim = cos(θ_expected[x][y] - θ_observed[x][y])
    
    if cos_sim < cos_threshold：
        mask[x][y] = 1   // 方向差异大 → 动态物体
    else：
        mask[x][y] = 0   // 方向一致 → 静态背景
```

**参数调优指南：**

| 参数 | 含义 | 推荐初值 | 调整方向 |
|------|------|---------|---------|
| `cos_threshold` | 方向相似度阈值 | 0.7 (~45°) | 降低→更敏感（多检），提高→更保守（漏检） |
| `mag_threshold` | 响应强度下限 | 0.1（归一化后） | 取决于 V1-MT 噪声水平 |

**验证方法：**
1. **定性验证：** 将 mask 叠加到原图上，红色=动态区域，肉眼确认是否对准移动物体
2. **定量验证：** 用已知动态物体的标注视频（如跟踪数据集），统计 mIoU
3. **Ab拔测试：** 关闭/开启 mask，对比 SLAM 轨迹的 ATE（绝对轨迹误差）

**代码修改：**
- 新增文件：`src/MaskGenerator.cpp` / `include/MaskGenerator.h`（或 Python 脚本阶段）
- 纯数学运算，无外部依赖

**完成事项：**
- [ ] 实现 `MaskGenerator` 类
- [ ] 参数配置文件（cos_threshold, mag_threshold 放入 YAML）
- [ ] 可视化：mask 叠加原图的视频输出
- [ ] 离线调参：找最佳 cos_threshold

---

### 模块 4：MaskUpsampler —— Mask 上采样

**功能：** 将低分辨率 Mask (80×80) 上采样到相机图像分辨率 (640×480)。

**输入：**
- `mask_low[80][80]` —— 低分辨率二值 mask
- 目标分辨率 `(640, 480)`

**输出：**
- `mask_high[480][640]` —— 与相机图像同分辨率的 mask

**算法：**

```
使用最近邻插值（Nearest-Neighbor Interpolation）：
    scale_x = 640 / 80 = 8
    scale_y = 480 / 80 = 6
    
    for y in 0..479:
        for x in 0..639:
            src_x = floor(x / scale_x)
            src_y = floor(y / scale_y)
            mask_high[y][x] = mask_low[src_y][src_x]
```

**为什么用最近邻而非双线性：**
- mask 是二值的（0/1），双线性插值会产生 0~1 之间的灰度值，增加判断复杂度
- 最近邻保持二值性，且速度最快

**验证方法：**
1. 检查上采样后 mask 块边界是否与目标 8×6 块对齐
2. 确认没有像素级偏移

**代码修改：**
- 新增文件：`src/MaskUpsampler.cpp` / `include/MaskUpsampler.h`
- 或直接在特征过滤时做坐标换算（省去上采样步骤）：
  ```
  对相机图像特征点 (u, v)：
      mask_x = u / 8    // 640→80
      mask_y = v / 6    // 480→80
      if mask[mask_y][mask_x] == 1 → 丢弃
  ```

**完成事项：**
- [ ] 实现 `MaskUpsampler` 类（或坐标换算法）
- [ ] 单元测试：验证坐标映射正确

---

### 模块 5：FeatureFilter —— Mask 感知特征过滤

**功能：** 在 KLT 特征追踪流程中，利用 Mask 过滤掉位于动态区域的角点。

**注入点：** 在 `KLTFeatureTracker::TrackImage()` 内部，或调用点之后。

```
当前流程（注释中的）：
    feature_tracker_->TrackImage(img, &tracked_pts, &tracked_pt_ids, 
                                  &lost_pt_ids, &new_pt_ids);

改造后：
    feature_tracker_->TrackImage(img, &tracked_pts, &tracked_pt_ids, 
                                  &lost_pt_ids, &new_pt_ids);
    
    // ★ 新增：Mask 过滤
    std::vector<long int> dynamic_pt_ids;
    for (size_t i = 0; i < tracked_pts.size(); i++) {
        int mx = tracked_pts[i].x() / 8;   // 640→80
        int my = tracked_pts[i].y() / 6;   // 480→80
        if (mask[my][mx] == 1) {
            dynamic_pt_ids.push_back(tracked_pt_ids[i]);
        }
    }
    // 将 dynamic_pt_ids 并入 lost_pt_ids，不参与后续 EKF 更新
```

**只在特定步骤过滤：**
- 对**新提取的角点**（new_pt_ids）：检查是否落在动态区域，是则丢弃
- 对**持续追踪的点**（tracked_pts）：检查是否落入动态区域，是则标记为 lost
- 不对**已经 lost 的点**做额外处理

**验证方法：**
1. 可视化：在原图上绘制绿色点（保留）和红色点（被过滤），确认红色点集中在移动物体上
2. 统计过滤比例：正常情况下不超 30%；如果 >50%，说明阈值太激进

**代码修改：**
- 修改 `src/FeatureTracker.cpp`：新增 `TrackImageWithMask()` 方法
- 修改 `include/FeatureTracker.h`：新增接口
- 修改 `src/FilterFusionSystem.cpp`：取消注释视觉管线并调用新方法

**完成事项：**
- [ ] 恢复 `KLTFeatureTracker`（取消注释或重连）
- [ ] 新增 `TrackImageWithMask()` 方法
- [ ] 可视化：过滤前后特征点对比
- [ ] 集成到 `FeedWheelData()` 主循环

---

### 模块 6：VisualSLAMPipeline —— 恢复视觉 EKF 更新管线

**功能：** 恢复被注释的视觉 SLAM 管线，使系统从纯轮速+IMU 变为完整的轮速+IMU+视觉融合。

**当前注释掉的代码（`src/FilterFusionSystem.cpp` 第 127-165 行）：**

```
// 1. AugmentState     —— 滑窗中增加新相机状态
// 2. TrackFeatures     —— KLT 光流追踪特征点
// 3. VisualUpdater     —— 视觉特征三角化 + EKF 残差更新
// 4. StateMarginalizer —— 边缘化最老的相机状态
// 5. PlaneUpdater      —— 地面平面约束更新
```

**恢复步骤：**

```
Step 1: 检查 AugmentState / StateMarginalizer 接口
        → 确认 state_.camera_frames 动态扩缩容逻辑

Step 2: 恢复特征追踪
        → 替换为 Module 5 的 Mask 版本
        
Step 3: 恢复 VisualUpdater
        → 检查 Triangulator 参数
        → 确认 EKF 残差计算正确

Step 4: 恢复 PlaneUpdater（可选）
        → 需要地面平面假设

Step 5: 恢复可视化
        → DrawCameras / DrawFeatures / DrawImage
```

**验证方法：**
1. 先在**静态数据集**上跑通，确认轨迹与纯轮速一致（无退化）
2. 再在**动态数据集**上跑，确认视觉约束确实在修正位姿
3. 对比开启/关闭 mask 的轨迹差异

**代码修改：**
- 修改 `src/FilterFusionSystem.cpp`：取消 127-165 行注释，替换为新逻辑

**完成事项：**
- [ ] 确认所有被注释代码依赖的头文件完整
- [ ] 逐步恢复 AugmentState → FeatureTrack → VisualUpdate → Marginalize
- [ ] 静态场景验证：轨迹不退化
- [ ] 动态场景验证：mask 开启后轨迹改善

---

### 模块 7：OfflineValidation —— 离线对比实验

**功能：** 量化验证 V1-MT Mask 对 SLAM 精度的提升。

**实验设计：**

```
数据集准备：
    1. 静态场景（纯静止背景）    → 验证 mask 不产生副作用
    2. 单车动态（一辆车经过）    → 验证 mask 过滤单动态物体
    3. 多车动态（人流/车流）     → 验证 mask 在多动态场景的效果
    4. 自车转弯+他车动态         → 验证方向余弦法在复杂运动下的表现

评价指标：
    - ATE (Absolute Trajectory Error)：绝对轨迹误差
    - RPE (Relative Pose Error)：相对位姿误差
    - 过滤精度：动态点召回率 / 静态点误杀率
    - 轨迹漂移对比图（有 mask vs 无 mask vs 真值）

实验组：
    A. 纯轮速+IMU（当前状态，baseline）
    B. 轮速+IMU+视觉（无 mask）
    C. 轮速+IMU+视觉+V1-MT Mask（完整方案）
```

**验证方法：**
1. 用 KITTI 或自有数据集，对比 A vs B vs C 的 ATE
2. 可视化轨迹叠加在地图上
3. 统计 mask 过滤的特征点中，真正落在动态物体上的比例

**代码修改：**
- 主要新增 Python/MATLAB 评估脚本
- C++ 端增加轨迹输出（时间戳 + 位姿）

**完成事项：**
- [ ] 准备测试数据集（3-4 个场景）
- [ ] 编写评估脚本（ATE/RPE 计算）
- [ ] 运行 A vs B vs C 对比实验
- [ ] 绘制对比图表
- [ ] 分析失效案例和改进方向

---

## 四、实施路线

### Phase 1：Gate Check + 离线验证（Python 先行）

```
        不修改 C++ 代码，纯 Python 验证核心假设

        Week 1:    Module 0 (余弦残差验证) ★ Gate Check
                   → 选 3-5 帧代表性数据
                   → D 生成残差热力图叠加原图
                   → 人工审核：高亮处是否 = 动态物体？
                   → 通过标准：框内残差 / 框外残差 > 3:1
                   → 不通过 → 排查外参/V1-MT对齐，重新验证
                   
        Week 2:    Module 1 (预期光流) + Module 2 (观测光流)
                   → 扩展到完整视频帧序列
                   → 方向角对比可视化，确认差异在动态物体上
                   
        Week 2-3:  Module 3 (Mask 生成) + 参数调优
                   → 生成 mask 序列，肉眼确认质量
                   
        Week 3-4:  可视化报告：mask 叠加原图、光流对比图
```

### Phase 2：C++ 集成

```
        将验证通过的逻辑写入 C++，恢复视觉管线

        Week 5:    Module 1 + Module 3  → C++ 实现
        Week 6:    Module 4 + Module 5  → Mask 过滤集成
        Week 7:    Module 6             → 恢复视觉 EKF 管线
        Week 8:    静态场景调试，确保无退化
```

### Phase 3：对比实验

```
        Week 9:    Module 7  → 动态场景实验
        Week 10:   数据分析 + 论文图表
```

---

## 五、风险与对策

| 风险 | 影响 | 对策 |
|------|------|------|
| 80×80 分辨率丢失小动态物体 | 小物体（远距离行人）漏检 | 可接受，小物体对 SLAM 影响本就较小 |
| 8 方向 ±22.5° 量化误差 | 慢速物体方向与背景接近时漏检 | 结合响应强度 magnitude 做二次判断 |
| 直行时方向趋同 | 前方同向车可能漏检 | 加入 FOE 附近的模长辅助判断（有深度时） |
| V1-MT 离线处理耗时 | 迭代调参周期长 | Phase 1 用少量帧（~100）快速迭代 |
| 视觉管线恢复后不稳定 | 新 bug 引入 | Phase 2 先在静态场景验证，逐模块加回 |

---

## 六、文件清单

### 新增文件

| 文件 | 模块 | 语言 |
|------|------|------|
| `include/ExpectedFlowCalculator.h` | M1 | C++ |
| `src/ExpectedFlowCalculator.cpp` | M1 | C++ |
| `include/MaskGenerator.h` | M3 | C++ |
| `src/MaskGenerator.cpp` | M3 | C++ |
| `scripts/validate_cosine_residual.py` | M0 | Python |
| `scripts/v1mt_to_flow.py` | M2 | Python |
| `scripts/generate_mask_sequence.py` | M2+M3 | Python |
| `scripts/evaluate_trajectory.py` | M7 | Python |

### 修改文件

| 文件 | 修改内容 | 模块 |
|------|---------|------|
| `include/FilterFusionSystem.h` | 新增 mask 相关成员变量 | M1,M3 |
| `src/FilterFusionSystem.cpp` | 取消注释视觉管线、新增 mask 过滤逻辑 | M5,M6 |
| `include/FeatureTracker.h` | 新增 `TrackImageWithMask()` | M5 |
| `src/FeatureTracker.cpp` | 实现 mask 感知特征追踪 | M5 |
| `config/CQU.yaml` | 新增 mask 参数（cos_threshold, mag_threshold） | M3 |
