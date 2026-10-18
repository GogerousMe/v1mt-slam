# 动态 SLAM 模型与数据集对比方案

> 版本：2026-09-26
> 用途：为“V1–MT 动态特征剔除 + 轮速/IMU/视觉 EKF”选择公开对手、统一数据和指标。
> 边界：本文是比较设计，不改变当前正式方法组、实验状态或既有实验结论。

## 1. 核心结论

不建议只固定 KAIST urban31，然后强行把所有模型都移植过去；也不建议只复现论文在各自数据集上的数字，再与本项目的 KAIST 数字横向排名。两者都会产生明显的不公平。

建议采用“一个主战场、两个验证场”的三层方案：

1. **KAIST urban31 完整系统主比较**：所有能够接收单目 RGB/Bayer 转 RGB 的系统，在完全相同的图像、时间范围和真值上运行，回答“最终轨迹是否更准、是否更稳、代价是否可接受”。
2. **KAIST 固定后端机制比较**：保持本项目 B0 的 EKF、特征、RANSAC和平面约束不变，只更换动态区域来源，回答“V1–MT 的动态剔除本身是否优于光流、语义或其他模型的 Mask”。
3. **VIODE/GRADE 动态真值比较**：在带动态实例或像素真值的数据集上比较 Precision、Recall、F1、IoU 和静态误杀率，回答“动态独立运动目标是否真的识别正确”。

TUM RGB-D、Bonn RGB-D主要用于确认公开方法能够复现论文趋势和补充跨数据集证据，不能把其厘米级室内 ATE 与 urban31 约 11.2 km 室外路线的米级 ATE 直接排名。

## 2. 先统一“比较对象”是什么

动态场景方法并不都在解决同一个问题。正式表格必须给每个系统标出输入模态和输出能力。

| 类型 | 典型方法 | 识别独立运动的依据 | 主要输出 | 与本项目的关系 |
|---|---|---|---|---|
| 语义先验 | USD-SLAM、部分 DynoSAM 配置 | 分割模型先找潜在动态类别，再用几何判断是否真在运动 | Mask、相机轨迹，部分含物体轨迹 | 能识别人/车，但可能漏掉训练类别外物体 |
| 几何/光流残差 | DynaPix、V3D-SLAM | 观测运动与静态背景模型不一致 | 像素概率或动态区域、相机轨迹 | 与“V1–MT观测运动减去轮速/IMU背景运动”最接近 |
| 学习式不确定性/3D先验 | DROID-W、π³mos-SLAM | 多视图不一致或通用3D重建先验 | 动态不确定性/运动概率、深度、轨迹 | 是最重要的近期未知类别动态对手 |
| 联合相机—物体优化 | DynoSAM | 实例、光流、深度及因子图共同估计 | 相机轨迹、物体位姿/运动、结构 | 能回答“独立运动目标如何运动”，但输入要求更高 |
| 动态神经/高斯建图 | DG-SLAM、DyGS-SLAM | 语义、深度扭曲、几何和外观一致性 | 相机轨迹、静态3D地图、新视角渲染 | 可作为完整动态 SLAM 参照，但与稀疏 EKF 的计算预算不同 |

因此主结果至少分成四组指标：动态感知、前端影响、轨迹、运行代价，而不只比较最终 ATE。

## 3. 候选模型

### 3.1 一级：建议实际复现

| 系统 | 年份/发表 | 方法简介 | 官方论文 | 官方代码 | 适合的数据 | 建议用途 |
|---|---|---|---|---|---|---|
| **DROID-W** | CVPR 2026 | 从多视图视觉特征不一致中学习逐像素不确定性，并在可微 BA 中降低动态/不可靠区域权重；不依赖固定动态类别，约 10 FPS | [CVF论文页](https://openaccess.thecvf.com/content/CVPR2026/html/Li_DROID-SLAM_in_the_Wild_CVPR_2026_paper.html) | [MoyangLi00/DROID-W](https://github.com/MoyangLi00/DROID-W) | Bonn、TUM动态、DyCheck、DROID-W数据集、普通 RGB 序列 | 最新、强、可运行；作为 KAIST 单目完整系统主对手 |
| **π³mos-SLAM** | CVPR 2026 | 前馈通用3D重建网络预测运动概率和深度，过滤动态 patch，并与 patch BA 对齐深度尺度 | [CVF论文页](https://openaccess.thecvf.com/content/CVPR2026/html/Zhong_Dynamic_Visual_SLAM_using_a_General_3D_Prior_CVPR_2026_paper.html) | [PRBonn/Pi3MOS-SLAM](https://github.com/PRBonn/Pi3MOS-SLAM) | Wild-SLAM Mocap、Bonn、Sintel；DAVIS做运动分割 | 与本项目“运动观测→动态概率→剔除”最接近；优先级最高 |
| **DynaPix** | GCPR 2024 | 不依赖语义类别，通过图像和光流的静态背景差分得到逐像素运动概率，并将概率用于 ORB-SLAM2 跟踪和加权优化 | [arXiv论文](https://arxiv.org/abs/2309.09879) | [robot-perception-group/DynaPix](https://github.com/robot-perception-group/DynaPix) | GRADE FH、TUM halfsphere；开源版主要为 RGB-D | 很适合做中间 Mask/概率机制对比；迁移 KAIST 需补深度或改接口 |
| **DynoSAM** | IEEE T-RO 2025 | 用因子图联合估计相机、静态地图、动态物体位姿/运动与结构；支持在线检测或预处理实例、光流和深度 | [arXiv论文](https://arxiv.org/abs/2501.11893) | [ACFR-RPG/DynOSAM](https://github.com/ACFR-RPG/DynOSAM) | KITTI Tracking、Virtual KITTI 2、OMD、TartanAir Shibuya、VIODE | 用于“独立运动目标检测与运动估计”专项；不适合直接无改动跑 urban31 |

说明：π³mos-SLAM 仓库截至本次核查已经给出安装、权重、运行和评测入口，但 README 的 TODO 勾选状态存在滞后，首次复现仍要先做官方 demo 和原生数据集验收。

### 3.2 二级：扩展复现或引用论文结果

| 系统 | 年份/发表 | 方法简介 | 论文 | 代码情况 | 定位 |
|---|---|---|---|---|---|
| **DG-SLAM** | NeurIPS 2024 | RGB-D动态 Gaussian Splatting SLAM；深度扭曲生成运动 Mask，自适应管理高斯点，混合式相机跟踪 | [NeurIPS论文页](https://proceedings.neurips.cc/paper_files/paper/2024/hash/5c4b6c3580d80e08565c8b66b3599c52-Abstract-Conference.html) | [fudan-zvg/DG-SLAM](https://github.com/fudan-zvg/DG-SLAM) | 在 TUM/Bonn 上补充“轨迹+地图质量”对照，不作为 KAIST 首批移植对象 |
| **V3D-SLAM** | IROS 2024 | RGB-D实例分割后，以3D语义几何 Hough voting 判断潜在运动物体，再用 Chamfer 距离细化 | [arXiv论文](https://arxiv.org/abs/2410.12068) | [tuantdang/v3d-slam](https://github.com/tuantdang/v3d-slam) | 语义+3D几何路线代表；适合 TUM RGB-D |
| **USD-SLAM** | IEEE RA-L 2024 | 大分割模型提供通用区域，再用3D空间运动约束判断实际移动区域 | [IEEE论文/DOI](https://doi.org/10.1109/LRA.2024.3498781) | 本次核查未找到可确认的官方代码 | 可引用同数据集论文结果；没有代码前不列入“已复现”主表 |
| **DyGS-SLAM** | ICCV 2025 | 目标检测结合几何和外观识别已知/未知运动物体，用聚类与 GMM 修正检测框，并构建静态 Gaussian 地图 | [CVF论文页](https://openaccess.thecvf.com/content/ICCV2025/html/Hu_DyGS-SLAM_Real-Time_Accurate_Localization_and_Gaussian_Reconstruction_for_Dynamic_Scenes_ICCV_2025_paper.html) | 本次核查未找到论文作者公开的正式仓库 | 作为近期顶会结果和方法分类参照，代码公开后再复现 |
| **DytanVO** | ICRA 2023 | 两帧单目网络交替细化自运动与运动分割 | [arXiv论文](https://arxiv.org/abs/2209.08430) | [castacks/DytanVO](https://github.com/castacks/DytanVO) | 是 VO 而非完整 SLAM；用于运动分割和短时自运动参照，不能与闭环 SLAM 混为一类 |

### 3.3 必需但不属于“近三年新方法”的基线

| 系统 | 作用 | 代码 |
|---|---|---|
| **本项目 A0/B0** | A0量化轮速+IMU下限；B0量化不使用 Mask 时同一后端的性能，是 C 组唯一严格单变量基线 | 本仓库 |
| **ORB-SLAM3** | 标准静态视觉/视觉惯性基线，用于证明提升不是评测器或数据预处理造成 | [UZ-SLAMLab/ORB_SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3) |
| **VIDO-SLAM** | 虽较旧且并非本轮近期论文主角，但仓库直接提供 KAIST 单目/单目惯性 demo，可作为 KAIST 适配桥梁和动态物体运动基线 | [bxh1/VIDO-SLAM](https://github.com/bxh1/VIDO-SLAM) |

## 4. 数据集选择与下载

| 数据集 | 数据内容 | 动态真值 | 哪些系统能用 | 本项目用途 | 下载入口 |
|---|---|---|---|---|---|
| **KAIST Complex Urban / urban31** | 双目 Bayer 图像、轮速编码器、Xsens IMU、FOG、GPS/VRS GPS、LiDAR及标定/全局位姿（具体包随下载项而异） | 无官方逐像素动态 Mask；有全局轨迹 | 本项目原生；DROID-W、π³mos可用左目 RGB；VIDO-SLAM已有适配；其他系统需改造 | 完整系统主榜和固定后端消融 | [官方主页/下载入口](https://sites.google.com/view/complex-urban-dataset/home)，[数据集说明论文](https://arxiv.org/abs/1803.06121) |
| **VIODE** | 仿真双目 RGB、IMU、相机/机体里程计、双目语义/实例分割和标定；3个环境、逐级增加动态物体 | 有实例分割，且对象表区分动态/静态 | DynoSAM原生支持；本项目 V1–MT 支路可直接读取图像，完整轮速 EKF 不能原样运行 | 动态 Mask 定量主榜、IMU辅助实验 | [GitHub说明与标定](https://github.com/kminoda/VIODE)，[Zenodo数据](https://zenodo.org/record/4493401) |
| **GRADE** | 仿真动态场景，含 RGB、深度、实例分割、边界框等丰富真值 | 有实例/目标真值，可生成严格动态 Mask | DynaPix原生实验；本项目可跑图像支路 | 未知物体/人物 Mask 泛化和背景误杀评测 | [官网与Download入口](https://grade.is.tue.mpg.de/) |
| **TUM RGB-D dynamic** | 室内 RGB、配准深度、运动捕捉相机轨迹；`fr3/walking_*` 等高动态序列 | 有相机轨迹，无标准逐像素“实际运动”Mask | DROID-W、V3D、DG、USD、DyGS、DynaPix等 | 复现公开方法共同数据集上的轨迹趋势 | [官方主页与下载](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) |
| **Bonn RGB-D Dynamic** | 24个动态序列+2个静态序列，RGB-D、OptiTrack相机轨迹、静态环境激光点云；TUM格式；全量约16.4 GB | 有相机轨迹和静态地图，无通用逐像素运动Mask | DROID-W、π³mos、DG、DyGS等 | 最近方法交集最大的数据集；轨迹与静态地图质量验证 | [官方主页与逐序列下载](https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/) |
| **DAVIS 2016/2017** | RGB视频和高质量目标分割标注 | 有前景目标Mask，但不提供度量相机轨迹 | π³mos等运动分割模型 | 只比较运动分割，不比较 SLAM 轨迹 | [官方主页](https://davischallenge.org/) |
| **MPI Sintel** | 合成视频、光流、深度、相机运动、分割等 | 有稠密光流/分割 | π³mos等单目系统 | 快速动态场景的相机跟踪和运动估计补充 | [官方下载](https://sintel.is.tue.mpg.de/downloads) |
| **KITTI Tracking / Virtual KITTI 2 / OMD** | 车载双目或合成 RGB-D、物体轨迹/实例等；DynoSAM另提供处理版 | 有对象级运动真值或可用处理标注 | DynoSAM原生支持 | 若论文需要“动态物体轨迹误差”，使用这组而不是 KAIST | [DynoSAM数据说明](https://github.com/ACFR-RPG/DynOSAM#3--datasets)，[KITTI Tracking](https://www.cvlibs.net/datasets/kitti/eval_tracking.php)，[Virtual KITTI 2](https://europe.naverlabs.com/proxy-virtual-worlds-vkitti-2/) |

### 4.1 为什么 KAIST 和 VIODE 必须同时保留

- KAIST具备真实车载、轮速、IMU、长距离和复杂城市环境，最能证明系统工程价值。
- KAIST没有官方动态像素真值，因此只能把生成结果称为“候选 Mask”，不能用肉眼观察代替 Precision/Recall。
- VIODE有动态实例真值和 IMU，能检验“是否识别了真正独立运动的目标”；但没有轮速，不能原样验证本项目完整车载 EKF。
- 两者组合后，VIODE负责证明动态感知正确，KAIST负责证明该感知确实改善真实系统轨迹。

### 4.2 建议的服务器数据总目录

下面是建议布局，不表示这些数据现在都已经下载。原始数据只读保存，模型所需的格式转换放到 `prepared/`，避免各模型各自修改一份原始数据。

```text
/media/superuser/LXM1/SLAM数据/
├── KAIST/
│   └── urban31/urban31-gangnam/       # 当前真实车载主数据
└── dynamic_slam_benchmark/
    ├── raw/
    │   ├── VIODE/
    │   ├── GRADE/
    │   ├── TUM_RGBD/
    │   ├── BONN_RGBD/
    │   ├── DAVIS/
    │   ├── SINTEL/
    │   ├── KITTI_TRACKING/
    │   └── VKITTI2/
    ├── prepared/
    │   ├── kaist_urban31_rgb/          # Bayer统一去马赛克后的共享图像
    │   ├── kaist_urban31_timestamps/
    │   ├── viode_masks/
    │   └── <model_name>/<dataset>/     # 仅放不可避免的模型专用索引/格式
    └── checksums/                      # 下载包和解压后关键文件的哈希/清单
```

外部模型代码和权重不建议混放进数据目录；可另设 `/media/superuser/LXM1/models/dynamic_slam/<model_name>/`。正式实验产物仍按本项目规范写入各自的 run 目录，只在清单中记录大型输出的服务器绝对路径和哈希。

## 5. KAIST urban31 在本项目中的实际路径与内容

### 5.1 服务器路径

数据集总根目录：

```text
/media/superuser/LXM1/SLAM数据/KAIST/
```

urban31序列根目录：

```text
/media/superuser/LXM1/SLAM数据/KAIST/urban31/urban31-gangnam/
```

本项目运行入口接收的 `<data_folder>` 就是上面的 `urban31-gangnam`，不是再上一层 `urban31`。

### 5.2 当前代码实际依赖的最小目录树

```text
urban31-gangnam/
├── global_pose.csv
├── image/
│   ├── stereo_left/
│   │   └── <纳秒时间戳>.png
│   └── stereo_right/                 # 外部双目系统可用；当前 RunKAISATData 只读左目
└── sensor_data/
    ├── data_stamp.csv
    ├── encoder.csv
    ├── xsens_imu.csv
    ├── gps.csv
    ├── vrs_gps.csv                   # 若下载包包含
    └── fog.csv                       # 若下载包包含
```

官方完整包还可能包含 LiDAR、其他图像、标定和基准地图。它们属于 KAIST 数据集能力，但不是当前 `RunKAISATData` 的必需输入；正式记录中应区分“官方提供”与“本项目实际读取”。

### 5.3 当前使用字段

| 文件 | 当前已确认格式/用途 |
|---|---|
| `image/stereo_left/<timestamp>.png` | 单通道 Bayer 原图，配置尺寸 `1280×560`；代码以 `COLOR_BayerRG2RGB` 去马赛克，再转灰度送入特征前端 |
| `sensor_data/data_stamp.csv` | `timestamp,topic`；按纳秒时间戳交织调度 `stereo/imu/encoder/gps` |
| `sensor_data/encoder.csv` | 当前读取第1、2数据列作为左右轮编码器计数 |
| `sensor_data/xsens_imu.csv` | 17列：时间戳、四元数、roll/pitch/yaw、`wx/wy/wz`、加速度、磁场；当前系统读取索引10的 `wz` |
| `sensor_data/gps.csv` | 当前读取纬度、经度、高度；主要用于可视化/辅助，不应误当成 Mask 输入 |
| `global_pose.csv` | `timestamp,R11,R12,R13,tx,R21,R22,R23,ty,R31,R32,R33,tz`；当前2D评测取 `(tx,ty)` 和 `atan2(R21,R11)` |

本项目已准备的 urban31 图像序列为9580帧，路线约11.2 km。正式比较前仍应对下载副本运行 `scripts/inspect_kaist.py`，保存图像数量、时间范围、CSV哈希和缺帧统计，避免不同团队实际用了不同版本。

### 5.4 给外部模型准备 KAIST 输入

1. 从 `data_stamp.csv`提取有效 `stereo` 时间戳，只保留确实存在的左目图像。
2. 将 Bayer 原图按本项目相同规则去马赛克为 RGB；禁止一个系统读 Bayer 灰度、另一个系统读彩色去马赛克图。
3. 导出统一的 `timestamps.txt`、相机内参和图像目录；不得按文件名字典序误排纳秒时间戳。
4. 外部系统若需要 TUM 轨迹格式，统一输出 `timestamp tx ty tz qx qy qz qw`，另保存原始输出。
5. 若模型是纯单目，必须在结果表标注 `Mono + Sim(3)`；本项目的轮速/IMU度量轨迹使用固定尺度 `SE(2)/SE(3)`，两者不能在同一列伪装成完全同条件。

## 6. 正式比较协议

### 6.1 协议 A：KAIST 完整系统主榜

建议首批系统：A0、B0、最终 V1–MT 方案、ORB-SLAM3 Mono、DROID-W、π³mos-SLAM、VIDO-SLAM。DytanVO可列在“VO参考”子表。

必须固定：

- 同一 urban31 数据副本、同一有效帧清单、起止时间和图像预处理；
- 同一真值 `global_pose.csv`、时间关联容差和评测脚本版本；
- 同一硬件，记录 CPU、GPU、显存、线程数、模型权重和 commit；
- 每种设置至少运行3次；确定性系统也要验证输出哈希或波动；
- 失败后不得裁掉失败区间再只报成功片段，必须同时报告覆盖率。

轨迹指标：

- ATE：RMSE、median、p95、max；
- RPE：按时间 `1/5/10 s`，按距离 `10/50/100 m`；
- yaw：RMSE、median、p95和最终航向误差；
- 轨迹覆盖率、首次失败时间/距离、跟踪丢失次数、重定位次数；
- 终点误差、每100 m漂移、各1000帧分段误差；
- 平均/中位/最慢帧耗时、FPS、GPU显存和峰值内存。

本项目 A/B/C 正式横向继续使用 `trajectory_evaluation_v2`。外部6自由度系统可补充 `evo_ape/evo_rpe`，但必须保留原始轨迹和对齐类型。建议同时给出两张表：

- **度量尺度表**：不允许缩放，只做刚体或项目规定的 SE(2) 对齐；
- **单目标准表**：允许 Sim(3) 对齐，专门比较纯单目方法，不与度量尺度表混算名次。

### 6.2 协议 B：固定 B0 后端，只更换动态来源

这是证明 V1–MT 方法贡献最关键的公平实验。保持特征提取、RANSAC、平面约束、EKF噪声和轨迹评测全部不变，只替换同分辨率三态 Mask/运动概率：

1. 无 Mask（B0）；
2. V1–MT候选 Mask；
3. 稠密光流减去轮速/IMU预测背景运动；
4. 语义分割 Mask；
5. DROID-W逐像素不确定性或π³mos运动概率，经固定阈值转换；
6. 人工精标的短片段 Mask，作为上界。

为了避免阈值偏袒某方法，做两种设置：

- **原生阈值**：每个方法使用作者推荐阈值，反映其实际系统能力；
- **等剔除预算**：令各方法平均剔除相同百分比特征，比较“在同样损失静态信息时谁剔得更准”。

前端中间指标：

- 候选角点数、被屏蔽角点数和屏蔽率；
- 动态区域内残留特征率、静态区域误杀特征率；
- 光流/RANSAC内点率、重投影残差的 median/p95；
- 成功三角化数、视觉更新成功率、跳过/回退次数；
- 8×4网格特征覆盖率，防止 Mask 导致特征集中在狭小区域；
- 动态区域进入滑窗后的存活时长和异常更新次数。

### 6.3 协议 C：VIODE/GRADE 动态感知真值榜

所有方法统一输出 `UNKNOWN=0, STATIC=1, DYNAMIC=2`；VIODE的对象 ID 根据 `rgb_id.txt` 和 `vehicle_ids_*.txt`转换成“实际动态/静态”，不能把所有车辆类别都无条件当动态。

像素/对象指标：

- Dynamic Precision、Recall、F1、IoU；
- Static false-positive rate，重点衡量静态背景误杀；
- object recall：一个运动物体被正确覆盖的比例；
- 边界 F-score或边界膨胀后的 IoU；
- 连续帧 Mask IoU、闪烁率、检测延迟；
- 按动态占比、目标大小、速度、遮挡程度分层统计。

如果比较 V1–MT 自运动补偿，应区分：

- 使用 GT ego-motion 的感知上界；
- 使用 IMU 或视觉估计的可部署版本；
- 无 ego-motion 补偿的消融。

### 6.4 协议 D：公开方法原生数据复现

先在作者支持的数据上通过验收，再改 KAIST。建议：

- DROID-W：Bonn官方8序列或 TUM动态9序列；
- π³mos-SLAM：官方 demo + Bonn 8序列，并在 DAVIS 跑运动分割；
- DynaPix：仓库提供的 GRADE FH/TUM halfsphere；
- DynoSAM：先用其处理版 VIODE 或 Virtual KITTI 2；
- DG-SLAM/V3D-SLAM：TUM动态，资源允许时再加 Bonn。

只有满足“官方样例能运行、输出格式正确、核心趋势基本可复现”后，KAIST迁移结果才有解释力。论文表格中的数字可以作为参考线，但必须标为 `reported`；本地重跑结果标为 `reproduced`，二者不混写。

## 7. 推荐的最终结果表

### 表1：完整系统与输入公平性

| 方法 | 输入 | 深度 | IMU | 轮速 | 动态先验 | 对齐 | ATE RMSE | yaw RMSE | 100m RPE | 覆盖率 | FPS |
|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|

### 表2：固定后端的动态过滤贡献

| Mask来源 | 平均特征剔除率 | 静态误杀率 | 动态残留率 | RANSAC内点率 | 视觉更新成功率 | ATE变化 | yaw变化 |
|---|---:|---:|---:|---:|---:|---:|---:|

### 表3：动态真值

| 方法 | 数据集/序列 | Precision | Recall | F1 | IoU | Object Recall | Temporal IoU | 延迟 |
|---|---|---:|---:|---:|---:|---:|---:|---:|

### 表4：运行成本和可复现性

| 方法 | commit/权重 | GPU | 显存 | 预处理时间 | 在线FPS | 是否开源 | 是否成功复现 |
|---|---|---|---:|---:|---:|---|---|

## 8. 实施优先级

### P0：先形成可发表的最小闭环

1. 冻结 urban31 有效帧清单、RGB导出、真值和评测配置。
2. 完成本项目 A0/B0/最终 C 组的3次正式运行。
3. 复现 DROID-W 和 π³mos-SLAM 的官方 demo/原生数据，再跑相同 urban31 左目。
4. 在 VIODE 上完成 V1–MT、光流几何、语义基线、π³mos/DROID-W输出的动态 Mask 指标。
5. 用同一 B0 后端做等剔除预算的 Mask 替换实验。

### P1：扩展完整性

1. 复现 DynaPix 的 GRADE/TUM 设置并接入统一 Mask 接口。
2. 用 DynoSAM 在 VIODE/Virtual KITTI 2报告物体运动误差。
3. 在 TUM/Bonn复现 DG-SLAM或V3D-SLAM中的至少一个 RGB-D 系统。

### P2：论文结果型对照

USD-SLAM、DyGS-SLAM若仍无可确认的官方代码，只引用作者在相同数据集、相同序列和相同对齐协议下的数字，并清楚标注“非本地复现”。代码公开后再升级到 P1。

## 9. 最容易造成无效比较的事项

- 将 TUM/Bonn厘米级短序列 ATE与KAIST长距离米级 ATE直接比较；
- 一个系统用 Sim(3)自由缩放，另一个系统固定度量尺度，却只给一列 ATE；
- 给语义方法 RGB-D，给本项目单目图像，却不标注模态差异；
- 只报告成功跟踪部分，不报告覆盖率和失败次数；
- 在完整 urban31真值上反复调阈值，再把同一序列作为泛化测试；
- 把“潜在动态类别”当作“当前正在独立运动”；
- 在KAIST没有像素真值时声称 Mask Precision/Recall；
- 抄录论文数字与本地重跑数字混在一起；
- 外部模型使用不同的 Bayer/RGB转换、图像裁剪、帧率或时间段。

按照这套设计，论文中的主要结论应是：V1–MT分支是否比无Mask和其他动态判别方法更准确地保留静态特征、剔除独立运动特征，并且这种中间过程改善是否稳定传导为真实长距离车载 SLAM 的轨迹精度和鲁棒性提升。
