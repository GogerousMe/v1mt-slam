# C0 第二项实验与 SLAM 服务器试跑

从[第一项报告](../output/v1mt_submission/stage1_final/README.md)接手。只做 KAIST urban31 的 B0 与 C0 同段开发试验。B0 开启视觉、RANSAC、平面更新，C0 仅额外打开候选 Mask。目标是得到可核查的同帧图像、实际前端日志和试标材料。独立运动真值需要人工核对，轨迹分数只作短段诊断。

## 1. 服务器准备

只上传 [c0_stage2.pyz](../output/v1mt_submission/c0_stage2.pyz) 到 `/data/workspace/WYQ/visual-wheel-imu-PJ/`。包内包含当前版本的必要 C++、配置、第三方 GeographicLib 源码和 Python 脚本。运行时在 output/v1mt_submission/e2-时间-随机标识/source 中解包，单独编译。不覆盖原项目的 src、include、config、bin 或旧 run。

- 沿用[已验证环境](C0-V1MT服务器运行与交接.md)的 CUDA 11.4、CARLsim 和 .c0-sm86.Smoiegyj/LoadSimulation 及权重。已失效时先按手册恢复。只给 MT 子进程设定专用 LD_LIBRARY_PATH，普通构建走系统库。
- Ubuntu 系统包为 build-essential、cmake、pkg-config、libeigen3-dev、libgoogle-glog-dev、libgflags-dev、libceres-dev、libopencv-dev、python3-numpy、python3-opencv。使用系统 python3，建议退出自建 Conda 环境。首次 --install 会用 dpkg 查询缺项，需要时 sudo apt-get update 和安装缺项，禁止卸载现有包。需有包源和安装权限。若共享机使用自定义库或无sudo，先不带 --install 试跑，缺库时由管理员安装缺项。脚本不会主动安装 CUDA、驱动或 CARLsim。
- 使用独立 CMake 目标，C++17，OpenCV 4 兼容读取标记，直接编入仓库 GeographicLib 的 3 个源文件。用无绘图实现替换 Pangolin 窗口并保护空线程析构，省去桌面环境。KAIST 入口补齐标准头，跳过空行，处理 CRLF。生产配置和算法源码未被原位修改。无窗口与原 GUI 版没有做数值等价实测。此包只编译 RunKAISATData，不含 CQU、ORB 或空间细胞后端。
- 系统工作区本次未挂载 E 盘，无法核实 lxm2 上实际数据位置。优先使用完整的 `E:\SLAM数据\KAIST\urban31\urban31-gangnam` 对应目录。推荐服务器存放 `/data/workspace/WYQ/KAIST/urban31/urban31-gangnam`。需要 sensor_data/data_stamp.csv、encoder.csv、xsens_imu.csv、gps.csv 和 image/stereo_left/时间戳.png。global_pose.csv 仅用于轨迹评测，缺失不影响前端。若只传部分图像，至少覆盖首 400 个有效 stereo 时间戳且保留完整传感器 CSV。预留至少 4 GiB 运行空间，另计数据集和安装包。

## 2. 启动命令

检查上传文件和 GPU。运行包 SHA-256 应为 `399ea3530920f97ba093347a491e0b05884fb69cb1f97ebc4a6f9a3fa0a91b7f`。

```bash
cd /data/workspace/WYQ/visual-wheel-imu-PJ && sha256sum c0_stage2.pyz && nvidia-smi && df -h .
```

第一次运行时自动安装缺项、在常用位置查找唯一 urban31 数据、编译、运行 B0 和 C0、导出试标包。建议使用 tmux。已装好依赖可去掉 --install。

```bash
cd /data/workspace/WYQ/visual-wheel-imu-PJ && set -o pipefail && python3 c0_stage2.pyz --install 2>&1 | tee "e2-$(date +%Y%m%d_%H%M%S).log"
```

未找到数据或识别到多份时，在指定数据盘中查找序列目录。

```bash
find /data/workspace/WYQ /media /mnt -type d -name urban31-gangnam -print 2>/dev/null
```

从提示读入实际路径，不要在路径两边额外输入引号。与上面的自动命令二选一。内存不足时将 --jobs 设为 1。

```bash
cd /data/workspace/WYQ/visual-wheel-imu-PJ && read -r -p 'KAIST urban31 path: ' DATASET && set -o pipefail && python3 c0_stage2.pyz --install --dataset "$DATASET" --jobs 1 2>&1 | tee "e2-$(date +%Y%m%d_%H%M%S).log"
```

数据尚未到服务器时可单独验证系统依赖和编译。此模式不需要数据与 GPU。之后正式试跑会独立重新构建。

```bash
cd /data/workspace/WYQ/visual-wheel-imu-PJ && python3 c0_stage2.pyz --install --build-only --jobs 1
```

如需跑其他已核定片段，--frames 是从序列首帧连续处理的可读图片数，至少 140 且为 20 的倍数，--start 是抽样片段起始索引。默认 400 和 290。例子从头跑 1000 帧，在第 600–699 帧中抽样。首轮不必额外执行。

```bash
cd /data/workspace/WYQ/visual-wheel-imu-PJ && python3 c0_stage2.pyz --dataset "$DATASET" --frames 1000 --start 600
```

## 3. 运行与验收

1. 记录 WORK 和日志路径。程序核对原 MT 文件 SHA、ldd、空间及数据文件，隔离构建。实际执行命令见 commands.jsonl。B0、C0 在 experiments/runs 下各建新目录。失败保留现场，重复执行会新建批次。
2. B0 生成 trajectory.txt、frontend_stats.csv、feature_trace.csv。C0 依次准备灰度 80×80、轮速/IMU 相机运动、MT 放电及索引和候选 Mask。原图 1280×560，缩放区 80×35。400 帧对应 20 秒模型时间，真实采样间隔按时间戳计算。C0 方向残差为 1−cosΔθ，阈值 0.5。强度、置信度和预热沿用第一项，帧偏移 0，偏航门限 0.005 rad，最小平移 0.01 m，运动焦点半径 1.5 px。
3. 校验 B0、C0 初始化、读取数量、轨迹有限值、视觉时间戳一致、C0 Mask 全匹配。初始化和末尾同步会使视觉帧少于读取帧。Mask 匹配不意味着像素可分类。检查 summary.json 中 mask_status、samples_with_classification、samples_with_predicted_motion、warnings、真实删点和 EKF 更新。门控导致 UNKNOWN、少于 40 个保留点触发保护等均保留报告。历史数据可能存在缺图，任何 missing_images 都须记录，正式横向比较应使用同一清单。无可用标签时只报告候选 Mask。
4. 出现 DONE - RETURN 后，只下载末尾显示的 return.zip 到本地 output/v1mt_submission/ 的新子目录，避免与后续同名文件冲突。包内含试标素材、抽样预测、逐点日志、轨迹、可用的 trajectory_evaluation_v2 结果及运行配置。包含真实街景图，保留在研究环境。大型原始 MT 和完整 Mask 留服务器。失败时保留日志，优先查看第一条编译错误、运行目录 run.log、simulation.log 和 ldd 输出。

## 4. 独立运动标注和评分

首轮连续处理 400 张图，在第 290–389 帧中按固定间隔抽取 30 张，另附第 280–399 帧缩小的上下文。按时间戳检查是否有断帧。这是固定开发段，未确认其中存在足够的运动物体。先检查场景和时间对齐，再扩大到 KAIST 与校园各约 6 段。校园相机和 IMU 格式不同，需另行适配。光流对照应冻结同一批标注和候选点。

- 解压回传包，在 C0/pilot/frames.csv 中按时间戳找原图 images 和上下文 context。先隐藏 predictions 和前端决定，独立标出相对于地面实际运动的物体。停车、停放车辆和地面视作静态，遮挡、模糊边界、难定的启停区忽略。二次独立复核至少 6 张并记录分歧。
- 在单独的 labels-v1 文件夹保存 30 张同名原尺寸单通道 PNG，0 为人工忽略，1 为静态，2 为独立运动。不得用预测图代替真值。预测 0 是 UNKNOWN，落在动态真值上按漏检。静态区 UNKNOWN 不算误删，另报覆盖率。
- [评分脚本](../scripts/c0_stage2/score.py)需要 NumPy 与 Pillow 或 cv2。假设已将回传包解到 e2-review 且其下有 B0、C0 及 labels-v1。下面在项目根目录执行，需新的输出文件名。

```bash
python3 scripts/c0_stage2/score.py e2-review e2-review/labels-v1 e2-review/scores.json
```

pixels 为像素统计，fixed_B0_mask 是在 B0 的同一批点上查 C0 候选类别，actual_C0_decision 统计真实 C0 删点决定，后者的覆盖率指有明确执行决定的比例。两种点集会因跟踪反馈分化，不作逐点一一配对。新点与历史点分开。指标分母为零时保留 null。真实路段必须报告未预测、误删和困难样例，不以短段轨迹判断论文提升。

## 5. 代码与验证范围

[打包源码](../scripts/c0_stage2/package.py) · [调度程序](../scripts/c0_stage2/run.py) · [CMake](../scripts/c0_stage2/CMakeLists.txt) · [无窗口实现](../scripts/c0_stage2/Headless.cpp)。本地已核对脚本语法、包解压、无窗口替换、配置开关、子命令参数及像素和逐点评分小样本。Linux 编译、系统依赖、GPU 推理和实拍数据尚待 lxm2 验证。
