# C0 V1–MT 服务器运行与交接

更新于 2026-12-28。依据 lxm2 终端记录、项目源码、已回传的三组试跑和 seed 42 全量结果。环境是成功运行时的快照，新终端先复查。本文优先于旧启动手册中有关 lxm2 构建的尝试性步骤。没有重新登录服务器，也没有验证从空白系统安装 CARLsim 的过程。

## 1. 接手位置

**进度更新**　[第一项合成标定与补测已完成](../output/v1mt_submission/stage1_final/README.md)。下一步见[第二项试跑](C0第二项实验与SLAM服务器试跑.md)。以下三纹理与补测命令仅供复现。

按仓库 AGENTS.md 阅读项目入口。用户本轮只做 C0 的论文第一项实验，归为 `P1_m0_offline`。仅用图像合成平移检查 V1–MT 方向和启停，暂不跑事件支路、Mask 或完整 SLAM。RGB 指普通图像路线，实际送入当前网络的是 8 位单通道图。后续 C0 才用轮速与 IMU 预测的背景方向计算残差，生成候选 Mask 并过滤特征，与 B0 比较。

| 服务器项目根目录下 experiments/runs/ 的目录名 | 用途 |
|---|---|
| `20261228_1703__synthetic-motion__c0__rgb-pilot-sm86__r01` | 静止、右、上共 180 帧，工程前置验证 |
| `20261228_1719__synthetic-motion__c0__rgb-25cases-seed42__r01` | 第一轮完整标定，后续 43、44 的对照父实验 |

历史参考 `legacy_urban31__c0__rgb-mt-direction__r01`，没有证据证明其权重与本轮逐字节一致。合成实验独立归档。先读[实验设计](../output/v1mt_submission/C0第一项实验-八方向速度与时延标定.md)和[本轮复核](../output/v1mt_submission/seed42_verified/README.md)。**接手顺序为第 2、3、5、6 节。仅在二进制缺失或不可用时做第 4 节。无需重跑已有的 42。**

## 2. 已验证的依赖

| 项目 | 成功配置 |
|---|---|
| 登录与工作目录 | Linux Bash，`cccchuaaaa@lxm2`，`/data/workspace/WYQ/visual-wheel-imu-PJ` |
| GPU | NVIDIA RTX A5000，24564 MiB，计算能力 8.6，编译目标 sm_86，驱动 550.90.07 |
| CUDA | 默认 nvcc 为 12.4.131，另有 11.3。成功构建显式用 `/usr/local/cuda-11.4/bin/nvcc` V11.4.48。运行时 libcudart.so.11.0、libcurand.so.10 均来自 `/usr/local/cuda-11.4/lib64`。驱动报告的 CUDA 能力不能代替编译器和 ldd 检查 |
| 主机工具 | g++ 7.5.0，C++14，pkg-config opencv4 4.2.0。系统 CMake 3.16.3 低于原工程要求 3.18，本流程直接 nvcc 和 g++ 编译 |
| Python | python3 3.8.10，NumPy 1.23.5，cv2 4.2.0。离线复核只需 Python 和 NumPy |
| CARLsim | 现有树 `/home/cccchuaaaa/git/CARLsim6`，日志横幅 6.0，实际链接文件名 libcarlsim.so.6.1.0。visual stimulus 用此树下 tools/visual_stimulus 的库及其实际链接目标。/usr/local/lib 有同名不同内容的库，搜索顺序影响结果 |
| Motion Energy | CARLsim6 下 `external/MotionEnergy-master/cppME/cppME`，直接编译 src/motion_energy.cu，使用配套 inc/motion_energy.h。保留 CUDA samples/common/inc、/usr/local/include、/usr/local/inc、/opt/CARL/ME/inc 等现有头文件目录 |
| 加载器 | `v1mt/v1mt_wyq/src/v1toCDS1_LoadSimulation.cpp`，GPU 模式，80×80，每帧仿真 50 ms，内部 speed=1.5 固定。V1 537600，MT 兴奋、抑制各 51200，总计 640000 神经元、4352000 突触。合成平移速度由输入图像决定 |
| 网络 | `$CARL/projects/v1mt_wyq/v1toCDS1netwrok_80x80.dat`，保留原文件名中的 netwrok。约 133 MB，同项目 save_network 下有同哈希副本。勿用 300×300 的 SaveSimulation 重生成 |

服务器项目以外的 CARLsim 树、库、权重、CUDA 和头文件需要保留。仅复制 Git 仓库无法恢复它们。Windows 工作目录为 `D:\A_Gorger\program\visual-wheel-imu-PJ`。同步时注意未跟踪文件，尤其是 [运行入口](../scripts/m0/c0_pilot.py)、[构建脚本](../scripts/m0/run_c0_lxm2.sh)、[新复核脚本](../scripts/m0/analyze_c0_calibration.py)。保留 scripts/m0 下的依赖模块，Bash 用 LF 换行。此次新增复核脚本需同步到服务器才能在那里执行，亦可直接用本地完整副本分析。

### SHA-256 复现基准

前两项来自本次 inputs.json。源码、库依据环境记录，脚本为交接时本地字节，换行差异也会改变哈希。

| 文件 | SHA-256 |
|---|---|
| LoadSimulation | `725417b9956c4c9b9dbc1ebb2dbe2f952f7b6407b0da6e71ab9f6c1be34a47e0` |
| v1toCDS1netwrok_80x80.dat | `4b5f28f58848e49ae09c7e10418576baa8901974ae59a438fe30f340fc93264f` |
| libcarlsim.so.6.1.0 | `2ba413ce1f798cd8cd061ba8eca05249f13d6dd565ef4c2f5390ec2bb6945c3c` |
| libcarlsim-visual-stimulus.so | `aa603d0fa5487765411139b973234d4ee1b5641152f37794feee15aa8285f3b4` |
| motion_energy.cu | `7920b02de96ea0d5a47a605e5162aa7d2838a3bae4a320ffee071888bc115482` |
| motion_energy.h | `5de5c1f888688a502cd73925a7bfccb1d7c772b239de480f97b5a12f0a17e05c` |
| v1toCDS1_LoadSimulation.cpp | `1ca99571a0afed507a89bd11132080278012a23a54bc10b9c0a7bcbece13351a` |
| c0_pilot.py | `862b8481f5e6526e8873b2bc3f3d02515fe823718c8bc42af8688d2e360a47db` |
| run_c0_lxm2.sh | `754ac266bad5b08ac87623a858dc6a6cbc7f47793d1f085bc96aec48d13264f4` |
| analyze_c0_calibration.py | `c7e9a256d7ed77a84cca203a67775aefb8fba6342631c01eba4125c672e7de51` |

## 3. 每次新开 Bash 都做

在已登录 lxm2 的新终端定位项目，确认 pwd 正确。以下按顺序在同一个 shell 执行，任一步异常先排查。

```bash
export ROOT=/data/workspace/WYQ/visual-wheel-imu-PJ && cd "$ROOT" && pwd
```

恢复已验证的路径。构建脚本中的 export 只对其子进程有效。

```bash
export CARL=/home/cccchuaaaa/git/CARLsim6 CUDA_HOME=/usr/local/cuda-11.4 MT_BIN="$ROOT/.c0-sm86.Smoiegyj/LoadSimulation" RUNS="$ROOT/experiments/runs"
```

设定权重、源码、库和原始结果路径。库路径只在本终端使用，无需修改系统软链接或 bashrc。

```bash
export MT_NET="$CARL/projects/v1mt_wyq/v1toCDS1netwrok_80x80.dat" ME="$CARL/external/MotionEnergy-master/cppME/cppME" LD_LIBRARY_PATH="$CUDA_HOME/lib64:$CARL:$CARL/tools/visual_stimulus:/usr/local/lib" R42="$RUNS/20261228_1719__synthetic-motion__c0__rgb-25cases-seed42__r01"
```

核对主机、GPU 空闲情况、空间、工具链和 Python 模块，分别查看默认与指定的编译器。

```bash
hostname && whoami && nvidia-smi && df -h "$ROOT" && nvcc --version && "$CUDA_HOME/bin/nvcc" --version && g++ --version && cmake --version && pkg-config --modversion opencv4 && python3 -c 'import sys,numpy,cv2; print(sys.version,numpy.__version__,cv2.__version__)'
```

检查脚本依赖、源文件及实际库哈希。若仅缺新增分析脚本，可先跑模拟，回传后本地复核。

```bash
python3 scripts/m0/c0_pilot.py --help && sha256sum scripts/m0/{c0_pilot.py,run_c0_lxm2.sh,analyze_c0_calibration.py} "$ME/src/motion_energy.cu" "$ME/inc/motion_energy.h" v1mt/v1mt_wyq/src/v1toCDS1_LoadSimulation.cpp "$CARL/libcarlsim.so.6.1.0" "$CARL/tools/visual_stimulus/libcarlsim-visual-stimulus.so"
```

核对本轮程序和权重，检查 ldd 的完整输出。两项应为 OK，无 not found，CUDA 和 CARLsim 路径与上表一致。

```bash
test -x "$MT_BIN" && printf '%s  %s\n' 725417b9956c4c9b9dbc1ebb2dbe2f952f7b6407b0da6e71ab9f6c1be34a47e0 "$MT_BIN" 4b5f28f58848e49ae09c7e10418576baa8901974ae59a438fe30f340fc93264f "$MT_NET" | sha256sum -c - && ldd "$MT_BIN"
```

## 4. 仅在需要重建时执行

检查 `$HOME/git/CARLsim6` 指向上表目录。下列命令校验权重，用 `nvcc -ccbin g++ -std=c++14 -arch=sm_86` 编译 ME，再由 g++ 把 me.o 和加载器、CARLsim、visual stimulus、curand、cudart、OpenCV、pthread 链接。自动创建全新隐藏目录和三组试跑，输出 BUILD、PILOT。保留 build.log、ldd.txt 和试跑目录。

```bash
bash scripts/m0/run_c0_lxm2.sh
```

将刚打印的 BUILD 等号右侧完整路径粘贴到提示中，更新当前会话，并重做第 3 节最后一步。

```bash
read -r -p 'BUILD path: ' BUILD && export MT_BIN="$BUILD/LoadSimulation" && test -x "$MT_BIN" && sha256sum "$MT_BIN" && cat "$BUILD/ldd.txt"
```

验收静止、右移 MT0、上移 MT2 各 60 行，右约 0°、上约 −90°，日志各 3 秒。若重建后哈希或路径变动，保存新环境，复跑同纹理基准核查可比性。跨轮复核脚本严格比较 inputs.json 中的路径和哈希，路径改变时分别复核并人工核对来源，勿改原始 JSON。

## 5. 继续完整实验

下面以 43 为例。使用独立目录，**不要预建 FULL_RUN**。同一分钟同名冲突可改 r02。记录终端输出及当前版本。没有 .git 时另存同步来源和脚本哈希。

```bash
SEED=43
```

生成对应种子的运行路径并检查未占用。

```bash
FULL_RUN="$RUNS/$(date +%Y%m%d_%H%M)__synthetic-motion__c0__rgb-25cases-seed${SEED}__r01" && echo "$FULL_RUN" && test ! -e "$FULL_RUN"
```

启动 25 组。去掉 --full 会只跑三组，同时省略 --binary 和 --network 只生成输入。失败时保存原目录与日志，新 run 重试。

```bash
python3 scripts/m0/c0_pilot.py "$FULL_RUN" --binary "$MT_BIN" --network "$MT_NET" --full --seed "$SEED"
```

检查完成标志、汇总条目和响应总行数。正常有 25 条、每组 60 行、合计 1500 行。

```bash
python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); assert len(d)==25 and all(x["frames"]==60 and "response_sha256" in x for x in d.values()); print(len(d),"cases")' "$FULL_RUN/summary.json" && wc -l "$FULL_RUN"/*/response.txt
```

保存本轮路径到当前 shell，43 和 44 各执行一次。**把本节第一条改成 SEED=44，重新执行本节至此，包括重新生成 FULL_RUN。** 新终端可用实际完整路径重新设置 R43、R44。

```bash
printf -v "R$SEED" '%s' "$FULL_RUN" && printf '%s\n' "$FULL_RUN"
```

## 6. 数据复核与交接

每组在独立子目录运行，权重软链接指向 MT_NET。输入 `input/grating_3speed_object.dat` 是 25 字节头加 60×6400 字节灰度视频。`results/spk_MT1CDS.dat` 是 20 字节头加 int32 毫秒和神经元编号对。`results/sim_LoadSimulation.dat` 是仿真产物。三者都不能替代权重。`response.txt` 每行 8×80×80 个计数，方向、y、x 顺序。保留 `frames.csv`、`simulation.log`、`carlsim.log`、根目录 `inputs.json` 和 `summary.json`。复制到 Windows 时不需要展开每组权重软链接，保持 DAT 与 TXT 原始字节。

单轮复核示例，读取 42 的原始文件，无需 GPU。需新输出目录。复制其他轮时替换输入和输出路径。

```bash
python3 scripts/m0/analyze_c0_calibration.py "$R42" --out "$R42/metrics/audit-$(date +%Y%m%d_%H%M%S)"
```

三轮全部完成后，按同一规则复核 75 组。此处只合并不同纹理，每个种子各一轮。相同纹理重复另行分析。

```bash
REPORT="$ROOT/output/v1mt_submission/three-textures-$(date +%Y%m%d_%H%M%S)" && python3 scripts/m0/analyze_c0_calibration.py "$R42" "$R43" "$R44" --out "$REPORT" && cat "$REPORT/repeats.csv"
```

预期 Verified 75 cases。逐轮看 speeds.csv 和 cases.csv，按速度报告 repeats.csv 中三轮均值及样本标准差、终端打印的最低正确覆盖方向。confusion.csv 按种子、速度、真值方向、frame/grid 区分，unknown 单列。curves.csv 可绘启停曲线，audit.csv 记录网络种子、时长、哈希。判读规则见[结果说明](../output/v1mt_submission/seed42_verified/README.md)。

归档参照[实验管理规范](实验管理规范.md)。现有 c0_pilot.py 不自动生成正式 manifest。每个新 run 需补 manifest.yaml、README.md、命令、配置、环境、开始结束时间与退出码、版本及未提交差异、输入输出大小和哈希，记录纹理种子与各组实际网络种子。历史缺项标记未知。由总控登记 registry.csv。只回传轻量统计和日志即可复查摘要，独立重算还需要输入 DAT、放电 DAT、TXT 和 frames.csv。大型原始文件保存在服务器，不进 Git。

## 7. 故障与后续接入

- 早期构建报 `cudaErrorInvalidSymbol`，位置 `motion_energy.cu:785 d_scalingFilt`，当时用预编译 libME.a.0.3.0 并存在 CUDA 11/12 混用。采用第 4 节源码重编和第 3 节库顺序后成功。多项同时变化，无法单独归因。避免调用会清理构建目录的旧 run.sh。
- 若放电文件仅 20 字节，先看 simulation.log 末尾是否完成 3 秒。运动组直接判异常。静止组脚本可能填零，仍需核对日志。末个放电时刻不能代替仿真总时长。
- FileExistsError 表示输出目录已存在。缺 summary.json 常见于中途失败。逐组排查日志、库、显存、磁盘与软链接，不在旧目录上重试。只看到 inputs.json 和输入 DAT 时检查参数及退出码。
- `--seed` 只控制 NumPy 纹理。加载器创建 CARLsim 时没传固定随机种子。记录各组日志的 Random Seed，不承诺逐字节重复。
- 完成标定后再看[旧手册第 5–7 节](../output/v1mt_submission/C0服务器启动与首轮试跑.md)。真实序列先用 prepare_kaist_v1mt.py 生成连续零基 frame_manifest.csv 和 80×80 图，c0_pilot.py 将 --full 换为 --manifest 加清单路径并保留二进制及权重参数。此时输出位于 kaist/，无合成方向真值，不能用本复核脚本评分。核对相机时间戳、轮速 IMU 对齐和裁剪映射，再做候选 Mask、B0/C0 同段对比与 trajectory_evaluation_v2。
