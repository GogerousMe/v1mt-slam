# SLAM–V1-MT 融合流程与 C0 重跑指南

本文记录当前仓库中 SLAM 与 V1-MT 的实际融合方式，以及将 CARLsim 的 `spk_MT1CDS.dat` 转成当前 M0/C0 工具链所需 TXT 的命令。

## 1. 实际融合关系

当前不是把 SLAM 位姿和 MT 响应直接拼接后送入 EKF，而是一个离线、前馈的 Mask 流程：

```text
KAIST 图像
  → V1-MT 8 方向响应
  → 轮速 + IMU 估计的相机帧间自运动
  → 静态背景运动预测
  → MT 观测方向与背景方向的残差
  → UNKNOWN / STATIC / DYNAMIC 三态 Mask
  → 按相机时间戳加载 Mask
  → KLT 中删除 DYNAMIC 特征
  → 剩余特征进入轮速 + IMU + 视觉 EKF
```

方向残差为 `1 - cos(theta_mt - theta_background)`。当前 C0 参数为：`warmup=10`、`min_strength=1`、`min_confidence=0.6`、`max_abs_yaw=0.005 rad`、`dynamic_threshold=0.5`、`min_translation=0.01 m`、`foe_radius=1.5 px`。低响应、低置信度、大转角、无效平移和 FOE 附近区域保留为 `UNKNOWN`。

SLAM 前端通过 `dynamic_mask.manifest` 按时间戳读取全分辨率 Mask；类别值 `2` 才会被删除，`0/1` 保留。若删除后剩余特征少于 `40`，且 `fail_open=1`，本帧回退为不使用 Mask。

## 2. `.dat` 到 C0 TXT

`scripts/test_spk_mt1cds.py` 解析 CARLsim 二进制文件中的 `(time_ms, neuron_id)` int32 事件，并按 50 ms 聚合。当前 M0 TXT 格式则要求：每帧一行、每行 `8×80×80=51200` 个数，顺序为 `direction → y → x`。

已新增转换器：[scripts/m0/convert_mt_dat_to_txt.py](../scripts/m0/convert_mt_dat_to_txt.py)。它内置了与 `scripts/test_spk_mt1cds.py` 等价的头部和事件解释，并将 CARLsim 的 `(x,y,direction)` 计数转成 M0 的 `(direction,y,x)` 行格式，因此服务器不需要额外导入测试脚本。

## 3. 完整 C0 命令

在 Linux 服务器项目根目录执行：

```bash
cd ~/WYQ/neuroSLAM/code-PJ/visual-wheel-imu-PJ
DATASET="/media/superuser/LXM1/SLAM数据/KAIST/urban31/urban31-gangnam"
M0="experiments/stage_b_m0_gate/urban31"
MT_DAT="experiments/spk_MT1CDS.dat"
MT_TXT="experiments/spk_MT1CDS_optimized.txt"
MASK_OUT="experiments/stage_c_mask/urban31/c0_direction_v1"
```

先确认二进制文件：

```bash
python3 scripts/test_spk_mt1cds.py --spike-file "$MT_DAT" --bin 50 --frame 1 --no-save
```

然后转换。若 `frame_manifest.csv` 有 9580 行，显式输出 9580 行，保证与 C0 时间清单一致：

```bash
python3 scripts/m0/convert_mt_dat_to_txt.py \
  "$MT_DAT" "$MT_TXT" \
  --bin-ms 50 --frames 9580
```

生成 KAIST 的 80×80 输入和时间清单：

```bash
python3 scripts/m0/prepare_kaist_v1mt.py \
  "$DATASET" "$M0"
```

建立 MT 随机访问索引：

```bash
python3 scripts/m0/index_mt_spikes.py \
  "$MT_TXT" "$M0/frame_manifest.csv" "$M0/mt_index"
```

导出轮速/IMU 帧间运动并生成相机运动：

```bash
python3 scripts/m0/export_ego_motion.py \
  "$DATASET" "$M0/frame_manifest.csv" "$M0/odom_delta.csv" \
  --config config/KAIST.yaml

python3 scripts/m0/build_camera_motion.py \
  "$M0/odom_delta.csv" "$M0/camera_motion.csv" \
  --config config/KAIST.yaml
```

用优化后的 MT 响应生成 C0 Mask：

```bash
python3 scripts/m0/generate_full_slam_masks.py \
  "$MT_TXT" \
  "$M0/mt_index/mt_index.csv" \
  "$M0/frame_manifest.csv" \
  "$M0/camera_motion.csv" \
  "$MASK_OUT" \
  --config config/KAIST.yaml \
  --warmup-frames 10 \
  --min-strength 1 \
  --min-confidence 0.6 \
  --max-abs-yaw-rad 0.005 \
  --dynamic-threshold 0.5 \
  --mask-residual direction \
  --motion-frame-offset 0 \
  --min-translation-m 0.01 \
  --foe-radius-px 1.5
```

中断后可以对同一输出目录增加 `--resume` 继续。

编译并运行 C0：

```bash
cmake -S . -B build
cmake --build build -j$(nproc)
mkdir -p result

xvfb-run -a ./bin/RunKAISATData \
  experiments/stage_e_evaluation/urban31/group_c0_direction_v1/KAIST_C0.yaml \
  "$DATASET" \
  > result/urban31_group_c0_optimized_mt.log 2>&1
```

运行配置中的 `dynamic_mask.manifest` 必须指向：

```text
experiments/stage_c_mask/urban31/c0_direction_v1/mask_manifest.csv
```

日志应检查 `dynamic_mask=ON`、Mask loaded 数量、`mask_missing_frames` 和 `mask_fallback_frames`。

最后评估：

```bash
python3 scripts/evaluate_trajectory.py \
  result/trajectory.txt \
  "$DATASET/global_pose.csv" \
  --output-dir experiments/stage_e_evaluation/urban31/group_c0_optimized_mt/evaluation
```

## 4. 结果对比注意事项

优化前后的比较必须保持以下内容不变：KAIST 图像、`frame_manifest.csv`、轮速/IMU、自运动参数、Mask 阈值、SLAM 配置和评估脚本。唯一变化应是 `.dat` 产生的 MT 响应。

同时保存旧 C0 和新 C0 的 `trajectory.txt`、`mask_manifest.csv`、`run_config.json`、日志及评估结果，避免新运行覆盖旧结果。
