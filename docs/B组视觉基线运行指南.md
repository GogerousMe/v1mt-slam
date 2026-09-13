# B组视觉基线运行指南

## 目标

B组验证现有相机、轮速计和IMU三者融合链路，不加入V1-MT，也不加入新的RANSAC或动态Mask。它是后续C组V1-MT动态特征过滤的直接对照组。

## A/B开关

统一使用配置项：

```yaml
sys_config.enable_visual_update: 0  # A组：轮速 + IMU
sys_config.enable_visual_update: 1  # B组：轮速 + IMU + KLT视觉EKF
```

当前 `config/KAIST.yaml` 已设为B1组：

```yaml
sys_config.enable_visual_update: 1
sys_config.enable_plane_update: 1
```

首次B0运行关闭平面约束后，z从0漂移到2636 m并产生明显轨迹跳变。原项目的视觉状态是6-DOF，而车辆轮速和单轴IMU不能约束roll、pitch、z，因此正式B组启用原有车辆平面约束。后续C组必须保持同一约束，保证B/C之间的主要差异只有V1-MT。进一步检查确认特征跟踪器已有基础矩阵RANSAC，阈值为0.5像素。

## 服务器编译

不要复用从其他目录复制来的 `CMakeCache.txt`。建议在服务器项目根目录使用独立构建目录：

请先确认位于项目根目录（而不是已经位于 `build/` 中），再执行：

```bash
cd ~/WYQ/neuroSLAM/code-PJ/visual-wheel-imu-PJ
cmake -S . -B build
cmake --build build -j$(nproc)
mkdir -p result
```

如果服务器没有显示器，运行时使用：

```bash
xvfb-run -a ./bin/RunKAISATData config/KAIST.yaml <urban31-gangnam目录> \
  > result/urban31_group_b.log 2>&1
```

程序启动时必须出现：

```text
[System] visual_update=ON plane_update=ON sliding_window=10
```

运行前还应核对数据目录中的时间范围。urban31的时间戳应从约
`1544678983` 秒开始；如果轨迹从其他时间开始，即使程序正常结束也不能
与urban31真值评测。

运行中每100个已处理相机帧输出一次：

```text
[Visual] frame=... tracked=... new=... lost=... map_points=... window=... ekf_updates=...
```

其中 `ekf_updates` 应随运行逐渐增加；如果长期为0，不能把该运行认定为有效B组。

## 短片段验收

先使用从urban31复制或软链接出的短片段运行，建议覆盖数百帧并包含一定平移。需要确认：

1. 程序无崩溃、断言失败、`NaN` 或 `Inf`；
2. `tracked` 长期不是0，并有持续跟踪的特征；
3. `window` 不超过配置上限；
4. `map_points` 间歇性大于0；
5. `ekf_updates` 最终大于0并持续增长；
6. `result/trajectory.txt` 的时间戳单调，位置和yaw均为有限数；
7. 轨迹没有单帧巨大跳变。

## 完整urban31输出

短片段通过后再运行完整序列，保存：

```text
trajectory.txt
global_pose.csv
运行时使用的KAIST.yaml
控制台日志
Git提交号与git diff
aligned_est.txt
aligned_gt.txt
评测指标和轨迹图
```

正式比较时，A/B必须使用相同的数据范围、标定、轮速/IMU参数和评测脚本。B组稳定后再进入M0，避免把原视觉链路问题误认为V1-MT问题。
