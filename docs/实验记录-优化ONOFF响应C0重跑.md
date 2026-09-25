# 优化 ON/OFF 细胞响应后的 C0 重跑记录

## 1. 实验目的

本次实验保持 KAIST 图像、轮速、IMU、相机运动估计、SLAM 参数和 C0 Mask 参数不变，只替换 V1-MT 响应来源：旧 C0 响应替换为加入 ON/OFF 细胞后的 CARLsim `spk_MT1CDS.dat`。

目标是确认新的 ON/OFF 响应是否改善动态特征过滤和最终 SLAM 轨迹。

## 2. 实际融合链路

```text
KAIST 图像 → V1-MT 8方向响应 → 轮速+IMU相机自运动 → 静态背景运动预测
→ MT方向与背景方向残差 → UNKNOWN/STATIC/DYNAMIC Mask
→ 按时间戳加载 Mask → KLT 删除 DYNAMIC 特征 → 轮速+IMU+视觉 EKF
```

方向残差为 `1 - cos(theta_mt - theta_background)`。C0 参数为：`warmup=10`、`min_strength=1`、`min_confidence=0.6`、`max_abs_yaw=0.005 rad`、`dynamic_threshold=0.5`、`min_translation=0.01 m`、`foe_radius=1.5 px`。类别编码为 `UNKNOWN=0`、`STATIC=1`、`DYNAMIC=2`，SLAM 只删除类别值为 2 的特征。

## 3. 数据路径

服务器项目根目录：

```text
/home/superuser/WYQ/neuroSLAM/code-PJ/visual-wheel-imu-PJ
```

KAIST 数据：

```text
/media/superuser/LXM1/SLAM数据/KAIST/urban31/urban31-gangnam
```

新版 DAT：`experiments/stage_c_mask/urban31/group_c0_oms/spk_MT1CDS.dat`

新版 TXT：`experiments/stage_c_mask/urban31/group_c0_oms/spk_MT1CDS_optimized.txt`

新版索引：`experiments/stage_c_mask/urban31/group_c0_oms/mt_index/`

新版 Mask：`experiments/stage_c_mask/urban31/group_c0_oms/optimized_mask/`

## 4. DAT 转 TXT

`scripts/test_spk_mt1cds.py` 将 CARLsim 文件解释为二进制头部后的 `(time_ms, neuron_id)` int32 事件对。`scripts/m0/convert_mt_dat_to_txt.py` 已内置同等解析逻辑，不再依赖服务器上的测试脚本。

新版 DAT 头部：

```text
Grid3D = (80,80,8)
simulation duration = 478949 ms
```

实际执行命令：

```bash
python3 scripts/m0/convert_mt_dat_to_txt.py experiments/stage_c_mask/urban31/group_c0_oms/spk_MT1CDS.dat experiments/stage_c_mask/urban31/group_c0_oms/spk_MT1CDS_optimized.txt --bin-ms 50 --frames 9580
```

转换成功，得到 9580 行，每行 51200 个值，布局为 `direction → y → x`。

## 5. MT 索引

```bash
python3 scripts/m0/index_mt_spikes.py experiments/stage_c_mask/urban31/group_c0_oms/spk_MT1CDS_optimized.txt experiments/stage_b_m0_gate/urban31/frame_manifest.csv experiments/stage_c_mask/urban31/group_c0_oms/mt_index --overwrite
```

`mt_index_summary.json` 检查结果：

```text
manifest_frames = 9580
response_rows = 9580
frame_count_match = true
valid_rows = 9580
invalid_rows = 0
values_per_row = 51200
shape = 80×80×8
frame_duration_ms = 50
```

因此 DAT 转换不存在行数、帧数、布局或非法数值问题。

## 6. 新旧 MT 原始响应对比

完整序列统计命令：

```bash
awk -F, 'NR>1{n++;spikes+=$3;active+=$4;strength+=$5;confidence+=$6;if($4<amin||n==1)amin=$4;if($4>amax||n==1)amax=$4}END{printf("frames=%d mean_spikes=%.3f mean_active_ratio=%.6f mean_strength=%.3f mean_confidence=%.3f active_min=%.6f active_max=%.6f\n",n,spikes/n,active/n,strength/n,confidence/n,amin,amax)}' experiments/stage_c_mask/urban31/group_c0_oms/mt_index/mt_frame_summary.csv
```

| 指标 | 旧 C0 | 新 ON/OFF | 变化 |
|---|---:|---:|---:|
| 平均 spike 数 | 10034.772 | 7263.041 | -27.6% |
| 平均 active pixel ratio | 11.2861% | 4.3597% | -61.4% |
| 平均 active 强度 | 12.232 | 24.052 | +96.6% |
| 平均方向置信度 | 0.791 | 0.784 | 基本不变 |
| active ratio 最小值 | 3.6406% | 0% | 新版 1 个零响应帧 |
| active ratio 最大值 | 57.3906% | 38.3594% | -33.2% |

新版不是完全无响应，也不是方向置信度崩溃，而是变成了“更少像素、更高强度”的稀疏响应。零响应帧检查为新版 1 帧、旧版 0 帧，该差异不足以解释整段轨迹退化。

## 7. 新版完整 Mask

```bash
python3 scripts/m0/generate_full_slam_masks.py experiments/stage_c_mask/urban31/group_c0_oms/spk_MT1CDS_optimized.txt experiments/stage_c_mask/urban31/group_c0_oms/mt_index/mt_index.csv experiments/stage_b_m0_gate/urban31/frame_manifest.csv experiments/stage_b_m0_gate/urban31/camera_motion.csv experiments/stage_c_mask/urban31/group_c0_oms/optimized_mask --config config/KAIST.yaml --warmup-frames 10 --min-strength 1 --min-confidence 0.6 --max-abs-yaw-rad 0.005 --dynamic-threshold 0.5 --mask-residual direction --motion-frame-offset 0 --min-translation-m 0.01 --foe-radius-px 1.5
```

完整序列状态：

```text
frame_count = 9580
ok = 8662
warmup = 10
invalid_motion = 34
rotation_gate = 641
invalid_geometry = 233
```

像素比例：

| 类别 | 旧 C0 约值 | 新 ON/OFF |
|---|---:|---:|
| UNKNOWN | 85.12% | 94.56% |
| STATIC | 7.35% | 2.14% |
| DYNAMIC | 7.53% | 3.30% |

新版 ROI 统计为 `unknown=25365497`、`static=574557`、`dynamic=883946`、`dynamic_ratio=0.03295355`。

## 8. 新版 C0 SLAM

YAML 只修改了 `dynamic_mask.manifest`，指向：

```text
experiments/stage_c_mask/urban31/group_c0_oms/optimized_mask/mask_manifest.csv
```

运行命令：

```bash
xvfb-run -a ./bin/RunKAISATData experiments/stage_e_evaluation/urban31/group_c0_direction_v1/KAIST_C0_OPT.yaml "/media/superuser/LXM1/SLAM数据/KAIST/urban31/urban31-gangnam" > experiments/stage_c_mask/urban31/group_c0_oms/optimized_c0.log 2>&1
```

系统结果：

```text
visual_frames = 9578
visual_ekf_updates = 7129
mask_matched_frames = 9578
mask_missing_frames = 0
mask_fallback_frames = 0
dynamic_discarded_features = 47621
dynamic_discarded_new_features = 29313
dynamic_discarded_history_features = 18308
dynamic_unknown_features = 1438207
initialized = 1
final_z = 0.00502142
```

与旧 C0 的对比：

| 指标 | 旧 C0 | 新 ON/OFF | 变化 |
|---|---:|---:|---:|
| visual EKF updates | 7051 | 7129 | +1.1% |
| dynamic discarded features | 136785 | 47621 | -65.2% |
| discarded new features | 98867 | 29313 | -70.4% |
| discarded history features | 37918 | 18308 | -51.7% |
| matched/missing/fallback | 9578/0/0 | 9578/0/0 | 一致 |

这说明 Mask 接入和时间匹配正常，但新版删除的动态特征显著减少，UNKNOWN 特征大量增加。

## 9. 轨迹评测

```bash
python3 scripts/evaluate_trajectory.py experiments/stage_c_mask/urban31/group_c0_oms/optimized_trajectory.txt "/media/superuser/LXM1/SLAM数据/KAIST/urban31/urban31-gangnam/global_pose.csv" --output-dir experiments/stage_c_mask/urban31/group_c0_oms/evaluation
```

新版结果：ATE RMSE `123.928 m`，ATE 均值 `113.126 m`，ATE 最大 `224.395 m`，绝对航向 RMSE `43.454°`，相邻帧 RPE RMSE `0.630 m`，1/5/10 秒 RPE 分别为 `10.774/52.547/103.751 m`，10/50/100 米 RPE 分别为 `8.567/38.208/73.929 m`。

| 指标 | 旧 C0 | 新 ON/OFF | 相对变化 |
|---|---:|---:|---:|
| ATE RMSE | 89.068 m | 123.928 m | **恶化 39.1%** |
| ATE 均值 | 81.008 m | 113.126 m | **恶化 39.7%** |
| ATE 最大值 | 168.431 m | 224.395 m | **恶化 33.2%** |
| 绝对航向 RMSE | 44.901° | 43.454° | 改善 3.2% |
| 相邻帧 RPE RMSE | 0.683 m | 0.630 m | 改善 7.8% |
| 1 秒 RPE RMSE | 10.801 m | 10.774 m | 基本不变 |
| 5 秒 RPE RMSE | 52.483 m | 52.547 m | 基本不变 |
| 10 秒 RPE RMSE | 103.621 m | 103.751 m | 基本不变 |
| 10 米 RPE RMSE | 8.613 m | 8.567 m | 改善 0.5% |
| 50 米 RPE RMSE | 38.461 m | 38.208 m | 改善 0.7% |
| 100 米 RPE RMSE | 74.355 m | 73.929 m | 改善 0.6% |

新版局部 RPE 略有改善，但整段 ATE 明显恶化，不能判定为整体性能提升。

## 10. 几何门控消融

所有消融均使用新版 TXT、前 0–999 帧和其余相同参数。

| 实验 | ok | rotation gate | invalid geometry | Dynamic | Static | Unknown | Dynamic ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 806 | 4 | 176 | 68249 | 80012 | 2651739 | 2.4375% |
| no rotation | 810 | 0 | 176 | 68533 | 80224 | 2651243 | 2.4476% |
| no FOE | 806 | 4 | 176 | 68480 | 80109 | 2651411 | 2.4457% |
| no translation gate | 982 | 4 | 0 | 75941 | 82987 | 2641072 | 2.7122% |

完整序列关闭最小平移门限后：`ok=8895`、`invalid_geometry=0`、`dynamic_ratio=3.3377%`，而原始为 `3.2954%`，只增加约 1.3%。

判断：旋转门控和 FOE 门控不是主要问题；最小平移门限是次要因素；主因仍是 ON/OFF 响应 active pixel ratio 从 11.29% 降到 4.36%。

## 11. 最终结论

1. DAT 解析、50 ms 聚合、TXT 格式、9580 帧对齐全部通过。
2. Mask 时间匹配正常：9578 个视觉帧全部命中，missing/fallback 均为 0。
3. SLAM 初始化和数值运行正常，`final_z=0.00502142`，不存在明显崩溃或平面约束失效。
4. 新版方向置信度仍约为 0.784，因此不像方向编码完全错误。
5. 新版响应覆盖率显著下降，UNKNOWN 增加，动态特征删除量下降 65.2%。
6. 新版 ATE RMSE 比旧 C0 恶化 39.1%，当前 ON/OFF 版本不能作为性能提升版本。

最合理的技术解释是：ON/OFF 细胞改变了 MT 响应的空间稀疏性和强度分布。剩余响应强度较高，但覆盖区域过小，导致动态区域漏检并重新进入视觉 EKF。

## 12. 后续建议

优先检查 V1-MT 输出，不要继续优先修改 SLAM 参数：

1. 确认 ON 与 OFF 响应是否需要合并后再作为 MT 输入；
2. 检查 8 个方向通道的 neuron ID 映射是否与旧版完全一致；
3. 对比新旧每个方向的总 spike 数，确认是否只有部分方向输出；
4. 检查是否需要时间窗口累积或空间聚合；
5. 评估进入 Mask 前的响应归一化和 strength/confidence 阈值；
6. 在前 1000 帧上做响应级消融后，再决定是否重跑完整 urban31；
7. `min-translation-m=0` 只作为消融实验，不建议直接替换正式 C0 参数。

每次实验只改变一个因素，避免同时修改 ON/OFF 网络、响应编码、Mask 阈值和 SLAM 前端策略。
