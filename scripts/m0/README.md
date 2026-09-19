# M0 离线验证工具

这些工具只处理离线数据，不修改 SLAM 或 V1-MT 主程序。

## 依赖

- Python 3.8+
- NumPy
- OpenCV Python

## 数据链路

1. `prepare_kaist_v1mt.py`：生成等比例缩放、padding 后的 80×80 图像、帧清单和元数据。
2. `export_ego_motion.py`：在相机时间边界插值轮速并积分区间内 IMU `wz`。
3. `index_mt_spikes.py`：流式检查大型 MT 放电 TXT，并建立逐行随机访问索引。
4. `build_camera_motion.py`：由轮速平移、IMU yaw 和外参生成车辆/相机帧间变换。
5. `decode_mt_clip.py`：解码指定片段的八方向响应、强度、置信度和群体方向。
6. `predict_background_motion.py`：计算低分辨率相机内参、FOE平移方向和旋转光流。
7. `validate_motion_residual.py`：计算方向残差、八维响应分布残差和初始三态Mask。
8. `render_mask_overlay.py`：将三态Mask融合到V1-MT输入图，并输出四联诊断图。
9. `export_slam_masks.py`：裁出有效ROI，将三态Mask恢复到相机分辨率，并生成C++时间戳清单。
10. `generate_full_slam_masks.py`：直接流式读取MT索引，逐帧生成完整序列Mask，避免大型中间NPZ并支持续跑。
11. `compare_slam_masks.py`：逐帧比较两个Mask导出，用于确认流式工具与原片段链路完全一致。

## urban31 前1000帧运行命令

以下命令均在项目根目录执行，且每条命令都是单行 Bash 命令。

生成相机帧间运动：

```bash
python3 scripts/m0/build_camera_motion.py experiments/stage_b_m0_gate/urban31/odom_delta.csv experiments/stage_b_m0_gate/urban31/camera_motion.csv --config config/KAIST.yaml --overwrite
```

预测前1000帧静态背景运动：

```bash
python3 scripts/m0/predict_background_motion.py experiments/stage_b_m0_gate/urban31/camera_motion.csv experiments/stage_b_m0_gate/urban31/frame_manifest.csv experiments/stage_b_m0_gate/urban31/clips/dev_first1000_background --config config/KAIST.yaml --start-frame 0 --end-frame 999 --render-step 5 --overwrite
```

计算前1000帧运动残差和初始Mask：

```bash
python3 scripts/m0/validate_motion_residual.py experiments/stage_b_m0_gate/urban31/clips/dev_first1000/mt_decoded.npz experiments/stage_b_m0_gate/urban31/clips/dev_first1000_background/background_motion.npz experiments/stage_b_m0_gate/urban31/frame_manifest.csv experiments/stage_b_m0_gate/urban31/clips/dev_first1000_residual --warmup-frames 10 --min-strength 1 --min-confidence 0.6 --max-abs-yaw-rad 0.005 --dynamic-threshold 0.5 --mask-residual direction --render-step 5 --overwrite
```

不重新计算残差，直接生成更清楚的Mask融合图和四联图：

```bash
python3 scripts/m0/render_mask_overlay.py experiments/stage_b_m0_gate/urban31/clips/dev_first1000_residual/motion_residual.npz experiments/stage_b_m0_gate/urban31/frame_manifest.csv experiments/stage_b_m0_gate/urban31/clips/dev_first1000_mask_overlay --render-step 5 --dynamic-alpha 0.65 --static-alpha 0.12 --overwrite
```

导出供neuroSLAM读取的1280×560三态Mask：

```bash
python3 scripts/m0/export_slam_masks.py experiments/stage_b_m0_gate/urban31/clips/dev_first1000_residual/motion_residual.npz experiments/stage_b_m0_gate/urban31/frame_manifest.csv experiments/stage_b_m0_gate/urban31/clips/dev_first1000_slam_masks --config config/KAIST.yaml --overwrite
```

输出的 `mask_manifest.csv` 可填写到 `dynamic_mask.manifest`。开启 `sys_config.enable_dynamic_mask: 1` 后重新编译运行；前1000帧以外没有Mask时，默认自动恢复无Mask的B组流程。

## 完整序列流式生成

正式生成完整序列前，先用相同的0～999帧验证流式实现。流式工具一次只在内存中保留一帧MT响应，直接输出全分辨率Mask；中断后使用完全相同的命令并增加`--resume`即可继续。

完成0～999帧后，必须用`compare_slam_masks.py`与上述`dev_first1000_slam_masks`逐像素比较。只有差异像素为0，才使用一个新的输出目录处理完整9580帧。

## 时间与坐标约定

- `frame_manifest.csv` 保存 KAIST 原始纳秒时间戳。
- MT 第 `k` 行默认对应进入图像帧 `k` 的运动，即相机区间 `k-1 -> k`。
- `--motion-frame-offset` 可用于检查 V1-MT 时间延迟，默认值为0。
- 图像坐标中 `x` 向右、`y` 向下；八方向角分别为 `0,-45,-90,-135,180,135,90,45` 度。
- 80×80 输入的有效图像区域为等比例缩放后的 80×35，padding 不参与判断。

## 第一版算法边界

`predict_background_motion.py` 输出的旋转光流单位是像素，而 MT 强度单位是放电次数，两者不能直接进行向量相减。因此第一版残差工具：

- 输出旋转光流供诊断；
- 只在 `abs(delta_yaw) <= --max-abs-yaw-rad` 的小转角帧上分类；
- 大转角、低响应、低置信度、FOE附近、静止和时间缺口均输出 `UNKNOWN`；
- 同时输出群体方向余弦残差和八维响应分布余弦残差；
- 没有人工真值时只生成候选Mask，不能宣称M0验证通过。

正式转弯方案需要用IMU对图像预先去旋转后重新运行V1-MT，或先标定放电响应到像素速度的映射。
