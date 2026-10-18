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
12. `generate_dual_branch_slam_masks.py`：同时读取C0与C1/C2响应，以同一自运动计算两套方向残差并进行C3后融合。
13. `visualize_dual_branch_fusion.py`：自动选择C3新增动态最多的帧，输出C0/C2响应、C0/C3 Mask和新增来源六联图。
14. `filter_dual_branch_additions.py`：以C0为锚点，对原始C3新增区域增加空间邻域、连通面积和时间连续性约束。
15. `audit_mask_feature_impact.py`：在每帧同一批Shi–Tomasi候选角点上查询两套Mask，统计候选方案相对基线新增删除的视觉特征并生成落点图。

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

## C3双链路后融合

第一版C3把RGB V1–MT作为A支路，把DVS/OMS V1–MT作为B支路。两条支路独立计算方向残差，B支路只补充动态证据，不能单独把像素判为静态。

融合公式：

```text
supplement: score = A + weight_b * (1-A) * B
max:        score = max(A, weight_b * B)
confirm:    score = min(A, B)，且两支路都有效时才分类
```

先检查C0和C2的索引、帧号、时间戳及文件字节范围是否完全一致：

```bash
python3 scripts/m0/generate_dual_branch_slam_masks.py "/home/superuser/WYQ/carlsim6/projects/wyq/results/dataProcessedTXT/spk_MT1CDS.txt" experiments/stage_b_m0_gate/urban31/mt_index/mt_index.csv experiments/stage_c_mask/urban31/group_c0_oms/spk_MT1CDS_optimized.txt experiments/stage_c_mask/urban31/group_c0_oms/mt_index/mt_index.csv experiments/stage_b_m0_gate/urban31/frame_manifest.csv experiments/stage_b_m0_gate/urban31/camera_motion.csv experiments/runs/20260925_0000__kaist-urban31__c3__alignment-check__r01 --config config/KAIST.yaml --start-frame 0 --end-frame 999 --validate-only
```

用`weight_b=0`生成前1000帧回归结果。该结果必须与C0前1000帧逐像素一致：

```bash
python3 scripts/m0/generate_dual_branch_slam_masks.py "/home/superuser/WYQ/carlsim6/projects/wyq/results/dataProcessedTXT/spk_MT1CDS.txt" experiments/stage_b_m0_gate/urban31/mt_index/mt_index.csv experiments/stage_c_mask/urban31/group_c0_oms/spk_MT1CDS_optimized.txt experiments/stage_c_mask/urban31/group_c0_oms/mt_index/mt_index.csv experiments/stage_b_m0_gate/urban31/frame_manifest.csv experiments/stage_b_m0_gate/urban31/camera_motion.csv experiments/runs/20260925_0010__kaist-urban31__c3__supplement-w000-first1000__r01 --config config/KAIST.yaml --fusion supplement --branch-b-weight 0 --start-frame 0 --end-frame 999
```

```bash
python3 scripts/m0/compare_slam_masks.py experiments/stage_b_m0_gate/urban31/clips/dev_first1000_slam_masks/mask_manifest.csv experiments/runs/20260925_0010__kaist-urban31__c3__supplement-w000-first1000__r01/mask_manifest.csv
```

回归通过后，分别在独立目录生成`weight_b=0.25`和`weight_b=0.5`的候选Mask。不要覆盖权重0结果，也不要在短片段验收前运行完整SLAM：

```bash
python3 scripts/m0/generate_dual_branch_slam_masks.py "/home/superuser/WYQ/carlsim6/projects/wyq/results/dataProcessedTXT/spk_MT1CDS.txt" experiments/stage_b_m0_gate/urban31/mt_index/mt_index.csv experiments/stage_c_mask/urban31/group_c0_oms/spk_MT1CDS_optimized.txt experiments/stage_c_mask/urban31/group_c0_oms/mt_index/mt_index.csv experiments/stage_b_m0_gate/urban31/frame_manifest.csv experiments/stage_b_m0_gate/urban31/camera_motion.csv experiments/runs/20260925_0020__kaist-urban31__c3__supplement-w025-first1000__r01 --config config/KAIST.yaml --fusion supplement --branch-b-weight 0.25 --start-frame 0 --end-frame 999
```

```bash
python3 scripts/m0/generate_dual_branch_slam_masks.py "/home/superuser/WYQ/carlsim6/projects/wyq/results/dataProcessedTXT/spk_MT1CDS.txt" experiments/stage_b_m0_gate/urban31/mt_index/mt_index.csv experiments/stage_c_mask/urban31/group_c0_oms/spk_MT1CDS_optimized.txt experiments/stage_c_mask/urban31/group_c0_oms/mt_index/mt_index.csv experiments/stage_b_m0_gate/urban31/frame_manifest.csv experiments/stage_b_m0_gate/urban31/camera_motion.csv experiments/runs/20260925_0030__kaist-urban31__c3__supplement-w050-first1000__r01 --config config/KAIST.yaml --fusion supplement --branch-b-weight 0.5 --start-frame 0 --end-frame 999
```

每个输出目录中的`frames.csv`记录A/B有效像素、各自动态像素、融合新增动态像素和被抑制的A动态像素；`metadata.json`保存总体比例和融合参数。补充式融合下`suppressed_a_dynamic_pixels`应始终为0。

权重候选生成后，自动选择新增动态最多的20帧，并加入指定的连续片段生成六联图：

```bash
python3 scripts/m0/visualize_dual_branch_fusion.py "/home/superuser/WYQ/carlsim6/projects/wyq/results/dataProcessedTXT/spk_MT1CDS.txt" experiments/stage_b_m0_gate/urban31/mt_index/mt_index.csv experiments/stage_b_m0_gate/urban31/clips/dev_first1000_slam_masks/mask_manifest.csv experiments/stage_c_mask/urban31/group_c0_oms/spk_MT1CDS_optimized.txt experiments/stage_c_mask/urban31/group_c0_oms/mt_index/mt_index.csv experiments/runs/20260925_0030__kaist-urban31__c3__supplement-w050-first1000__r01/mask_manifest.csv experiments/runs/20260925_0030__kaist-urban31__c3__supplement-w050-first1000__r01/frames.csv experiments/stage_b_m0_gate/urban31/frame_manifest.csv experiments/runs/20260925_0030__kaist-urban31__c3__supplement-w050-first1000__r01/diagnostics/fusion_panels --top-k 20 --frames "118-122,279-281,392-394,431-438,85,161,467,539" --overwrite
```

第六格颜色含义：橙色表示`C0 STATIC -> C3 DYNAMIC`，洋红色表示`C0 UNKNOWN -> C3 DYNAMIC`。生成的`selected_frames.csv`会分别统计两类新增像素。

## C3.1空间与时间过滤

`expansion`只保留C0动态区域邻域内的C3新增像素；`expansion_persistent`还允许远离C0、面积达到阈值并在短时间窗内持续出现的新区域。两种模式都严格保留C0原有动态像素。

`--source-policy all`保持C3.1原有行为；`--source-policy unknown_only`用于C3.2，只允许`C0 UNKNOWN -> DYNAMIC`，不允许C2单独推翻C0的STATIC判断。

生成前1000帧C3.1a邻域补全Mask：

```bash
python3 scripts/m0/filter_dual_branch_additions.py experiments/stage_b_m0_gate/urban31/clips/dev_first1000_slam_masks/mask_manifest.csv experiments/runs/20260925_0030__kaist-urban31__c3__supplement-w050-first1000__r01/mask_manifest.csv experiments/stage_b_m0_gate/urban31/frame_manifest.csv experiments/runs/20260926_0010__kaist-urban31__c3-1a__expansion-r2-first1000__r01 --mode expansion --start-frame 0 --end-frame 999 --spatial-radius 2 --overwrite
```

生成前1000帧C3.1b邻域补全与持续新目标Mask：

```bash
python3 scripts/m0/filter_dual_branch_additions.py experiments/stage_b_m0_gate/urban31/clips/dev_first1000_slam_masks/mask_manifest.csv experiments/runs/20260925_0030__kaist-urban31__c3__supplement-w050-first1000__r01/mask_manifest.csv experiments/stage_b_m0_gate/urban31/frame_manifest.csv experiments/runs/20260926_0020__kaist-urban31__c3-1b__expansion-persistent-first1000__r01 --mode expansion_persistent --start-frame 0 --end-frame 999 --spatial-radius 2 --min-new-component-area 4 --temporal-window 3 --temporal-min-hits 2 --temporal-radius 2 --overwrite
```

将上述任一输出目录的`mask_manifest.csv`和`frames.csv`替换到`visualize_dual_branch_fusion.py`命令的C3位置，即可按相同布局生成过滤后六联图。

生成前1000帧C3.2类别感知安全Mask：

```bash
python3 scripts/m0/filter_dual_branch_additions.py experiments/stage_b_m0_gate/urban31/clips/dev_first1000_slam_masks/mask_manifest.csv experiments/runs/20260925_0030__kaist-urban31__c3__supplement-w050-first1000__r01/mask_manifest.csv experiments/stage_b_m0_gate/urban31/frame_manifest.csv experiments/runs/20260926_0030__kaist-urban31__c3-2__unknown-only-first1000__r01 --mode expansion_persistent --source-policy unknown_only --start-frame 0 --end-frame 999 --spatial-radius 2 --min-new-component-area 4 --temporal-window 3 --temporal-min-hits 2 --temporal-radius 2 --overwrite
```

C3.2仍保留C3.1b的空间和时间筛选，只新增一项类别冲突策略。`metadata.json`中的`policy_rejected_from_static`应等于被保护的STATIC格点数，`source_policy_respected`必须为`true`。

在前1000帧同一批候选特征上审计C0与C3.2：

```bash
python3 scripts/m0/audit_mask_feature_impact.py "/media/superuser/LXM1/SLAM数据/KAIST/urban31/urban31-gangnam" experiments/stage_b_m0_gate/urban31/frame_manifest.csv experiments/stage_b_m0_gate/urban31/clips/dev_first1000_slam_masks/mask_manifest.csv experiments/runs/20260926_0030__kaist-urban31__c3-2__unknown-only-first1000__r01/mask_manifest.csv experiments/runs/20260926_0040__kaist-urban31__c3-2__feature-impact-first1000__r01 --start-frame 0 --end-frame 999 --max-corners 200 --quality-level 0.01 --min-distance 40 --top-k 20 --frames "85,118-122,161,279-281,392-394,431-438,467,539,590" --overwrite
```

`features.csv`记录全部候选角点及两套Mask类别；`frames.csv`记录逐帧命中数；`summary.json`记录总体比例；面板第三栏的洋红点是C3.2相对C0新增判为动态、因此可能被前端额外删除的候选特征。该工具逐帧独立检测角点，只用于隔离Mask影响，不等价于有历史状态的KLT与EKF正式结果。

## C3.3轨迹确认补充策略

C3.3不修改候选Mask，而是在前端延迟执行C3补充区域的删除：C0已经判为动态的点仍立即删除；位于`C0 UNKNOWN -> C3.2 DYNAMIC`区域的新点首次命中时先保留，只有它成为KLT历史点且再次命中候选Mask后才删除。`C0 STATIC -> C3.2 DYNAMIC`冲突不会触发删除，参考Mask缺失时整帧安全放行。

使用`prepare_track_confirmed_config.py`从既有C3.2配置生成独立实验配置。运行时必须同时提供C3.2候选Mask manifest和C0参考Mask manifest；生成配置中的`dynamic_mask.supplement_policy`应为`history_confirmed`。默认配置仍为`all`，因此不会改变既有C0和C3.2结果。

## C0/C3.2真实前端短跑

`RunKAISATData`支持可选的第三个参数`max_stereo_images`。指定1000时，它会在第1000张成功读取的源图及其后续同步传感器记录处理完成后、读取下一张图之前正常退出。按当前KAIST同步与视觉初始化流程，1000张成功读取的源图会产生998条视觉更新记录；两组对照必须同时满足`loaded_images=1000`、`visual_frames=998`、`mask_matched=998`和`mask_missing=0`。

`prepare_frontend_short_run_configs.py`从同一个基础配置生成C0和C3.2两份配置快照，分别绑定Mask manifest和独立的frontend CSV。`compare_frontend_short_runs.py`要求两份CSV的帧号与时间戳完全对齐，然后输出总体、逐帧和每100帧分段比较。短跑只验收前端行为，不将短片段轨迹误作正式ATE结论。
