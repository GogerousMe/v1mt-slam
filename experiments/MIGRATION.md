# 现有实验迁移映射

本文件用于非破坏式整理。现有文件暂不移动，新的Method ID和Run ID通过本表与 `registry.csv` 映射。

## 方法命名映射

| 新Method ID | 旧称呼 | 定义 |
|---|---|---|
| A0 | 基线A | 轮速+IMU |
| B0-ablation-no-plane | B0诊断、三融合初跑 | 轮速+IMU+视觉，平面约束关闭，稳定性失败 |
| B0 | B1、B组、group_b、group_b_v2 | 轮速+IMU+视觉+RANSAC+平面，无Mask |
| C0 | C0 direction v1 | B0+RGB V1–MT方向残差Mask |
| C1 | 尚无旧称 | 事件输入+V1–MT，OMS关闭 |
| C2 | OMS版C0、ON/OFF优化版 | DVS ON/OFF+OMS pre-gate+V1–MT，其余沿用C0 |
| C3 | 双支路方案 | RGB V1–MT残差与DVS/OMS显著性后融合 |
| D1 | D1 | 新角点提取阶段动态区禁入 |

## 旧目录映射

| 新Run ID | Method | 状态 | 现有目录 | 说明 |
|---|---|---|---|---|
| legacy_20260912__kaist-urban31__a0__r01 | A0 | completed | `stage_a_baseline/run_20260912_2137_urban31_wheel_imu` | 只有旧评测；缺服务器配置、commit和依赖快照 |
| legacy_20260913__kaist-urban31__b0-no-plane__r01 | B0-ablation-no-plane | failed | `stage_a_baseline/run_20260913_0203_urban31_wheel_imu_camera` | z漂移，不能作为正式B0 |
| legacy_20260913__kaist-urban31__b0__r01 | B0 | completed | `stage_a_baseline/run_20260913_0927_urban31_wheel_imu_camera_plane` | 原始运行；v2评测位于`stage_e_evaluation/urban31/group_b_v2` |
| legacy_20260913__kaist-urban31__m0-first1000__r01 | C0候选 | completed | `stage_b_m0_gate/urban31/run_20260913_dev_first1000` | 工程链路完成，缺Mask真值 |
| legacy_20260916__kaist-urban31__d0-mask-loader__r01 | D0 | invalid | `stage_d_frontend/urban31/d0_first1000_mask` | 同目录含第一次未启用Mask运行和第二次边界验收；轨迹属于B0复现 |
| legacy_urban31__c0__rgb-mt-direction__r01 | C0 | completed | `stage_e_evaluation/urban31/group_c0_direction_v1` | v2评测位于其`evaluation_v2`子目录；Mask在服务器stage_c目录，本地未完整归档 |
| legacy_urban31__e1__b0-c0-diagnostic__r01 | E1 | completed | `stage_e_evaluation/urban31/e1_diagnostic_comparison` | 原始诊断运行位于`group_b_diag`与`group_c0_diag` |
| legacy_urban31__c2__dvs-oms-pregate-v1__r01 | C2 | completed | `stage_e_evaluation/urban31/group_c0_oms` | 本地归档不完整；只有轨迹和DAT副本，正式配置、Mask、日志和评测JSON需补齐 |

## 已知身份风险

1. `experiments/spk_MT1CDS.dat` 位于根目录，没有绑定run；迁移前不得假定它属于C0或C2。
2. `group_c0_oms/spk_MT1CDS.dat.###` 的尾部时长与人工实验记录中的正式DAT不同；生成报告和可视化前必须通过路径、大小、mtime和SHA-256确认身份。
3. B0和C0均存在旧评测与v2评测；正式比较使用v2，不删除legacy结果。
4. `stage_b_m0_gate/urban31/v1mt_input` 本地只有部分图片，不能当作9,580帧完整服务器输入归档。

## 后续迁移规则

- 第一轮只登记，不移动大文件；
- 补齐哈希后再将共享输入登记到`experiments/shared/`；
- 新实验直接使用`experiments/runs/<run_id>/`；
- 历史文件若移动，必须同时更新本表、registry和所有文档链接。
