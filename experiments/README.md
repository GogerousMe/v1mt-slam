# 实验数据目录

当前实验总表：[`registry.csv`](registry.csv)

实验规范：[`../docs/实验管理规范.md`](../docs/实验管理规范.md)

旧目录映射：[`MIGRATION.md`](MIGRATION.md)

> 从2026-09-25后的新实验开始，采用 `experiments/runs/<run_id>/` 单次实验目录。下面的stage目录是历史结构，暂不移动以保持已有链接有效。

本目录用于保存各阶段可复现的实验结果。不要用新的运行结果覆盖旧目录；每次实验建立独立的 `run_YYYYMMDD_HHMM_<tag>` 目录。

## 目录约定

```text
experiments/
├── registry.csv            # 全部实验的机器可读总表
├── templates/              # 新实验manifest和README模板
├── runs/                   # 新实验：每次完整运行一个目录
├── stage_a_baseline/       # 无 V1-MT：轮速+IMU、视觉融合基线
├── stage_b_m0_gate/        # MT观测、自运动补偿和残差闸门
├── stage_c_masks/          # 完整动态概率和Mask
├── stage_d_frontend/       # Mask感知前端运行结果
├── stage_e_evaluation/     # A/B/C/D统一对比
└── stage_f_spatial_cells/  # 空间细胞和经验地图结果
```

## 每次运行至少保存

```text
run_xxx/
├── metadata.yaml           # 数据序列、代码版本、命令、依赖和参数
├── config/                 # 本次实际使用的配置副本
├── raw/                    # 程序原始输出，不得只保存对齐结果
├── aligned/                # 对齐后的估计与真值
├── metrics/                # JSON/CSV/TXT评估结果
├── plots/                  # 轨迹、误差、特征和Mask图
└── logs/                   # 构建和运行日志
```

## 重要规则

1. 原始轨迹与对齐轨迹同时保存。对齐结果无法恢复原始坐标，也可能不含姿态。
2. 位姿输出应包含 `timestamp x y z qx qy qz qw`，或至少包含平面评估需要的 `timestamp x y yaw`。
3. yaw 必须从最终的 `R_G_O` 提取，不能使用可能与视觉更新不同步的 `x_n`。
4. 每次运行保存代码提交号和工作区差异；工作区非干净时保存 `git diff`。
5. A/B/C/D 对比必须使用相同数据范围、标定、EKF和RANSAC参数。
6. CARLsim 使用固定随机种子；不能固定时运行多次并记录种子。
7. 大型数据、图像序列和二进制响应默认不提交 Git；是否纳入版本控制由后续 `.gitignore` 策略决定。
8. `pipeline_stage`、`method_id`和`run_id`不得混用；正式无Mask视觉基线统一叫B0。
9. 新实验不得覆盖旧目录，且同一次实验的MT、Mask、轨迹和评测必须归入同一run。
10. HTML/PPT不是数值源；正式结果从manifest、metrics JSON和diagnostics CSV生成。
