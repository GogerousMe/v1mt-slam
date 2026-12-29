# RD-VIO与当前模型初步效果对比

状态：`PRELIMINARY RESULT / UNIFIED EVALUATION PENDING`  
整理日期：2026-10-19  
目标数据集：KAIST `urban31`  
正式评测器：`trajectory_evaluation_v2`  

> B0、C0和C3.2为项目统一评测后的正式实测结果。RD-VIO已在KAIST `urban31`上得到阶段性ATE结果，但当前使用evo的SE(3)对齐，尚未确认完整时间覆盖、轨迹参考点和项目统一SE(2)指标，因此暂不进入正式排名，也不写入`experiments/registry.csv`。

## 1. 当前结论

- 在项目正式统一评测结果中，当前完整序列全局ATE最优方法仍是C0，ATE RMSE为`89.068 m`。
- C3.2的ATE RMSE为`91.161 m`，略差于C0，但相邻位置RPE以及中长尺度相对运动指标优于C0。
- RD-VIO阶段性评测得到ATE RMSE `37.497773 m`，采用SE(3) Umeyama刚体对齐，没有进行尺度校正。
- 若轨迹确实覆盖完整Urban31、估计轨迹与`reference_imu.tum`参考点一致，并在统一评测后保持该量级，则RD-VIO将明显优于当前B0、C0和C3.2。
- 根据`SSE / RMSE²`推算，本次约关联`1002`个位姿。需要确认这些位姿是否为覆盖完整序列的稀疏关键帧，而不是只覆盖局部片段。

## 2. 当前实测结果与RD-VIO阶段性结果

| 方法 | 系统输入与定义 | ATE RMSE | 绝对航向RMSE | 相邻位置RPE RMSE | 
|---|---|---|---|---|
| B0 | 轮速+IMU+视觉+RANSAC+平面约束，无Mask | 108.776 m | 6.481° | **0.572547 m** | 
| C0 | B0+RGB V1–MT方向残差候选Mask | **89.068 m** | **2.721°** | 0.682901 m | 
| C3.2 | C0+DVS/OMS后融合与UNKNOWN类别保护 | 91.161 m | 4.206° | 0.648888 m | 
| RD-VIO | 单目RGB+完整六轴IMU，IMU-PARSAC+滑窗视觉惯性优化 | **37.497773 m** | 待统一评测 | 待统一评测 | 


