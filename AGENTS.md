# 项目协作入口

## 开始任何任务前

依次阅读：

1. `docs/文档索引.md`
2. `docs/主方案.md`
3. `docs/当前状态.md`
4. `docs/实验管理规范.md`
5. `docs/任务板.md`
6. `experiments/registry.csv`

先总结当前目标、任务边界、父实验、输入和预期输出，再修改代码。

## 项目目标

在现有轮速+IMU+视觉EKF上，以V1–MT观察图像运动，以轮速/IMU预测静态背景运动，生成动态Mask并过滤动态视觉特征，最终比较轨迹及空间细胞经验地图。

## 正式方法组

- A0：轮速+IMU；
- B0：轮速+IMU+视觉+RANSAC+平面，无Mask；
- C0：B0+RGB V1–MT方向残差Mask；
- C1：事件输入+V1–MT，OMS关闭；
- C2：事件输入+OMS pre-gate+V1–MT；
- C3：RGB V1–MT残差与DVS/OMS显著性双支路后融合；
- D1：新角点提取阶段动态区禁入。

## 当前优先事项

先做C1/C2响应消融，区分RGB转事件、OMS、pre-gate和时间常数各自的影响；响应层未通过前不反复运行完整SLAM。并行准备VIODE真值Mask验证。

## 实验规则

- 每轮只改变一个主要因素；
- 新实验使用`experiments/runs/<run_id>/`；
- 普通MT保存响应TXT，OMS保存DAT，Mask保存原文件与manifest；
- 大型MT、Mask和轨迹不提交Git，提交其路径、哈希、配置、指标和结论；
- 正式轨迹横向比较使用`trajectory_evaluation_v2`；
- 没有真值时只能称为候选Mask；
- 不覆盖既有run；
- 不删除或移动历史产物，除非用户明确批准。

## 多会话所有权

- 总控会话：`docs/主方案.md`、`docs/当前状态.md`、`docs/任务板.md`、`experiments/registry.csv`和最终报告；
- MT/OMS会话：事件转换、OMS、V1–MT响应和MT产物；
- Mask/VIODE会话：`scripts/m0/`中的残差、Mask和真值评测；
- SLAM会话：`src/`、`include/`、前端诊断和轨迹评测。

同一文件同一时间只由一个会话修改。非总控会话不得自行改变主路线或正式实验结论，应通过交接记录提交证据。

## 用户偏好

- 给出Bash命令时必须写成一行，不使用反斜杠拆行；
- 先解释每条命令的作用；
- 服务器负责大型数据和完整运行，本地仓库负责代码、轻量指标、文档与报告。
