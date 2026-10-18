# C3.3前1000帧轨迹确认检查

## 实验问题

仅对C3.2相对C0新增的`UNKNOWN -> DYNAMIC`区域应用历史轨迹确认，是否能够减少补充区域中新点的即时误删，同时保持C0动态删除行为不变。

## 父实验与唯一变量

- 父实验：`20260926_0100__kaist-urban31__c3-2__frontend-full__r01`；
- 候选Mask：C3.2完整Mask；
- 参考Mask：C0完整Mask；
- 唯一变量：`dynamic_mask.supplement_policy=history_confirmed`；
- C0动态点仍立即删除，C3补充新点首次命中保留，成为历史轨迹且再次命中后删除。

## 完整性检查

- 源图：1000张成功读取，55张缺失；
- 视觉帧：998；
- Mask matched：998；
- Mask missing/fallback：0/0；
- 视觉EKF更新：771。

## 前端结果

- C0原有动态删除：9523；
- C3补充历史点确认后删除：285；
- C3补充新点首次保留：425；
- 总删除：9808，其中新点6420、历史点3388；
- 无STATIC冲突，无参考Mask缺失。

## 当前结论

轨迹确认机制按设计生效，且未造成Mask缺失、回退或视觉更新枯竭。轨迹评测和与高精度C3.2诊断CSV的公共前缀比较尚未归档，因此本run状态仍为`running`，不能形成定位精度结论。

## 待补产物

- 服务器`config.yaml`、`run.log`、`frontend_stats.csv`和`feature_trace.csv`的路径与哈希；
- `trajectory_evaluation_v2`输出；
- C3.2/C3.3前端公共前缀比较JSON；
- 代码commit和服务器环境信息。
