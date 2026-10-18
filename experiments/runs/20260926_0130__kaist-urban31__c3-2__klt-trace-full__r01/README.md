# C3.2 KLT Trace Full

## 实验问题

真实KLT删点的新点/历史点属性和空间位置，能否解释C3.2完整序列的正负增益区间。

## 父实验与唯一变量

父实验为`20260926_0100__kaist-urban31__c3-2__frontend-full__r01`。唯一变量是启用只读逐特征CSV和只读C0参考Mask标签；SLAM过滤逻辑不变。

## 数据和配置

KAIST urban31，9,580张有效源图，产生9,578个视觉帧。配置身份见`run_config.json`。

## 完整性检查

9,578帧Mask全部匹配，无missing或fallback；前端离散字段与父实验逐帧一致；参考Mask对所有删点可用。

## 核心指标

指标来源：`diagnostics/feature_trace_analysis/summary.json`和`intervals.csv`。完整解释见`analysis.md`。

## 定性观察

C3.2新增删除并不集中在单一图像区域。正向窗口中的历史轨迹删除比例高于负向窗口。

## 是否支持假设

支持“补充支路应先经过真实轨迹确认”的后续消融假设；不构成动态Mask准确率证明。

## 风险和下一步

urban31无像素级动态真值；本地归档缺少本次轨迹文件。下一步进行C3.3 track-confirmed supplement短跑，并并行推进VIODE真值评测。
