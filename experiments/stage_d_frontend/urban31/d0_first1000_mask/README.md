# urban31 D0第一次接入运行记录

## 结论

本次运行没有启用动态Mask，不能作为D0或C组结果；它是一次有效的B组重复性检查。

## 证据

- 日志首行为：`dynamic_mask=OFF`。
- 汇总为：`mask_matched_frames=0`、`dynamic_discarded_features=0`。
- 归档的`KAIST_D0.yaml`不包含`enable_dynamic_mask`和`dynamic_mask.*`字段。
- `trajectory.txt`与`group_b_trajectory_backup.txt`的SHA-256相同：`74715DA075228795AC8FEC39D6A50B5D33BD7403D94BD05164C7BCA1C23AAA3D`。
- 轨迹评测完全复现B组：ATE RMSE 109.141 m，航向RMSE 43.829°，RPE RMSE 0.568 m。

## 已通过部分

- `export_slam_masks.py`成功导出1000张1280×560三态PNG。
- 总体动态像素比例为5.4257%。
- `mask_00000.png`只有UNKNOWN类别属于正常现象，因为残差配置排除了前10帧V1–MT预热期。

## 原因

服务器上的基础`config/KAIST.yaml`没有上传新增的动态Mask配置段，因此`sed`找不到目标文本，两次`grep`也没有输出。加载器对缺失配置采用默认关闭策略，所以系统继续按B组运行。

## 下一次验收

重新建立包含动态配置段的`config/KAIST_D0.yaml`，先用`grep`确认，再运行。正确启动时必须出现`dynamic_mask=ON`，并由Provider报告加载1000条记录。

## 2026-09-16第二次边界测试

D0离线Mask接入通过：

- 系统启动显示`dynamic_mask=ON`。
- frame 700、800、900均为`mask=matched`，时间差接近0。
- frame 700删除10个动态特征（新点9、历史点1）。
- frame 800删除8个动态特征（新点5、历史点3）。
- frame 900的Mask为UNKNOWN时保留全部199个特征。
- frame 1000超出当前Mask范围后显示`mask=missing`，系统继续运行。
- 严重错误检查没有发现FATAL、NaN、Inf、断言、Provider或manifest错误。

结论：时间戳读取、三态策略、动态ID清理和Mask缺失回退均按设计工作，可以进入完整9580帧Mask生成。该结论只表示D0接入正确，不代表当前Mask算法的准确率已经通过验证。
