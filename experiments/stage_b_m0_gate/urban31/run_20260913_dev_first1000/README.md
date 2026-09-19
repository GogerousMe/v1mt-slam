# urban31前1000帧M0工程验证记录

## 实验身份

- 阶段：B/M0离线闸门，工程开发片段。
- 数据：KAIST `urban31-gangnam`。
- 范围：准备后 `frame_index=0..999`，共1000帧。
- 用途：验证数据链路和初始方向残差，不作为正式M0通过证据。

## 输入与同步

- urban31共有10151个stereo事件。
- 成功读取并准备9580帧，缺失或损坏571帧。
- 图像由1280×560等比例缩放为80×35，上22、下23像素padding成80×80。
- 轮速和IMU按相邻真实相机时间戳积分，而不是使用V1–MT的50 ms统计窗口代替真实时间。
- 完整序列相机运动区间9579个，其中9544个有效、35个无效。
- 前1000帧中994个相机运动区间有效。

## V1–MT响应

- 响应行数：9580，与准备图像数一致。
- 每行数值：51200，即8×80×80。
- 前1000帧平均有效ROI放电数：11211.933。
- 平均活跃像素比例：0.212972。
- 平均活跃像素方向置信度：0.802845。
- 前几帧存在启动瞬态，残差阶段排除前10帧。

## 当前残差配置

```text
min_strength=1
min_confidence=0.6
max_abs_yaw_rad=0.005
dynamic_threshold=0.5
mask_residual=direction
motion_frame_offset=0
foe_radius_px=1.5
min_translation_m=0.01
```

方向残差为 `1-cos(theta_mt-theta_background)`；阈值0.5约对应60度方向差。

## 当前输出统计

- 正常分析帧：806。
- 预热帧：10。
- 自运动无效帧：4（另有最开始无相机运动的帧被预热覆盖）。
- 小转角门控排除：4帧。
- 平移不足或几何无效：176帧。
- 参与分类像素：473037。
- STATIC像素：321118。
- DYNAMIC候选像素：151919。
- UNKNOWN像素：2326963。
- 全部有效ROI中：STATIC 11.47%，DYNAMIC候选5.43%，UNKNOWN 83.11%。
- 已分类像素中动态候选比例：32.12%。
- 加权平均方向残差：0.4443。
- 各帧方向残差中位数的中位数：0.2237。

## 定性观察

- 300、405～410、700帧附近的部分车辆区域出现集中高残差。
- 天空/建筑边缘、树木、道路标线等静态区域也存在误报。
- Mask呈运动边缘状且较碎，同一目标内部可能同时出现STATIC与DYNAMIC。
- 900～999帧车辆基本停止，当前FOE模型无法判断，主要输出UNKNOWN。

## 阶段结论

完整的“V1–MT响应+轮速/IMU相机自运动+背景方向+残差+三态Mask”离线链路已经跑通，并出现值得继续验证的车辆高残差信号。但由于没有像素真值、时间延迟未标定、旋转补偿未闭环且误报明显，本实验不能证明Mask准确，M0闸门尚未正式通过。

## 结果位置

服务器主目录：

```text
experiments/stage_b_m0_gate/urban31/
├── frame_manifest.csv
├── odom_delta.csv
├── camera_motion.csv
└── clips/
    ├── dev_first1000/
    ├── dev_first1000_background/
    ├── dev_first1000_residual/
    └── dev_first1000_mask_overlay/
```

本地检查副本位于 `temp/clips/`；汇报视频位于 `scripts/M0_dev_first1000_mask_overlay_panel.mp4`。
