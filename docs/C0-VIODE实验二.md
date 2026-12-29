# 实验二 · VIODE 自动标签与候选点验证

KAIST [400 帧记录](../output/v1mt_submission/e2_review_130201/README.md)保留为真实轮速、IMU、视觉前端接入证据。VIODE 用于仿真独立运动验证，不改主项目，不用模拟轮速冒充实测。方法记为 C0 的真值位姿辅助诊断变体，不能并入 KAIST B0/C0 轨迹表。原试标暂缓。

## 来源与输入

数据来自 Minoda 等 [VIODE 论文](https://arxiv.org/abs/2102.05965)和 [Zenodo 4568610](https://zenodo.org/records/4568610)，使用请引用 DOI 10.1109/LRA.2021.3058073 和 10.5281/zenodo.4568610。包内调色板数据、车辆范围及相机标定取自作者[分割映射](https://github.com/kminoda/VIODE/tree/master/segmentation)与[标定](https://github.com/kminoda/VIODE/tree/master/calibration_files)，无需另下。保留作者署名及数据来源。

| 用途 | 文件 | 体积 | 官方 MD5 |
|---|---|---|---|
| 开发 | [parking_lot.zip](https://zenodo.org/records/4568610/files/parking_lot.zip?download=1) | 3.3 GB | 62d9e4d08d8e81067734d8eded6d3830 |
| 参数冻结后验证 | [city_day.zip](https://zenodo.org/records/4568610/files/city_day.zip?download=1) | 5.9 GB | 42bdd18de6b349af5f3932a309c0afe9 |
| 夜间验证 | [city_night.zip](https://zenodo.org/records/4568610/files/city_night.zip?download=1) | 3.6 GB | 176b2e597467404ccc7e08b6dcbe5713 |

## lxm2 操作

2026-12-29 更新。旧包在 archive.open 时报不支持 ZIP 压缩算法。已经下载停车场 ZIP 的用户跳过下载。新版打印压缩方法编号，Python 无法解压时先尝试读取与 ZIP 同目录的 parking_lot/0_none.bag、parking_lot/3_high.bag 等同名成员，否则调用 7-Zip 临时解压一条序列，核对大小、CRC 和 ROS1 文件头。保留原 ZIP 以验证来源。项目盘需容纳一个完整解压成员及额外运行空间。

检查 7-Zip，找不到时安装 Ubuntu 软件包。

~~~bash
command -v 7zz || command -v 7z || command -v 7za || sudo apt-get install --no-install-recommends p7zip-full
~~~

将 [c0_viode_v2.pyz](../output/v1mt_submission/c0_viode_v2.pyz) 上传至 /data/workspace/WYQ/visual-wheel-imu-PJ/。保留原来的隐藏加载器、网络和 CUDA 11.4。以下按同一终端执行。

进入项目，创建存放 ZIP 的目录并检查空间。

~~~bash
cd /data/workspace/WYQ/visual-wheel-imu-PJ && mkdir -p /data/workspace/WYQ/datasets/VIODE && df -h . && nvidia-smi
~~~

只下载停车场原始 ZIP，支持续传。若服务器网络不通，在电脑上下载，上传到 /data/workspace/WYQ/datasets/VIODE/，不要解压或改名。避免在不同版本间续传。

~~~bash
curl -fL --retry 4 -C - -o /data/workspace/WYQ/datasets/VIODE/parking_lot.zip 'https://zenodo.org/records/4568610/files/parking_lot.zip?download=1'
~~~

检查 Python。只用已部署的 NumPy、OpenCV 和可选的 LZ4，不需要 ROS 或 roscore。

~~~bash
python3 -c 'import numpy,cv2; print(numpy.__version__,cv2.__version__)' && sha256sum c0_viode_v2.pyz
~~~

若 bag 使用 LZ4 且提示找不到 lz4，安装 Ubuntu 的模块，使用系统 Python 运行。

~~~bash
sudo apt-get install --no-install-recommends python3-lz4
~~~

可选的无 GPU 输入检查，对两个等级各读取最多 100 帧，检查颜色、时戳与位姿，生成独立回传包。不要将其作为评分结果。

~~~bash
python3 c0_viode_v2.pyz --data /data/workspace/WYQ/datasets/VIODE --scene parking_lot --levels 0 3 --frames 100 --inspect
~~~

首轮正式试跑。会自动检查 ZIP 的 MD5、水平方向与垂直方向标定、图像配对、MT 二进制和权重。即使不执行上一条也可以直接执行这条。

~~~bash
cd /data/workspace/WYQ/visual-wheel-imu-PJ && set -o pipefail && python3 c0_viode_v2.pyz --data /data/workspace/WYQ/datasets/VIODE --scene parking_lot --levels 0 3 --frames 400 2>&1 | tee "viode-$(date +%Y%m%d_%H%M%S).log"
~~~

终端显示 RETURN 路径和 DONE 后下载该 return.zip，放在本地 output/v1mt_submission/viode-pilot/。错误时若只有 RETURN 没有 DONE，将错误包和终端日志一起保留。文件校验失败时不会生成回传包。服务器的 experiments/runs 独立保存 GT、预测、原始放电和响应。返回 ZIP 只包含部分图片与轻量记录。脚本不覆盖已有 run。

试跑通过后再执行停车场四档全段，0 帧参数表示读到结尾。开发片段不另计样本。

~~~bash
python3 c0_viode_v2.pyz --data /data/workspace/WYQ/datasets/VIODE --scene parking_lot --levels 0 1 2 3 --frames 0
~~~

在相同目录准备两个城市 ZIP。首次下载前确认存储空间足够。

~~~bash
for scene in city_day city_night; do curl -fL --retry 4 -C - -o "/data/workspace/WYQ/datasets/VIODE/${scene}.zip" "https://zenodo.org/records/4568610/files/${scene}.zip?download=1" || break; done
~~~

所有参数冻结后执行昼夜验证。按场景分别回传到不同目录。

~~~bash
for scene in city_day city_night; do python3 c0_viode_v2.pyz --data /data/workspace/WYQ/datasets/VIODE --scene "$scene" --levels 0 1 2 3 --frames 0 || break; done
~~~

## 验收口径

- cam0 为 752×480，20 Hz。分割与 RGB 按消息头配对，允许 1 ms，真值位姿最近邻允许 6 ms。按原图分割颜色精确查表，停车场动态 ID 246–251，城市 241–251，静止车保留在负类。未映射色忽略并报占比。检查 topics.json 的编码、颜色分布与 preview，灰度图、真值与预测的 0、120、240 为显示值。遇到大面积未映射、通道不一致、无动态组出现动态 ID 时先排错。高动态前缀若无正样本应扩大时窗，禁止当成零召回。
- 原图灰度缩放到 80×51，上方填 14 行。运行包内仅将 KAIST 严格等比例检查替换为 VIODE 尺寸检查，按实际横纵缩放映射内参。沿用 C0 的 50 ms 窗、10 帧预热、强度 1、置信度 0.6、方向残差 0.5、平移 0.01 m、极点半径 1.5 格、时间偏移 0。内部复用的 mt/kaist 是历史脚本固定文件名，实际输入见 frames.csv。
- 假定 /odometry 为机体相对世界位姿，使用官方 body_T_cam0 将相邻机体位移转到前帧相机系。VIODE 有三轴转动，将原车载偏航门控扩展为完整相对旋转角门控 0.005 rad，motion.csv 中 delta_yaw_rad 是旧接口字段。未做三维旋转光流补偿。检查 eligible 和 rotation_gate，若静态背景预测方向不合理，先验证四元数与坐标系。该结果是诊断性参考，不保证为理论上限。
- 对照为原分辨率 Farnebäck 反向光流取负，最小位移 0.5 px，使用相同背景、转角和平移门控、方向阈值。它与低分辨率 MT 的空间尺度和置信度不同，需分列覆盖率。两种方法都在当前灰度图提取的同一批 Shi–Tomasi 角点上评分，每帧最多 200 点。这里没有车载跟踪历史、实际删点或 EKF。
- 只在前 10 帧之后统计，包含被门控的 UNKNOWN，真值动态且 UNKNOWN 计漏检。metrics.json 含 mt_pixel、flow_pixel、mt_corner、flow_corner 的混淆计数、Precision、Recall、F1、IoU、静态误检率与覆盖率。无动态组重点报误检和覆盖率，分母为零用 null。结果禁止与真实轨迹改善直接等同。
- 本地只完成 Python 语法、打包、合成 ROS1 压缩消息及评分链路测试，图像和光流调用用测试替身。实际 ZIP、OpenCV、GPU 及真值坐标约定需用首轮结果验证。源码见 [主程序](../scripts/c0_viode/run.py)、[读包器](../scripts/c0_viode/bag.py)、[打包器](../scripts/c0_viode/package.py)。
