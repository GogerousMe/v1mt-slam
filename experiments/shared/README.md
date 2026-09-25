# 共享大型实验产物

本目录用于登记被多个run复用的MT响应和Mask原文件。

轻量保存原则：

- 普通V1–MT保存响应TXT；
- OMS/CARLsim保存原始DAT；
- Mask保存原文件目录和`mask_manifest.csv`；
- 可视化和逐帧统计需要时由脚本重新生成；
- 大型文件不提交Git，但必须有`artifact.yaml`记录路径、来源、shape/layout、时间窗口、参数、大小和SHA-256。

建议目录：

```text
shared/<dataset-sequence>/
├── mt/<response_id>/artifact.yaml
└── masks/<mask_id>/artifact.yaml
```

`response_id`和`mask_id`一经被正式run引用就不可覆盖；新结果必须使用新ID。
