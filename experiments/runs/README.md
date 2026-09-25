# 新实验运行目录

从2026-09-25起，每次完整实验在本目录下建立独立run：

```text
YYYYMMDD_HHMM__dataset-sequence__method-id__variant__rNN/
```

创建时复制：

- `../templates/manifest.template.yaml` → `manifest.yaml`
- `../templates/README.template.md` → `README.md`

同一次实验的MT响应、Mask、SLAM轨迹、诊断和评测必须由同一run引用。普通MT保存原始响应TXT，OMS保存原始DAT，Mask保存原文件和`mask_manifest.csv`；可视化按需重新生成。大型文件可以放在`experiments/shared/`或服务器实验存储中，但必须保存路径和SHA-256。不得覆盖已有run，也不得只保存对齐轨迹或最终截图。

完整要求见 [../../docs/实验管理规范.md](../../docs/实验管理规范.md)。
