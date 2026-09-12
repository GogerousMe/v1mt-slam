#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KAIST 数据目录结构解析脚本
用法: python3 inspect_kaist.py <KAIST数据目录>

作用: 打印 目录树 / 关键 CSV 表头与样例 / data_stamp 的 topic 统计 / 图像格式，
      用于诊断 KAIST 数据目录是否匹配 RunKAISATData 期望的结构。
"""
import os
import sys
from collections import Counter


def print_header(msg):
    print("\n" + "=" * 70)
    print("  " + msg)
    print("=" * 70)


def head_csv(path, n_rows=2, max_chars=2000):
    print("\n----- " + path + " -----")
    if not os.path.isfile(path):
        print("  [缺失] 文件不存在")
        return
    try:
        sz = os.path.getsize(path)
        print("  大小: %.2f MB" % (sz / 1024.0 / 1024.0))
    except OSError:
        pass
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            total = 0
            for i, line in enumerate(f):
                total += 1
                if i <= n_rows:
                    cols = line.rstrip("\n").split(",")
                    print("  [列数=%d] " % len(cols) + line.rstrip("\n")[:max_chars])
            print("  总行数: " + str(total))
    except Exception as e:
        print("  读取失败:", e)


def count_topics(data_stamp_path):
    print("\n----- data_stamp 的 topic 统计 -----")
    if not os.path.isfile(data_stamp_path):
        print("  [缺失] 文件不存在")
        return
    cnt = Counter()
    try:
        with open(data_stamp_path, "r", encoding="utf-8", errors="replace") as f:
            next(f, None)  # 跳过表头
            for line in f:
                parts = line.strip().split(",")
                if len(parts) >= 2:
                    cnt[parts[1]] += 1
    except Exception as e:
        print("  读取失败:", e)
        return
    print("  topic -> 出现次数:")
    for k, v in sorted(cnt.items(), key=lambda x: -x[1]):
        print("    %r : %d" % (k, v))


def tree(root, max_depth=3, max_files=8):
    print("\n----- 目录树 (深度<=%d, 每目录最多列 %d 个文件) -----" % (max_depth, max_files))
    if not os.path.isdir(root):
        print("  [错误] 目录不存在: " + root)
        return
    root_abs = os.path.abspath(root)
    for dirpath, dirnames, filenames in os.walk(root):
        rel = os.path.relpath(dirpath, root)
        depth = 0 if rel == "." else rel.count(os.sep) + 1
        if depth > max_depth:
            dirnames[:] = []
            continue
        indent = "  " * depth
        base = os.path.basename(root_abs) if rel == "." else os.path.basename(dirpath)
        print(indent + base + "/")
        for fn in sorted(filenames)[:max_files]:
            fp = os.path.join(dirpath, fn)
            try:
                sz = os.path.getsize(fp)
            except OSError:
                sz = 0
            print(indent + "  " + fn + "  (%d KB)" % (sz // 1024))
        if len(filenames) > max_files:
            print(indent + "  ... 还有 %d 个文件" % (len(filenames) - max_files))
        if len(dirnames) > 20:
            dirnames[:] = dirnames[:20]


def inspect_image(img_dir):
    print("\n----- 图像目录 " + img_dir + " -----")
    if not os.path.isdir(img_dir):
        print("  [缺失] 目录不存在")
        return
    files = sorted([f for f in os.listdir(img_dir)
                    if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))])
    print("  图像总数: " + str(len(files)))
    if not files:
        return
    print("  样例文件名(前5):")
    for f in files[:5]:
        print("    " + f)
    sample = os.path.join(img_dir, files[0])
    try:
        import cv2
        img = cv2.imread(sample, cv2.IMREAD_UNCHANGED)
        if img is None:
            print("  cv2 无法读取: " + sample)
        else:
            print("  样例图像 shape=%s dtype=%s (ndim=%d)" % (img.shape, img.dtype, img.ndim))
            if img.ndim == 2:
                print("  -> 单通道(灰度/Bayer原始)，与代码里 COLOR_BayerRG2RGB 一致")
            elif img.ndim == 3:
                print("  -> 3 通道(已是 RGB/BGR)，代码里的 COLOR_BayerRG2RGB 会出错，需去掉 Bayer 转换")
    except ImportError:
        print("  (服务器未装 python cv2，跳过图像内容检查)")


def find_candidates(root, keywords):
    print("\n----- 递归搜索关键文件 (关键词: %s) -----" % ", ".join(keywords))
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        for fn in filenames:
            low = fn.lower()
            if any(k in low for k in keywords):
                found.append(os.path.join(dirpath, fn))
    if not found:
        print("  未找到")
        return
    for p in found[:60]:
        print("  " + p)
    if len(found) > 60:
        print("  ... 还有 %d 个" % (len(found) - 60))


def main():
    if len(sys.argv) < 2:
        print("用法: python3 inspect_kaist.py <KAIST数据目录>")
        sys.exit(1)
    root = sys.argv[1].rstrip("/")

    print("解析目录: " + os.path.abspath(root))
    tree(root)

    base = root
    expected = {
        "encoder.csv": os.path.join(base, "sensor_data", "encoder.csv"),
        "xsens_imu.csv": os.path.join(base, "sensor_data", "xsens_imu.csv"),
        "gps.csv": os.path.join(base, "sensor_data", "gps.csv"),
        "data_stamp.csv": os.path.join(base, "sensor_data", "data_stamp.csv"),
    }

    print_header("关键 CSV 检查 (期望位于 sensor_data/ 下)")
    for name, path in expected.items():
        head_csv(path)

    print_header("data_stamp topic 统计")
    count_topics(expected["data_stamp.csv"])

    print_header("图像格式检查")
    inspect_image(os.path.join(base, "image", "stereo_left"))

    # 若期望路径全缺，说明结构不同，递归找候选文件
    if not any(os.path.isfile(p) for p in expected.values()):
        print_header("期望的 CSV 都缺失，递归查找候选文件")
        find_candidates(root, ["encoder", "imu", "gps", "data_stamp", "stereo", "wheel"])

    print("\n完成。")


if __name__ == "__main__":
    main()
