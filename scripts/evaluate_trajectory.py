#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
评估 EKF 输出轨迹 vs KAIST 真值，计算 ATE（位置）与航向误差。

用法:
  python3 evaluate_trajectory.py <输出轨迹.txt> <global_pose.csv>

输出轨迹格式: timestamp x y z yaw          (yaw 单位: rad，第5列)
真值格式:     timestamp, R11,R12,R13, x, R21,R22,R23, y, R31,R32,R33, z

说明:
  - 两轨迹坐标系不同（EKF 起始原点，真值在 UTM），先做 2D Umeyama 对齐再算误差。
  - 航向误差 = wrap(对齐后的 EKF yaw - 真值 yaw)。
"""
import sys
import numpy as np


def load_ekf(path):
    """加载 EKF 输出: timestamp x y z yaw"""
    ts, pos, yaw = [], [], []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) < 4:
                continue
            try:
                ts.append(float(p[0]))
                pos.append([float(p[1]), float(p[2])])
                yaw.append(float(p[4]) if len(p) >= 5 else np.nan)
            except ValueError:
                continue
    return np.array(ts), np.array(pos), np.array(yaw)


def load_gt(path):
    """加载 global_pose.csv: 提取 (ts, x, y, yaw)"""
    ts, pos, yaw = [], [], []
    with open(path) as f:
        for line in f:
            p = line.strip().split(',')
            if len(p) < 13:
                continue
            try:
                ts.append(float(p[0]) / 1e9)  # 纳秒 -> 秒，与 EKF 输出对齐
                pos.append([float(p[4]), float(p[8])])
                R00, R10 = float(p[1]), float(p[6])
                yaw.append(np.arctan2(R10, R00))
            except ValueError:
                continue
    return np.array(ts), np.array(pos), np.array(yaw)


def align_timestamps(src_ts, src_data, ref_ts):
    """把 src 按 ref 时间戳最近邻对齐（假设时间戳单调递增，滑动窗口查找）"""
    out = np.empty((len(ref_ts),) + src_data.shape[1:])
    j = 0
    for i, t in enumerate(ref_ts):
        while j < len(src_ts) - 1 and abs(src_ts[j + 1] - t) <= abs(src_ts[j] - t):
            j += 1
        out[i] = src_data[j]
    return out


def umeyama_2d(P, Q):
    """对齐 P(估计) 到 Q(真值)，返回 R(2x2), t(2,)。仅旋转+平移。"""
    p_mean = P.mean(axis=0)
    q_mean = Q.mean(axis=0)
    Pc = P - p_mean
    Qc = Q - q_mean
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = q_mean - R @ p_mean
    return R, t


def wrap_angle(a):
    return np.arctan2(np.sin(a), np.cos(a))


def main():
    if len(sys.argv) < 3:
        print("用法: python3 evaluate_trajectory.py <输出轨迹.txt> <global_pose.csv>")
        sys.exit(1)

    est_ts, est_pos, est_yaw = load_ekf(sys.argv[1])
    gt_ts, gt_pos, gt_yaw = load_gt(sys.argv[2])
    print(f"估计轨迹 {len(est_ts)} 点 | 真值 {len(gt_ts)} 点")

    if len(est_ts) < 2 or len(gt_ts) < 2:
        print("轨迹点太少，无法评估。")
        sys.exit(1)

    # 过滤到时间交叠区间
    lo = max(est_ts[0], gt_ts[0])
    hi = min(est_ts[-1], gt_ts[-1])
    est_mask = (est_ts >= lo) & (est_ts <= hi)
    gt_mask = (gt_ts >= lo) & (gt_ts <= hi)
    est_ts, est_pos, est_yaw = est_ts[est_mask], est_pos[est_mask], est_yaw[est_mask]
    gt_ts, gt_pos, gt_yaw = gt_ts[gt_mask], gt_pos[gt_mask], gt_yaw[gt_mask]
    print(f"时间交叠后: 估计 {len(est_ts)} 点, 真值 {len(gt_ts)} 点")
    if len(est_ts) == 0 or len(gt_ts) == 0:
        print("\n[错误] 时间戳无交叠！估计轨迹与真值的时间范围不重合。")
        print("  估计轨迹时间戳是「秒」，global_pose 是「纳秒」，脚本已自动 ÷1e9。")
        print("  若仍无交叠，请确认跑的数据集与真值属于同一序列（如 urban31 配 urban31 真值）。")
        sys.exit(1)

    # 真值按估计时间戳对齐
    gt_pos_aligned = align_timestamps(gt_ts, gt_pos, est_ts)
    gt_yaw_aligned = align_timestamps(gt_ts, gt_yaw[:, None], est_ts)[:, 0]

    # Umeyama 对齐
    R, t = umeyama_2d(est_pos, gt_pos_aligned)
    est_pos_aligned = (R @ est_pos.T).T + t
    theta = np.arctan2(R[1, 0], R[0, 0])  # 对齐旋转角

    # ATE（位置）
    err_pos = est_pos_aligned - gt_pos_aligned
    ate = np.sqrt((err_pos ** 2).sum(axis=1))
    print("\n===== ATE（绝对轨迹误差，位置） =====")
    print(f"  RMSE : {np.sqrt((ate ** 2).mean()):.3f} m")
    print(f"  均值 : {ate.mean():.3f} m")
    print(f"  最大 : {ate.max():.3f} m")

    # 航向误差
    if not np.isnan(est_yaw).all():
        yaw_est_aligned = wrap_angle(est_yaw + theta)
        yaw_err = wrap_angle(yaw_est_aligned - gt_yaw_aligned)
        yaw_err_deg = np.degrees(yaw_err)
        print("\n===== 航向误差 =====")
        print(f"  RMSE : {np.sqrt((yaw_err_deg ** 2).mean()):.3f} deg")
        print(f"  均值 : {yaw_err_deg.mean():.3f} deg")
        print(f"  最大 : {np.abs(yaw_err_deg).max():.3f} deg")
    else:
        print("\n(输出轨迹未含 yaw 列，跳过航向误差)")

    # RPE（相对位姿误差，平移）
    if len(est_pos_aligned) > 2:
        d_est = np.diff(est_pos_aligned, axis=0)
        d_gt = np.diff(gt_pos_aligned, axis=0)
        rpe = np.sqrt(((d_est - d_gt) ** 2).sum(axis=1))
        print("\n===== RPE（相对位姿误差，平移） =====")
        print(f"  RMSE : {np.sqrt((rpe ** 2).mean()):.3f} m")
        print(f"  均值 : {rpe.mean():.3f} m")

    # 保存对齐后轨迹
    np.savetxt("aligned_est.txt", np.column_stack([est_ts, est_pos_aligned]), fmt="%.6f")
    np.savetxt("aligned_gt.txt", np.column_stack([est_ts, gt_pos_aligned]), fmt="%.6f")
    print("\n已保存 aligned_est.txt / aligned_gt.txt（时间戳, x, y）")


if __name__ == "__main__":
    main()
