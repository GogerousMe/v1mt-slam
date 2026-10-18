#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""评估neuroSLAM轨迹与KAIST global_pose真值。

兼容原命令：
  python3 scripts/evaluate_trajectory.py result/trajectory.txt DATASET/global_pose.csv

在原有ATE、航向误差和相邻样本RPE之外，新增：
  - 带最大时间差检查的真值插值；
  - 固定时间间隔的SE(2) RPE；
  - 固定真值路程的SE(2) RPE；
  - 相对航向误差；
  - JSON、逐点绝对误差CSV、逐对RPE CSV和分段CSV。
"""

import argparse
import csv
import json
import os
import sys

import numpy as np


def load_ekf(path):
    """加载EKF输出：timestamp x y z [yaw_rad]。"""
    ts, pos, yaw = [], [], []
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            fields = line.split()
            if len(fields) < 4:
                continue
            try:
                ts.append(float(fields[0]))
                pos.append([float(fields[1]), float(fields[2])])
                yaw.append(float(fields[4]) if len(fields) >= 5 else np.nan)
            except ValueError:
                continue
    return _sort_and_deduplicate(np.asarray(ts), np.asarray(pos), np.asarray(yaw))


def load_gt(path):
    """加载KAIST global_pose.csv，返回秒、二维位置和航向。"""
    ts, pos, yaw = [], [], []
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            fields = line.strip().split(",")
            if len(fields) < 13:
                continue
            try:
                ts.append(float(fields[0]) / 1e9)
                pos.append([float(fields[4]), float(fields[8])])
                # KAIST stores the 3x4 pose row-major after the timestamp:
                # R11,R12,R13,tx,R21,R22,R23,ty,R31,R32,R33,tz.
                # Planar yaw is atan2(R21, R11), i.e. fields[5] and fields[1].
                yaw.append(np.arctan2(float(fields[5]), float(fields[1])))
            except ValueError:
                continue
    return _sort_and_deduplicate(np.asarray(ts), np.asarray(pos), np.asarray(yaw))


def _sort_and_deduplicate(ts, pos, yaw):
    if ts.size == 0:
        return ts.astype(float), np.empty((0, 2), dtype=float), yaw.astype(float)
    order = np.argsort(ts, kind="mergesort")
    ts, pos, yaw = ts[order], pos[order], yaw[order]
    keep = np.ones(ts.size, dtype=bool)
    keep[1:] = np.diff(ts) > 0.0
    return ts[keep], pos[keep], yaw[keep]


def wrap_angle(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def parse_float_list(value, name):
    values = []
    for field in value.split(","):
        field = field.strip()
        if not field:
            continue
        try:
            number = float(field)
        except ValueError:
            raise argparse.ArgumentTypeError("{}包含非法数字：{}".format(name, field))
        if number <= 0.0:
            raise argparse.ArgumentTypeError("{}必须全部大于0".format(name))
        values.append(number)
    if not values:
        raise argparse.ArgumentTypeError("{}不能为空".format(name))
    return values


def nearest_time_distance(src_ts, query_ts):
    """返回每个查询时间到src_ts最近样本的绝对时间差。"""
    right = np.searchsorted(src_ts, query_ts, side="left")
    right = np.clip(right, 0, len(src_ts) - 1)
    left = np.clip(right - 1, 0, len(src_ts) - 1)
    right_diff = np.abs(src_ts[right] - query_ts)
    left_diff = np.abs(src_ts[left] - query_ts)
    return np.minimum(left_diff, right_diff)


def interpolate_ground_truth(gt_ts, gt_pos, gt_yaw, query_ts, max_time_diff_s):
    """将真值插值到估计时间；过远或越界查询被标为无效。"""
    valid = (query_ts >= gt_ts[0]) & (query_ts <= gt_ts[-1])
    valid &= nearest_time_distance(gt_ts, query_ts) <= max_time_diff_s

    pos = np.empty((query_ts.size, 2), dtype=float)
    pos[:, 0] = np.interp(query_ts, gt_ts, gt_pos[:, 0])
    pos[:, 1] = np.interp(query_ts, gt_ts, gt_pos[:, 1])
    yaw_unwrapped = np.unwrap(gt_yaw)
    yaw = wrap_angle(np.interp(query_ts, gt_ts, yaw_unwrapped))
    return pos, yaw, valid


def umeyama_2d(source, target):
    """估计source到target的二维刚体变换，不估计尺度。"""
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    covariance = (source - source_mean).T.dot(target - target_mean)
    u_mat, _, vt_mat = np.linalg.svd(covariance)
    rotation = vt_mat.T.dot(u_mat.T)
    if np.linalg.det(rotation) < 0:
        vt_mat[-1, :] *= -1
        rotation = vt_mat.T.dot(u_mat.T)
    translation = target_mean - rotation.dot(source_mean)
    return rotation, translation


def metric_summary(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"count": 0, "rmse": None, "mean": None, "median": None, "max": None}
    return {
        "count": int(values.size),
        "rmse": float(np.sqrt(np.mean(values * values))),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "max": float(np.max(np.abs(values))),
    }


def time_pairs(timestamps, delta_s, tolerance_s):
    pairs = []
    for start in range(len(timestamps) - 1):
        target = timestamps[start] + delta_s
        right = int(np.searchsorted(timestamps, target, side="left"))
        candidates = []
        if right < len(timestamps):
            candidates.append(right)
        if right - 1 > start:
            candidates.append(right - 1)
        if not candidates:
            continue
        end = min(candidates, key=lambda index: abs(timestamps[index] - target))
        if end > start and abs((timestamps[end] - timestamps[start]) - delta_s) <= tolerance_s:
            pairs.append((start, end))
    return pairs


def distance_pairs(gt_pos, delta_m):
    increments = np.linalg.norm(np.diff(gt_pos, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(increments)))
    pairs = []
    for start in range(len(gt_pos) - 1):
        end = int(np.searchsorted(cumulative, cumulative[start] + delta_m, side="left"))
        if end < len(gt_pos) and end > start:
            pairs.append((start, end))
    return pairs, cumulative


def relative_pose_errors(est_pos, est_yaw, gt_pos, gt_yaw, pairs, timestamps,
                         pair_mode, requested_delta, cumulative_gt=None):
    translation_errors = []
    yaw_errors_deg = []
    rows = []
    for start, end in pairs:
        if not (np.isfinite(est_yaw[start]) and np.isfinite(est_yaw[end]) and
                np.isfinite(gt_yaw[start]) and np.isfinite(gt_yaw[end])):
            continue

        est_delta_world = est_pos[end] - est_pos[start]
        gt_delta_world = gt_pos[end] - gt_pos[start]
        est_c, est_s = np.cos(est_yaw[start]), np.sin(est_yaw[start])
        gt_c, gt_s = np.cos(gt_yaw[start]), np.sin(gt_yaw[start])
        est_delta_local = np.array([
            est_c * est_delta_world[0] + est_s * est_delta_world[1],
            -est_s * est_delta_world[0] + est_c * est_delta_world[1],
        ])
        gt_delta_local = np.array([
            gt_c * gt_delta_world[0] + gt_s * gt_delta_world[1],
            -gt_s * gt_delta_world[0] + gt_c * gt_delta_world[1],
        ])
        translation_error = float(np.linalg.norm(est_delta_local - gt_delta_local))
        est_delta_yaw = wrap_angle(est_yaw[end] - est_yaw[start])
        gt_delta_yaw = wrap_angle(gt_yaw[end] - gt_yaw[start])
        yaw_error_deg = float(np.degrees(wrap_angle(est_delta_yaw - gt_delta_yaw)))
        gt_distance = float(np.linalg.norm(gt_delta_world))
        if cumulative_gt is not None:
            gt_distance = float(cumulative_gt[end] - cumulative_gt[start])

        translation_errors.append(translation_error)
        yaw_errors_deg.append(yaw_error_deg)
        rows.append({
            "mode": pair_mode,
            "requested_delta": requested_delta,
            "start_index": start,
            "end_index": end,
            "start_timestamp": float(timestamps[start]),
            "end_timestamp": float(timestamps[end]),
            "actual_dt_s": float(timestamps[end] - timestamps[start]),
            "gt_distance_m": gt_distance,
            "translation_error_m": translation_error,
            "yaw_error_deg": yaw_error_deg,
        })
    return metric_summary(translation_errors), metric_summary(yaw_errors_deg), rows


def segment_rows(timestamps, ate, yaw_error_deg, legacy_rpe, segment_size):
    rows = []
    for start in range(0, len(timestamps), segment_size):
        end = min(start + segment_size, len(timestamps))
        ate_stats = metric_summary(ate[start:end])
        yaw_stats = metric_summary(yaw_error_deg[start:end])
        legacy_end = min(max(end - 1, start), len(legacy_rpe))
        legacy_stats = metric_summary(legacy_rpe[start:legacy_end])
        rows.append({
            "start_index": start,
            "end_index_inclusive": end - 1,
            "start_timestamp": float(timestamps[start]),
            "end_timestamp": float(timestamps[end - 1]),
            "sample_count": end - start,
            "ate_rmse_m": ate_stats["rmse"],
            "ate_mean_m": ate_stats["mean"],
            "yaw_rmse_deg": yaw_stats["rmse"],
            "yaw_mean_deg": yaw_stats["mean"],
            "adjacent_rpe_rmse_m": legacy_stats["rmse"],
        })
    return rows


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_summary(label, stats, unit):
    print(label)
    if stats["count"] == 0:
        print("  无有效配对")
        return
    print("  配对 : {}".format(stats["count"]))
    print("  RMSE : {:.3f} {}".format(stats["rmse"], unit))
    print("  均值 : {:.3f} {}".format(stats["mean"], unit))
    print("  最大 : {:.3f} {}".format(stats["max"], unit))


def build_parser():
    parser = argparse.ArgumentParser(description="评估neuroSLAM轨迹与KAIST真值")
    parser.add_argument("estimated_trajectory")
    parser.add_argument("global_pose")
    parser.add_argument("--output-dir", default=".", help="结果目录，默认当前目录")
    parser.add_argument("--max-time-diff", type=float, default=0.05,
                        help="估计时间到最近真值样本的最大差值，单位秒，默认0.05")
    parser.add_argument("--time-deltas", default="1,5,10",
                        help="固定时间RPE间隔，逗号分隔，单位秒")
    parser.add_argument("--distance-deltas", default="10,50,100",
                        help="固定路程RPE间隔，逗号分隔，单位米")
    parser.add_argument("--pair-time-tolerance", type=float, default=0.2,
                        help="固定时间RPE配对容差，单位秒，默认0.2")
    parser.add_argument("--segment-size", type=int, default=1000,
                        help="分段统计的估计轨迹点数，默认1000；设0关闭")
    parser.add_argument("--no-pair-csv", action="store_true",
                        help="不保存逐对RPE CSV")
    return parser


def main():
    args = build_parser().parse_args()
    if args.max_time_diff <= 0.0 or args.pair_time_tolerance < 0.0:
        print("[错误] 时间容差必须为正数。")
        return 2
    if args.segment_size < 0:
        print("[错误] --segment-size不能为负数。")
        return 2
    try:
        time_deltas = parse_float_list(args.time_deltas, "--time-deltas")
        distance_deltas = parse_float_list(args.distance_deltas, "--distance-deltas")
    except argparse.ArgumentTypeError as error:
        print("[错误] {}".format(error))
        return 2

    est_ts, est_pos, est_yaw = load_ekf(args.estimated_trajectory)
    gt_ts, gt_pos, gt_yaw = load_gt(args.global_pose)
    loaded_estimate_samples = int(len(est_ts))
    trajectory_indices = np.arange(len(est_ts), dtype=int)
    print("估计轨迹 {} 点 | 真值 {} 点".format(len(est_ts), len(gt_ts)))
    if len(est_ts) < 2 or len(gt_ts) < 2:
        print("[错误] 轨迹点太少，无法评估。")
        return 1

    overlap = (est_ts >= gt_ts[0]) & (est_ts <= gt_ts[-1])
    outside_ground_truth_range = int(np.count_nonzero(~overlap))
    est_ts, est_pos, est_yaw = est_ts[overlap], est_pos[overlap], est_yaw[overlap]
    trajectory_indices = trajectory_indices[overlap]
    temporal_overlap_samples = int(len(est_ts))
    if len(est_ts) == 0:
        print("\n[错误] 时间戳无交叠！请确认估计轨迹和真值属于同一序列。")
        return 1

    nearest_gt_time_diff = nearest_time_distance(gt_ts, est_ts)
    nearest_gt_time_diff_stats = metric_summary(nearest_gt_time_diff)
    gt_pos_at_est, gt_yaw_at_est, time_valid = interpolate_ground_truth(
        gt_ts, gt_pos, gt_yaw, est_ts, args.max_time_diff)
    rejected = int(np.count_nonzero(~time_valid))
    est_ts, est_pos, est_yaw = est_ts[time_valid], est_pos[time_valid], est_yaw[time_valid]
    trajectory_indices = trajectory_indices[time_valid]
    gt_pos_at_est, gt_yaw_at_est = gt_pos_at_est[time_valid], gt_yaw_at_est[time_valid]
    print("时间交叠且通过{:.3f}s容差：估计 {} 点，拒绝 {} 点".format(
        args.max_time_diff, len(est_ts), rejected))
    if len(est_ts) < 2:
        print("[错误] 时间匹配后的轨迹点太少。")
        return 1

    rotation, translation = umeyama_2d(est_pos, gt_pos_at_est)
    est_pos_aligned = rotation.dot(est_pos.T).T + translation
    alignment_yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    est_yaw_aligned = wrap_angle(est_yaw + alignment_yaw)

    position_error = np.linalg.norm(est_pos_aligned - gt_pos_at_est, axis=1)
    ate_stats = metric_summary(position_error)
    print("\n===== ATE（整段SE(2)对齐后的位置误差） =====")
    print("  RMSE : {:.3f} m".format(ate_stats["rmse"]))
    print("  均值 : {:.3f} m".format(ate_stats["mean"]))
    print("  最大 : {:.3f} m".format(ate_stats["max"]))

    valid_yaw = np.isfinite(est_yaw_aligned)
    yaw_error_deg = np.full(len(est_ts), np.nan, dtype=float)
    if np.any(valid_yaw):
        yaw_error_deg[valid_yaw] = np.degrees(wrap_angle(
            est_yaw_aligned[valid_yaw] - gt_yaw_at_est[valid_yaw]))
        yaw_stats = metric_summary(yaw_error_deg)
        print("\n===== 航向误差（整段对齐后） =====")
        print("  RMSE : {:.3f} deg".format(yaw_stats["rmse"]))
        print("  均值 : {:.3f} deg".format(yaw_stats["mean"]))
        print("  最大 : {:.3f} deg".format(yaw_stats["max"]))
    else:
        yaw_stats = metric_summary([])
        print("\n(输出轨迹未含yaw列，跳过航向与SE(2) RPE。)")

    legacy_delta_est = np.diff(est_pos_aligned, axis=0)
    legacy_delta_gt = np.diff(gt_pos_at_est, axis=0)
    legacy_rpe = np.linalg.norm(legacy_delta_est - legacy_delta_gt, axis=1)
    legacy_stats = metric_summary(legacy_rpe)
    print("\n===== 旧版相邻样本RPE（仅用于历史对照） =====")
    print("  RMSE : {:.3f} m".format(legacy_stats["rmse"]))
    print("  均值 : {:.3f} m".format(legacy_stats["mean"]))

    rpe_results = {"time": {}, "distance": {}}
    all_pair_rows = []
    for delta_s in time_deltas:
        pairs = time_pairs(est_ts, delta_s, args.pair_time_tolerance)
        trans_stats, rel_yaw_stats, rows = relative_pose_errors(
            est_pos_aligned, est_yaw_aligned, gt_pos_at_est, gt_yaw_at_est,
            pairs, est_ts, "time_s", delta_s)
        key = "{:g}s".format(delta_s)
        rpe_results["time"][key] = {
            "translation_m": trans_stats,
            "yaw_deg": rel_yaw_stats,
        }
        all_pair_rows.extend(rows)
        print("\n===== SE(2) RPE：固定时间 {} =====".format(key))
        print_summary("平移误差", trans_stats, "m")
        print_summary("相对航向误差", rel_yaw_stats, "deg")

    for delta_m in distance_deltas:
        pairs, cumulative_gt = distance_pairs(gt_pos_at_est, delta_m)
        trans_stats, rel_yaw_stats, rows = relative_pose_errors(
            est_pos_aligned, est_yaw_aligned, gt_pos_at_est, gt_yaw_at_est,
            pairs, est_ts, "distance_m", delta_m, cumulative_gt)
        key = "{:g}m".format(delta_m)
        rpe_results["distance"][key] = {
            "translation_m": trans_stats,
            "yaw_deg": rel_yaw_stats,
        }
        all_pair_rows.extend(rows)
        print("\n===== SE(2) RPE：固定真值路程 {} =====".format(key))
        print_summary("平移误差", trans_stats, "m")
        print_summary("相对航向误差", rel_yaw_stats, "deg")

    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    aligned_est_path = os.path.join(output_dir, "aligned_est.txt")
    aligned_gt_path = os.path.join(output_dir, "aligned_gt.txt")
    absolute_errors_path = os.path.join(output_dir, "absolute_errors.csv")
    np.savetxt(aligned_est_path, np.column_stack([est_ts, est_pos_aligned]), fmt="%.9f")
    np.savetxt(aligned_gt_path, np.column_stack([est_ts, gt_pos_at_est]), fmt="%.9f")
    absolute_rows = []
    for index in range(len(est_ts)):
        yaw_valid = bool(np.isfinite(yaw_error_deg[index]))
        absolute_rows.append({
            "sample_index": index,
            "trajectory_index": int(trajectory_indices[index]),
            "timestamp": float(est_ts[index]),
            "est_x_aligned": float(est_pos_aligned[index, 0]),
            "est_y_aligned": float(est_pos_aligned[index, 1]),
            "gt_x": float(gt_pos_at_est[index, 0]),
            "gt_y": float(gt_pos_at_est[index, 1]),
            "position_error_m": float(position_error[index]),
            "est_yaw_aligned_deg": (
                float(np.degrees(est_yaw_aligned[index])) if yaw_valid else ""
            ),
            "gt_yaw_deg": float(np.degrees(gt_yaw_at_est[index])) if yaw_valid else "",
            "yaw_error_deg": float(yaw_error_deg[index]) if yaw_valid else "",
            "adjacent_rpe_m": "" if index == 0 else float(legacy_rpe[index - 1]),
        })
    write_csv(absolute_errors_path, absolute_rows, [
        "sample_index", "trajectory_index", "timestamp",
        "est_x_aligned", "est_y_aligned", "gt_x", "gt_y",
        "position_error_m", "est_yaw_aligned_deg", "gt_yaw_deg",
        "yaw_error_deg", "adjacent_rpe_m",
    ])

    segment_data = []
    if args.segment_size > 0:
        segment_data = segment_rows(est_ts, position_error, yaw_error_deg,
                                    legacy_rpe, args.segment_size)
        segment_path = os.path.join(output_dir, "segment_metrics.csv")
        write_csv(segment_path, segment_data, [
            "start_index", "end_index_inclusive", "start_timestamp", "end_timestamp",
            "sample_count", "ate_rmse_m", "ate_mean_m", "yaw_rmse_deg",
            "yaw_mean_deg", "adjacent_rpe_rmse_m",
        ])

    if not args.no_pair_csv:
        pair_path = os.path.join(output_dir, "rpe_pairs.csv")
        write_csv(pair_path, all_pair_rows, [
            "mode", "requested_delta", "start_index", "end_index",
            "start_timestamp", "end_timestamp", "actual_dt_s", "gt_distance_m",
            "translation_error_m", "yaw_error_deg",
        ])

    metrics = {
        "schema": "trajectory_evaluation_v2",
        "estimated_trajectory": os.path.abspath(args.estimated_trajectory),
        "ground_truth": os.path.abspath(args.global_pose),
        "loaded_estimate_samples": loaded_estimate_samples,
        "temporal_overlap_samples": temporal_overlap_samples,
        "outside_ground_truth_time_range": outside_ground_truth_range,
        "matched_samples": int(len(est_ts)),
        "rejected_by_time_tolerance": rejected,
        "max_time_diff_s": args.max_time_diff,
        "nearest_ground_truth_time_diff_s_before_filter": nearest_gt_time_diff_stats,
        "alignment": {
            "type": "SE2_no_scale",
            "yaw_rad": float(alignment_yaw),
            "translation_xy_m": [float(translation[0]), float(translation[1])],
        },
        "ate_position_m": ate_stats,
        "absolute_yaw_deg": yaw_stats,
        "legacy_adjacent_rpe_translation_m": legacy_stats,
        "se2_rpe": rpe_results,
        "segment_size_samples": args.segment_size,
        "segments": segment_data,
    }
    metrics_path = os.path.join(output_dir, "evaluation_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as stream:
        json.dump(metrics, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")

    print("\n已保存：")
    print("  {}".format(aligned_est_path))
    print("  {}".format(aligned_gt_path))
    print("  {}".format(absolute_errors_path))
    print("  {}".format(metrics_path))
    if args.segment_size > 0:
        print("  {}".format(os.path.join(output_dir, "segment_metrics.csv")))
    if not args.no_pair_csv:
        print("  {}".format(os.path.join(output_dir, "rpe_pairs.csv")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
