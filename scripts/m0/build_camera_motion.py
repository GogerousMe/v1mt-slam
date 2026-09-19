#!/usr/bin/env python3
"""Convert wheel/IMU frame deltas into vehicle and camera relative poses."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

from m0_common import ensure_output_files_available, read_opencv_matrix


def identity4() -> list[list[float]]:
    return [[1.0 if row == col else 0.0 for col in range(4)] for row in range(4)]


def matmul4(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    return [
        [sum(a[row][k] * b[k][col] for k in range(4)) for col in range(4)]
        for row in range(4)
    ]


def inverse_rigid(transform: list[list[float]]) -> list[list[float]]:
    output = identity4()
    for row in range(3):
        for col in range(3):
            output[row][col] = transform[col][row]
    translation = [transform[row][3] for row in range(3)]
    for row in range(3):
        output[row][3] = -sum(output[row][col] * translation[col] for col in range(3))
    return output


def make_rigid(rotation: list[list[float]], translation: list[float]) -> list[list[float]]:
    output = identity4()
    for row in range(3):
        for col in range(3):
            output[row][col] = rotation[row][col]
        output[row][3] = translation[row]
    return output


def orthonormalize_rotation(rotation: list[list[float]]) -> list[list[float]]:
    """Project a near-rotation to a right-handed orthonormal basis by columns."""
    columns = [[rotation[row][col] for row in range(3)] for col in range(3)]

    def dot(a, b):
        return sum(x * y for x, y in zip(a, b))

    def normalize(vector):
        norm = math.sqrt(dot(vector, vector))
        if norm < 1e-12:
            raise ValueError("Degenerate rotation matrix column")
        return [value / norm for value in vector]

    first = normalize(columns[0])
    projection = dot(columns[1], first)
    second = normalize(
        [columns[1][index] - projection * first[index] for index in range(3)]
    )
    third = [
        first[1] * second[2] - first[2] * second[1],
        first[2] * second[0] - first[0] * second[2],
        first[0] * second[1] - first[1] * second[0],
    ]
    if dot(third, columns[2]) < 0:
        second = [-value for value in second]
        third = [-value for value in third]
    return [[first[row], second[row], third[row]] for row in range(3)]


def vehicle_arc_transform(distance_m: float, yaw_rad: float) -> list[list[float]]:
    cosine = math.cos(yaw_rad)
    sine = math.sin(yaw_rad)
    rotation = [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]]
    if abs(yaw_rad) < 1e-9:
        translation = [distance_m, 0.0, 0.0]
    else:
        translation = [
            distance_m * sine / yaw_rad,
            distance_m * (1.0 - cosine) / yaw_rad,
            0.0,
        ]
    return make_rigid(rotation, translation)


def camera_relative_transform(
    vehicle_transform: list[list[float]], transform_vehicle_camera: list[list[float]]
) -> list[list[float]]:
    """Return T_Cprev_Ccurr = inv(T_O_C) * T_Oprev_Ocurr * T_O_C."""
    return matmul4(
        matmul4(inverse_rigid(transform_vehicle_camera), vehicle_transform),
        transform_vehicle_camera,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Delta_T_vehicle and Delta_T_camera for every M0 interval."
    )
    parser.add_argument("odom_delta", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=Path("config/KAIST.yaml"))
    parser.add_argument(
        "--yaw-source",
        choices=["imu_project", "imu_raw", "wheel"],
        default="imu_project",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def optional_float(row: dict[str, str], key: str) -> float | None:
    value = row.get(key, "").strip()
    if not value:
        return None
    parsed = float(value)
    return parsed if math.isfinite(parsed) else None


def main() -> int:
    args = parse_args()
    input_path = args.odom_delta.resolve()
    output_path = args.output.resolve()
    summary_path = output_path.with_suffix(".summary.json")
    yaw_columns = {
        "imu_project": "delta_yaw_imu_project_rad",
        "imu_raw": "delta_yaw_imu_raw_rad",
        "wheel": "delta_yaw_wheel_rad",
    }
    try:
        ensure_output_files_available([output_path, summary_path], args.overwrite)
        rotation_vehicle_camera_raw = read_opencv_matrix(args.config, "Extrinsic.O_R_C")
        position_vehicle_camera_matrix = read_opencv_matrix(
            args.config, "Extrinsic.O_p_C"
        )
    except (OSError, ValueError, FileExistsError) as error:
        print(f"[错误] {error}", file=sys.stderr)
        return 2
    if len(rotation_vehicle_camera_raw) != 3 or any(
        len(row) != 3 for row in rotation_vehicle_camera_raw
    ):
        print("[错误] Extrinsic.O_R_C不是3x3矩阵", file=sys.stderr)
        return 2
    position_vehicle_camera = [row[0] for row in position_vehicle_camera_matrix]
    if len(position_vehicle_camera) != 3:
        print("[错误] Extrinsic.O_p_C不是3x1矩阵", file=sys.stderr)
        return 2
    try:
        rotation_vehicle_camera = orthonormalize_rotation(rotation_vehicle_camera_raw)
    except ValueError as error:
        print(f"[错误] 无法正交化Extrinsic.O_R_C：{error}", file=sys.stderr)
        return 2
    transform_vehicle_camera = make_rigid(
        rotation_vehicle_camera, position_vehicle_camera
    )

    rotation_fields = [f"camera_r{row}{col}" for row in range(3) for col in range(3)]
    fieldnames = [
        "frame_index",
        "prev_frame_index",
        "t_prev_ns",
        "t_curr_ns",
        "dt_s",
        "delta_s_m",
        "delta_yaw_rad",
        "yaw_source",
        "vehicle_tx_m",
        "vehicle_ty_m",
        "vehicle_tz_m",
        "camera_tx_m",
        "camera_ty_m",
        "camera_tz_m",
        *rotation_fields,
        "valid",
        "status",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    valid_count = 0
    invalid_count = 0
    with input_path.open("r", encoding="utf-8-sig", newline="") as input_stream, output_path.open(
        "w", encoding="utf-8", newline=""
    ) as output_stream:
        reader = csv.DictReader(input_stream)
        writer = csv.DictWriter(output_stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in reader:
            total += 1
            status = row.get("status", "").strip() or "unknown"
            distance = optional_float(row, "delta_s_m")
            yaw = optional_float(row, yaw_columns[args.yaw_source])
            valid = row.get("valid", "0").strip() == "1" and distance is not None and yaw is not None
            output_row = {
                "frame_index": row.get("frame_index", ""),
                "prev_frame_index": row.get("prev_frame_index", ""),
                "t_prev_ns": row.get("t_prev_ns", ""),
                "t_curr_ns": row.get("t_curr_ns", ""),
                "dt_s": row.get("dt_s", ""),
                "delta_s_m": "" if distance is None else f"{distance:.12g}",
                "delta_yaw_rad": "" if yaw is None else f"{yaw:.12g}",
                "yaw_source": args.yaw_source,
                "valid": int(valid),
                "status": "ok" if valid else status,
            }
            if valid:
                vehicle_transform = vehicle_arc_transform(distance, yaw)
                camera_transform = camera_relative_transform(
                    vehicle_transform, transform_vehicle_camera
                )
                output_row.update(
                    {
                        "vehicle_tx_m": f"{vehicle_transform[0][3]:.12g}",
                        "vehicle_ty_m": f"{vehicle_transform[1][3]:.12g}",
                        "vehicle_tz_m": f"{vehicle_transform[2][3]:.12g}",
                        "camera_tx_m": f"{camera_transform[0][3]:.12g}",
                        "camera_ty_m": f"{camera_transform[1][3]:.12g}",
                        "camera_tz_m": f"{camera_transform[2][3]:.12g}",
                    }
                )
                for matrix_row in range(3):
                    for matrix_col in range(3):
                        output_row[f"camera_r{matrix_row}{matrix_col}"] = (
                            f"{camera_transform[matrix_row][matrix_col]:.12g}"
                        )
                valid_count += 1
            else:
                for key in [
                    "vehicle_tx_m",
                    "vehicle_ty_m",
                    "vehicle_tz_m",
                    "camera_tx_m",
                    "camera_ty_m",
                    "camera_tz_m",
                    *rotation_fields,
                ]:
                    output_row[key] = ""
                invalid_count += 1
            writer.writerow(output_row)

    summary = {
        "schema": "m0_camera_relative_motion_v1",
        "input": str(input_path),
        "config": str(args.config.resolve()),
        "output": str(output_path),
        "yaw_source": args.yaw_source,
        "intervals": total,
        "valid_intervals": valid_count,
        "invalid_intervals": invalid_count,
        "vehicle_motion_convention": "T_Oprev_Ocurr: current vehicle pose expressed in previous vehicle frame",
        "camera_motion_convention": "T_Cprev_Ccurr = inv(T_O_C) * T_Oprev_Ocurr * T_O_C",
        "camera_projection_note": "For a static point, X_curr = R^T * (X_prev - t)",
        "extrinsic": {
            "name": "T_O_C",
            "rotation_raw": rotation_vehicle_camera_raw,
            "rotation": rotation_vehicle_camera,
            "translation_m": position_vehicle_camera,
        },
    }
    with summary_path.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(
        f"[完成] 相机运动区间={total} 有效={valid_count} 无效={invalid_count} 输出={output_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
