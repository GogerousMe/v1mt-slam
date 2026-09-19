#!/usr/bin/env python3
"""Dependency-light tests for the offline M0 data contract."""

from __future__ import annotations

import csv
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
M0_SCRIPTS = ROOT / "scripts" / "m0"
sys.path.insert(0, str(M0_SCRIPTS))

import export_ego_motion  # noqa: E402
import build_camera_motion  # noqa: E402
import predict_background_motion  # noqa: E402
import validate_motion_residual  # noqa: E402
from m0_common import (  # noqa: E402
    cumulative_trapezoid,
    interpolate_scalar,
    read_opencv_matrix,
)


class CommonMathTest(unittest.TestCase):
    def test_interpolation_and_trapezoid(self):
        timestamps = [0, 1_000_000_000, 2_000_000_000]
        values = [0.0, 2.0, 2.0]
        self.assertAlmostEqual(interpolate_scalar(timestamps, values, 500_000_000), 1.0)
        integral = cumulative_trapezoid(timestamps, values)
        self.assertEqual(integral, [0.0, 1.0, 3.0])
        self.assertAlmostEqual(
            interpolate_scalar(timestamps, integral, 1_500_000_000), 2.0
        )

    def test_opencv_extrinsic_matrix_parser(self):
        rotation = read_opencv_matrix(ROOT / "config" / "KAIST.yaml", "Extrinsic.O_R_C")
        translation = read_opencv_matrix(ROOT / "config" / "KAIST.yaml", "Extrinsic.O_p_C")
        self.assertEqual((len(rotation), len(rotation[0])), (3, 3))
        self.assertEqual((len(translation), len(translation[0])), (3, 1))

    def test_vehicle_arc_and_identity_camera_extrinsic(self):
        vehicle = build_camera_motion.vehicle_arc_transform(2.0, 0.0)
        camera = build_camera_motion.camera_relative_transform(
            vehicle, build_camera_motion.identity4()
        )
        self.assertAlmostEqual(camera[0][3], 2.0)
        self.assertAlmostEqual(camera[1][3], 0.0)
        self.assertAlmostEqual(camera[0][0], 1.0)
        self.assertAlmostEqual(camera[1][1], 1.0)

        quarter_turn = build_camera_motion.vehicle_arc_transform(1.0, 0.5 * 3.141592653589793)
        expected = 2.0 / 3.141592653589793
        self.assertAlmostEqual(quarter_turn[0][3], expected)
        self.assertAlmostEqual(quarter_turn[1][3], expected)

    def test_rotation_orthonormalization(self):
        raw = read_opencv_matrix(ROOT / "config" / "KAIST.yaml", "Extrinsic.O_R_C")
        rotation = build_camera_motion.orthonormalize_rotation(raw)
        columns = [[rotation[row][col] for row in range(3)] for col in range(3)]
        for column in columns:
            self.assertAlmostEqual(sum(value * value for value in column), 1.0, places=12)
        for first in range(3):
            for second in range(first + 1, 3):
                self.assertAlmostEqual(
                    sum(columns[first][i] * columns[second][i] for i in range(3)),
                    0.0,
                    places=12,
                )

    def test_letterbox_intrinsics(self):
        scaled = predict_background_motion.scaled_intrinsics(
            816.0, 812.0, 608.0, 264.0, 1280, 560, 0, 22, 80, 35
        )
        self.assertEqual(scaled, (51.0, 50.75, 38.0, 38.5))
        with self.assertRaises(ValueError):
            predict_background_motion.scaled_intrinsics(
                816.0, 812.0, 608.0, 264.0, 1280, 560, 0, 22, 80, 34
            )

    def test_direction_residual(self):
        self.assertAlmostEqual(
            validate_motion_residual.scalar_direction_residual(0.0, 0.0), 0.0
        )
        self.assertAlmostEqual(
            validate_motion_residual.scalar_direction_residual(math.pi, 0.0), 2.0
        )


class EgoMotionCliTest(unittest.TestCase):
    def test_camera_boundary_interpolation_and_imu_integral(self):
        with tempfile.TemporaryDirectory() as temp_directory:
            root = Path(temp_directory)
            dataset = root / "dataset"
            sensor_dir = dataset / "sensor_data"
            sensor_dir.mkdir(parents=True)

            (sensor_dir / "encoder.csv").write_text(
                "timestamp,left,right,left_speed,right_speed\n"
                "0,0,0,0,0\n"
                "1000000000,100,100,0,0\n"
                "2000000000,200,200,0,0\n",
                encoding="utf-8",
            )
            imu_rows = ["timestamp,q0,q1,q2,q3,roll,pitch,yaw,wx,wy,wz"]
            for timestamp in (0, 1_000_000_000, 2_000_000_000):
                imu_rows.append(f"{timestamp},0,0,0,1,0,0,0,0,0,0.1")
            (sensor_dir / "xsens_imu.csv").write_text(
                "\n".join(imu_rows) + "\n", encoding="utf-8"
            )

            manifest = root / "frame_manifest.csv"
            with manifest.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=["frame_index", "input_file", "camera_timestamp_ns"],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "frame_index": 0,
                        "input_file": "v1mt_input/in00001.jpg",
                        "camera_timestamp_ns": 500_000_000,
                    }
                )
                writer.writerow(
                    {
                        "frame_index": 1,
                        "input_file": "v1mt_input/in00002.jpg",
                        "camera_timestamp_ns": 1_500_000_000,
                    }
                )

            config = root / "KAIST.yaml"
            config.write_text(
                "%YAML:1.0\nWheel.kl: 0.01\nWheel.kr: 0.01\nWheel.b: 2.0\n",
                encoding="utf-8",
            )
            output = root / "odom_delta.csv"
            argv = [
                "export_ego_motion.py",
                str(dataset),
                str(manifest),
                str(output),
                "--config",
                str(config),
                "--max-frame-gap-s",
                "2.0",
            ]
            with mock.patch.object(sys, "argv", argv):
                self.assertEqual(export_ego_motion.main(), 0)

            with output.open("r", encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["valid"], "1")
            self.assertAlmostEqual(float(rows[0]["delta_left_m"]), 1.0)
            self.assertAlmostEqual(float(rows[0]["delta_right_m"]), 1.0)
            self.assertAlmostEqual(float(rows[0]["delta_s_m"]), 1.0)
            self.assertAlmostEqual(float(rows[0]["delta_yaw_wheel_rad"]), 0.0)
            self.assertAlmostEqual(float(rows[0]["delta_yaw_imu_raw_rad"]), 0.1)
            self.assertAlmostEqual(float(rows[0]["delta_yaw_imu_project_rad"]), 0.104)

            summary = json.loads(output.with_suffix(".summary.json").read_text("utf-8"))
            self.assertEqual(summary["valid_intervals"], 1)


if __name__ == "__main__":
    unittest.main()
