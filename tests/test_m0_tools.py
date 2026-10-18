#!/usr/bin/env python3
"""Dependency-light tests for the offline M0 data contract."""

from __future__ import annotations

import argparse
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
import generate_dual_branch_slam_masks  # noqa: E402
import visualize_dual_branch_fusion  # noqa: E402
import filter_dual_branch_additions  # noqa: E402
import audit_mask_feature_impact  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts"))
import compare_frontend_short_runs  # noqa: E402
import prepare_frontend_short_run_configs  # noqa: E402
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

    def test_dual_branch_supplement_preserves_c0_at_zero_weight(self):
        score, valid, static_eligible = generate_dual_branch_slam_masks.fuse_scalar(
            0.4, True, 1.0, True, "supplement", 0.0
        )
        self.assertAlmostEqual(score, 0.4)
        self.assertTrue(valid)
        self.assertTrue(static_eligible)

    def test_dual_branch_supplement_can_add_dynamic_without_asserting_static(self):
        score, valid, static_eligible = generate_dual_branch_slam_masks.fuse_scalar(
            0.0, False, 1.0, True, "supplement", 0.5
        )
        self.assertAlmostEqual(score, 0.5)
        self.assertTrue(valid)
        self.assertFalse(static_eligible)
        self.assertEqual(
            generate_dual_branch_slam_masks.classify_scalar(score, valid, static_eligible, 0.25),
            generate_dual_branch_slam_masks.CLASS_DYNAMIC,
        )
        self.assertEqual(
            generate_dual_branch_slam_masks.classify_scalar(0.1, valid, static_eligible, 0.25),
            generate_dual_branch_slam_masks.CLASS_UNKNOWN,
        )

    def test_dual_branch_confirm_requires_both_branches(self):
        score, valid, static_eligible = generate_dual_branch_slam_masks.fuse_scalar(
            1.0, True, 1.0, False, "confirm", 1.0
        )
        self.assertEqual(score, 0.0)
        self.assertFalse(valid)
        self.assertFalse(static_eligible)

    def test_dual_branch_index_contract_checks_timestamp_and_byte_range(self):
        with tempfile.TemporaryDirectory() as temp_directory:
            response = Path(temp_directory) / "response.txt"
            response.write_bytes(b"0 0 0\n")
            manifest = {0: {"camera_timestamp_ns": "123"}}
            index = {
                0: {
                    "valid": "1",
                    "value_count": str(8 * 80 * 80),
                    "camera_timestamp_ns": "123",
                    "byte_offset": "0",
                    "byte_length": str(response.stat().st_size),
                }
            }
            generate_dual_branch_slam_masks.validate_index_contract(
                "test", response, index, manifest, [0]
            )
            index[0]["camera_timestamp_ns"] = "124"
            with self.assertRaisesRegex(ValueError, "时间戳不一致"):
                generate_dual_branch_slam_masks.validate_index_contract(
                    "test", response, index, manifest, [0]
                )

    def test_dual_branch_visual_frame_selection(self):
        self.assertEqual(
            visualize_dual_branch_fusion.parse_frame_spec("1,3-5,5"),
            [1, 3, 4, 5],
        )
        rows = {
            1: {"added_dynamic_pixels": "2"},
            2: {"added_dynamic_pixels": "10"},
            3: {"added_dynamic_pixels": "5"},
        }
        self.assertEqual(
            visualize_dual_branch_fusion.select_frames(rows, 2, [1]),
            [1, 2, 3],
        )
        with self.assertRaisesRegex(ValueError, "无效帧范围"):
            visualize_dual_branch_fusion.parse_frame_spec("9-4")

    def test_c3_filter_parameter_contract(self):
        valid = argparse.Namespace(
            start_frame=0,
            end_frame=999,
            spatial_radius=2,
            temporal_radius=2,
            min_new_component_area=4,
            temporal_window=3,
            temporal_min_hits=2,
        )
        filter_dual_branch_additions.validate_parameters(valid)
        invalid = argparse.Namespace(**vars(valid))
        invalid.temporal_window = 4
        with self.assertRaisesRegex(ValueError, "正奇数"):
            filter_dual_branch_additions.validate_parameters(invalid)

    def test_c3_unknown_only_policy_protects_c0_static(self):
        allowed = filter_dual_branch_additions.source_class_allowed
        self.assertTrue(allowed(filter_dual_branch_additions.CLASS_UNKNOWN, "unknown_only"))
        self.assertFalse(allowed(filter_dual_branch_additions.CLASS_STATIC, "unknown_only"))
        self.assertFalse(allowed(filter_dual_branch_additions.CLASS_DYNAMIC, "unknown_only"))
        self.assertTrue(allowed(filter_dual_branch_additions.CLASS_UNKNOWN, "all"))
        self.assertTrue(allowed(filter_dual_branch_additions.CLASS_STATIC, "all"))
        with self.assertRaisesRegex(ValueError, "未知source-policy"):
            allowed(filter_dual_branch_additions.CLASS_UNKNOWN, "bad")

    def test_feature_impact_frame_selection(self):
        rows = {
            1: {"candidate_added_dynamic": 2},
            2: {"candidate_added_dynamic": 9},
            3: {"candidate_added_dynamic": 4},
        }
        self.assertEqual(
            audit_mask_feature_impact.select_frames(rows, 2, [1]),
            [1, 2, 3],
        )
        with self.assertRaisesRegex(ValueError, "处理范围"):
            audit_mask_feature_impact.select_frames(rows, 1, [8])

    def test_frontend_short_run_summary(self):
        rows = [
            {
                "timestamp": "1", "frame_index": "1", "mask_status": "matched",
                "features_before": "100", "features_after": "90", "dynamic_new": "4",
                "dynamic_history": "6", "map_points": "3", "ekf_updated": "1",
                "correction_dx": "3", "correction_dy": "4", "correction_dyaw": "0",
                "occupied_grid_count": "20",
            }
        ]
        summary = compare_frontend_short_runs.run_summary(rows)
        self.assertEqual(summary["dynamic_new_sum"], 4)
        self.assertEqual(summary["dynamic_history_sum"], 6)
        self.assertEqual(summary["visual_correction_m"]["mean"], 5.0)
        self.assertEqual(summary["mask_status_counts"], {"matched": 1})

    def test_frontend_short_run_config_overrides(self):
        base = (
            "sys_config.enable_dynamic_mask: 0\n"
            "dynamic_mask.manifest: \"\"\n"
            "diagnostics.enable_frontend_csv: 0\n"
            "diagnostics.frontend_csv: \"result/frontend.csv\"\n"
        )
        result = prepare_frontend_short_run_configs.build_config(
            base, Path("mask.csv"), Path("frontend.csv")
        )
        self.assertIn("sys_config.enable_dynamic_mask: 1", result)
        self.assertIn("diagnostics.enable_frontend_csv: 1", result)
        self.assertIn(str(Path("mask.csv").resolve()).replace("\\", "/"), result)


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
