#!/usr/bin/env python3
"""Dependency-free tests for C3 sliding-window diagnostics."""

import sys
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_c3_intervals as diagnostics  # noqa: E402


class C3IntervalDiagnosticsTest(unittest.TestCase):
    def test_rpe_rows_map_filtered_sample_to_original_trajectory_index(self):
        absolute = [
            {"sample_index": "0", "trajectory_index": "5"},
            {"sample_index": "1", "trajectory_index": "8"},
        ]
        rows = [
            {"mode": "time_s", "requested_delta": "10", "start_index": "0"},
            {"mode": "time_s", "requested_delta": "10", "start_index": "1"},
            {"mode": "distance_m", "requested_delta": "100", "start_index": "0"},
        ]
        selected = diagnostics.rpe_rows_in_window(
            rows, absolute, 6, 10, "time_s", 10.0
        )
        self.assertEqual(selected, [rows[1]])

    def test_non_overlapping_ranking_keeps_best_disjoint_windows(self):
        rows = [
            {"trajectory_start": 0, "trajectory_end_inclusive": 199,
             "combined_translation_change_pct": -30.0},
            {"trajectory_start": 100, "trajectory_end_inclusive": 299,
             "combined_translation_change_pct": -20.0},
            {"trajectory_start": 300, "trajectory_end_inclusive": 499,
             "combined_translation_change_pct": -10.0},
            {"trajectory_start": 500, "trajectory_end_inclusive": 699,
             "combined_translation_change_pct": 15.0},
        ]
        selected = diagnostics.non_overlapping_ranked(rows, 3, reverse=False)
        self.assertEqual([row["trajectory_start"] for row in selected], [0, 300])

    def test_frontend_alignment_rejects_different_frame_ids(self):
        with self.assertRaisesRegex(ValueError, "未对齐"):
            diagnostics.validate_frontend_alignment(
                [{"frame_index": "1"}], [{"frame_index": "2"}]
            )

    def test_rpe_comparison_reports_improvement(self):
        baseline = [{"translation_error_m": "2", "yaw_error_deg": "1"}]
        candidate = [{"translation_error_m": "1", "yaw_error_deg": "0.5"}]
        result = diagnostics.rpe_comparison(baseline, candidate)
        self.assertAlmostEqual(result["translation_change_pct"], -50.0)
        self.assertAlmostEqual(result["yaw_change_pct"], -50.0)

    def test_main_writes_ranked_windows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def write(name, rows):
                path = root / name
                with path.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                return path

            front_fields = {
                "features_after": "100", "occupied_grid_count": "20",
                "ekf_updated": "1", "dynamic_new": "1", "dynamic_history": "0",
                "correction_dx": "0.1", "correction_dy": "0",
            }
            baseline_front = [
                {"frame_index": str(index + 1), **front_fields} for index in range(40)
            ]
            candidate_front = [
                {"frame_index": str(index + 1), **front_fields} for index in range(40)
            ]
            absolute = [
                {
                    "sample_index": str(index), "trajectory_index": str(index),
                    "position_error_m": "1", "yaw_error_deg": "1",
                    "adjacent_rpe_m": "0.1",
                }
                for index in range(40)
            ]
            baseline_rpe = []
            candidate_rpe = []
            for index in range(40):
                for mode, delta in (("time_s", 10), ("distance_m", 100)):
                    common = {
                        "mode": mode, "requested_delta": str(delta),
                        "start_index": str(index), "yaw_error_deg": "1",
                    }
                    baseline_rpe.append({**common, "translation_error_m": "2"})
                    candidate_rpe.append({**common, "translation_error_m": "1"})
            masks = [
                {
                    "frame_index": str(index + 2), "kept_added_pixels": "2",
                    "raw_added_pixels": "3", "policy_rejected_pixels": "1",
                }
                for index in range(40)
            ]
            paths = {
                "bf": write("bf.csv", baseline_front),
                "cf": write("cf.csv", candidate_front),
                "ba": write("ba.csv", absolute),
                "ca": write("ca.csv", absolute),
                "br": write("br.csv", baseline_rpe),
                "cr": write("cr.csv", candidate_rpe),
                "mf": write("mf.csv", masks),
            }
            output = root / "output"
            argv = [
                "analyze_c3_intervals.py",
                "--baseline-frontend", str(paths["bf"]),
                "--candidate-frontend", str(paths["cf"]),
                "--baseline-absolute", str(paths["ba"]),
                "--candidate-absolute", str(paths["ca"]),
                "--baseline-rpe", str(paths["br"]),
                "--candidate-rpe", str(paths["cr"]),
                "--candidate-mask-frames", str(paths["mf"]),
                "--output-dir", str(output),
                "--window-size", "20", "--step", "20", "--top-k", "2",
            ]
            with mock.patch.object(sys, "argv", argv):
                self.assertEqual(diagnostics.main(), 0)
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["window_count"], 2)
            self.assertEqual(summary["positive_window_count"], 2)
            self.assertEqual(summary["negative_window_count"], 0)


if __name__ == "__main__":
    unittest.main()
