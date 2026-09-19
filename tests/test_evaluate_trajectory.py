#!/usr/bin/env python3
"""Synthetic regression tests for trajectory evaluation v2."""

import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_trajectory as evaluation  # noqa: E402


class TrajectoryEvaluationTest(unittest.TestCase):
    def test_ground_truth_interpolation_handles_yaw_wrap(self):
        gt_ts = np.array([0.0, 1.0])
        gt_pos = np.array([[0.0, 0.0], [1.0, 0.0]])
        gt_yaw = np.radians(np.array([179.0, -179.0]))
        pos, yaw, valid = evaluation.interpolate_ground_truth(
            gt_ts, gt_pos, gt_yaw, np.array([0.5]), 0.6
        )
        self.assertTrue(valid[0])
        np.testing.assert_allclose(pos[0], [0.5, 0.0], atol=1e-12)
        self.assertAlmostEqual(abs(np.degrees(yaw[0])), 180.0, places=8)

    def test_se2_rpe_is_invariant_to_global_frame_change(self):
        gt_pos = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 1.0], [3.0, 1.0]])
        gt_yaw = np.array([0.0, 0.0, np.pi / 4.0, np.pi / 4.0])
        angle = 0.7
        rotation = np.array([
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle), np.cos(angle)],
        ])
        translation = np.array([12.0, -4.0])
        est_pos = rotation.dot(gt_pos.T).T + translation
        est_yaw = evaluation.wrap_angle(gt_yaw + angle)

        align_r, align_t = evaluation.umeyama_2d(est_pos, gt_pos)
        aligned_pos = align_r.dot(est_pos.T).T + align_t
        aligned_yaw = evaluation.wrap_angle(
            est_yaw + np.arctan2(align_r[1, 0], align_r[0, 0])
        )
        trans, yaw, _ = evaluation.relative_pose_errors(
            aligned_pos, aligned_yaw, gt_pos, gt_yaw,
            [(0, 1), (1, 2), (2, 3)], np.arange(4.0), "time_s", 1.0
        )
        self.assertLess(trans["rmse"], 1e-10)
        self.assertLess(yaw["rmse"], 1e-10)

    def test_time_and_distance_pair_generation(self):
        timestamps = np.arange(0.0, 5.0, 0.1)
        pairs = evaluation.time_pairs(timestamps, 1.0, 1e-9)
        self.assertEqual(pairs[0], (0, 10))
        self.assertEqual(pairs[-1], (39, 49))

        gt_pos = np.column_stack([timestamps, np.zeros_like(timestamps)])
        distance, cumulative = evaluation.distance_pairs(gt_pos, 2.0)
        self.assertEqual(distance[0], (0, 20))
        self.assertAlmostEqual(cumulative[20] - cumulative[0], 2.0)


if __name__ == "__main__":
    unittest.main()
