import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts import analyze_feature_trace
from scripts import prepare_feature_trace_config


def write_csv(path, fieldnames, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class AnalyzeFeatureTraceTest(unittest.TestCase):
    def test_prepare_config_replaces_and_appends_diagnostics(self):
        text = (
            "sys_config.enable_dynamic_mask: 0\n"
            "dynamic_mask.manifest: \"old.csv\"\n"
            "diagnostics.enable_frontend_csv: 0\n"
            "diagnostics.frontend_csv: \"old_frontend.csv\"\n"
        )
        text = prepare_feature_trace_config.set_scalar(
            text, "sys_config.enable_dynamic_mask", "1"
        )
        text = prepare_feature_trace_config.set_scalar(
            text, "diagnostics.enable_feature_trace_csv", "1"
        )
        self.assertIn("sys_config.enable_dynamic_mask: 1", text)
        self.assertIn("diagnostics.enable_feature_trace_csv: 1", text)

    def test_end_to_end_summary_and_window_mapping(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            trace = root / "trace.csv"
            fields = [
                "timestamp", "frame_index", "feature_id", "x", "y", "is_new",
                "filter_mask_class", "reference_mask_class", "decision", "relation",
            ]
            write_csv(trace, fields, [
                {"timestamp": 1, "frame_index": 1, "feature_id": 10, "x": 100,
                 "y": 100, "is_new": 1, "filter_mask_class": 2,
                 "reference_mask_class": 2, "decision": "discard_dynamic",
                 "relation": "baseline_dynamic"},
                {"timestamp": 1, "frame_index": 1, "feature_id": 11, "x": 700,
                 "y": 300, "is_new": 0, "filter_mask_class": 2,
                 "reference_mask_class": 0, "decision": "discard_dynamic",
                 "relation": "added_from_unknown"},
                {"timestamp": 1, "frame_index": 1, "feature_id": 12, "x": 1100,
                 "y": 500, "is_new": 1, "filter_mask_class": 1,
                 "reference_mask_class": 1, "decision": "keep_static",
                 "relation": "not_dynamic"},
                {"timestamp": 2, "frame_index": 2, "feature_id": 13, "x": 1200,
                 "y": 500, "is_new": 1, "filter_mask_class": 2,
                 "reference_mask_class": 1, "decision": "discard_dynamic",
                 "relation": "added_from_static"},
                {"timestamp": 3, "frame_index": 3, "feature_id": 14, "x": 50,
                 "y": 50, "is_new": 0, "filter_mask_class": 2,
                 "reference_mask_class": 0, "decision": "keep_fallback_dynamic",
                 "relation": "added_from_unknown"},
            ])
            window_fields = [
                "rank", "trajectory_start", "trajectory_end_inclusive",
                "source_frame_start", "source_frame_end_inclusive",
                "combined_translation_change_pct",
            ]
            positive = root / "positive.csv"
            negative = root / "negative.csv"
            write_csv(positive, window_fields, [{
                "rank": 1, "trajectory_start": 0, "trajectory_end_inclusive": 0,
                "source_frame_start": 2, "source_frame_end_inclusive": 2,
                "combined_translation_change_pct": -20,
            }])
            write_csv(negative, window_fields, [{
                "rank": 1, "trajectory_start": 1, "trajectory_end_inclusive": 1,
                "source_frame_start": 3, "source_frame_end_inclusive": 3,
                "combined_translation_change_pct": 30,
            }])
            output = root / "output"
            argv = [
                "analyze_feature_trace.py", str(trace), str(output),
                "--positive-windows", str(positive),
                "--negative-windows", str(negative),
            ]
            with mock.patch.object(sys, "argv", argv):
                self.assertEqual(analyze_feature_trace.main(), 0)

            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["totals"]["tracked"], 5)
            self.assertEqual(summary["totals"]["discarded"], 3)
            self.assertEqual(summary["totals"]["baseline_dynamic"], 1)
            self.assertEqual(summary["totals"]["added_from_unknown"], 1)
            self.assertEqual(summary["totals"]["added_from_static"], 1)
            self.assertEqual(summary["totals"]["added_center"], 1)
            self.assertEqual(summary["totals"]["added_history_age_mean_frames"], 1.0)
            self.assertFalse(summary["invariants"]["no_added_from_static_discard"])

            with (output / "intervals.csv").open(encoding="utf-8-sig") as stream:
                intervals = list(csv.DictReader(stream))
            self.assertEqual(intervals[0]["class"], "positive")
            self.assertEqual(int(intervals[0]["added_from_unknown"]), 1)
            self.assertEqual(intervals[1]["class"], "negative")
            self.assertEqual(int(intervals[1]["added_from_static"]), 1)

            with (output / "selected_added_features.csv").open(
                encoding="utf-8-sig"
            ) as stream:
                selected = list(csv.DictReader(stream))
            self.assertEqual(len(selected), 1)
            self.assertEqual(selected[0]["feature_id"], "11")


if __name__ == "__main__":
    unittest.main()
