import unittest

from scripts import compare_frontend_short_runs


def row(frame, timestamp):
    return {"frame_index": str(frame), "timestamp": str(timestamp)}


class CompareFrontendAlignmentTest(unittest.TestCase):
    def test_common_prefix_checks_numeric_timestamp(self):
        baseline = [row(1, 10.0), row(2, 10.1), row(3, 10.2)]
        candidate = [row(1, 10.0), row(2, 10.1000004)]
        pairs = list(compare_frontend_short_runs.aligned_rows(
            baseline,
            candidate,
            allow_common_prefix=True,
            timestamp_tolerance_s=1e-6,
        ))
        self.assertEqual(len(pairs), 2)

    def test_length_difference_is_strict_by_default(self):
        with self.assertRaisesRegex(ValueError, "CSV帧数不同"):
            list(compare_frontend_short_runs.aligned_rows(
                [row(1, 10.0), row(2, 10.1)],
                [row(1, 10.0)],
            ))

    def test_timestamp_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "时间戳不一致"):
            list(compare_frontend_short_runs.aligned_rows(
                [row(1, 10.0)],
                [row(1, 11.0)],
                timestamp_tolerance_s=1e-6,
            ))


if __name__ == "__main__":
    unittest.main()
