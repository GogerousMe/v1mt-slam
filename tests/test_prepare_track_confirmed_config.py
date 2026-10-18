import tempfile
import unittest
from pathlib import Path

from scripts import prepare_track_confirmed_config


class PrepareTrackConfirmedConfigTest(unittest.TestCase):
    def test_build_config_appends_policy_and_replaces_existing_fields(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            candidate = root / "candidate.csv"
            reference = root / "reference.csv"
            frontend = root / "run" / "frontend.csv"
            trace = root / "run" / "trace.csv"
            text = (
                "sys_config.enable_dynamic_mask: 0\n"
                'dynamic_mask.manifest: "old.csv"\n'
                "diagnostics.enable_frontend_csv: 0\n"
                'diagnostics.frontend_csv: "old_frontend.csv"\n'
            )
            result = prepare_track_confirmed_config.build_config(
                text, candidate, reference, frontend, trace
            )
            self.assertIn("sys_config.enable_dynamic_mask: 1", result)
            self.assertIn('dynamic_mask.supplement_policy: "history_confirmed"', result)
            self.assertIn("dynamic_mask.reference_manifest:", result)
            self.assertIn("diagnostics.enable_feature_trace_csv: 1", result)
            self.assertIn("diagnostics.reference_mask_manifest:", result)

    def test_set_scalar_rejects_duplicate_key(self):
        with self.assertRaises(ValueError):
            prepare_track_confirmed_config.set_scalar(
                "dynamic_mask.manifest: a\ndynamic_mask.manifest: b\n",
                "dynamic_mask.manifest",
                "c",
            )


if __name__ == "__main__":
    unittest.main()
