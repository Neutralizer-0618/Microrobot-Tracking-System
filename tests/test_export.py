import tempfile
import unittest
import importlib.util
from pathlib import Path

import pandas as pd

from micromotor_tracker.core.export import create_mean_speed_grouped_excel


@unittest.skipUnless(importlib.util.find_spec("openpyxl") is not None, "openpyxl is required for Excel round-trip tests")
class ExportTests(unittest.TestCase):
    def test_create_mean_speed_grouped_excel(self):
        track_stats = pd.DataFrame(
            {
                "mean_speed_px_s": [10.0, 20.0, 35.0, 50.0, 75.0, 80.0, 120.0],
            }
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "grouped.xlsx"
            create_mean_speed_grouped_excel(track_stats, output_path)

            self.assertTrue(output_path.exists())
            workbook = pd.read_excel(output_path, sheet_name=None)
            self.assertEqual(set(workbook.keys()), {"gt_75", "between_35_75", "lt_35"})
            self.assertEqual(int(workbook["gt_75"].count().sum()), 2)
            self.assertEqual(int(workbook["between_35_75"].count().sum()), 3)
            self.assertEqual(int(workbook["lt_35"].count().sum()), 2)


if __name__ == "__main__":
    unittest.main()
