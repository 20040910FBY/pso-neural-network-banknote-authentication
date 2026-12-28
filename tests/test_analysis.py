import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.analysis import (
    _tex_escape,
    dunn_test,
    level_sort_key,
    write_booktabs,
    write_final_test_summary,
)


class TestAnalysis(unittest.TestCase):
    def test_tex_escape(self):
        self.assertEqual(_tex_escape("N5_T100"), r"N5\_T100")
        self.assertEqual(_tex_escape("k5_fixed"), r"k5\_fixed")
        self.assertEqual(_tex_escape("b1.494_g1.494_d0"), r"b1.494\_g1.494\_d0")

    def test_level_sort_key(self):
        self.assertLess(
            level_sort_key("E1_architecture", "h8x8"),
            level_sort_key("E1_architecture", "h16"),
        )
        self.assertLess(
            level_sort_key("E3_allocation", "N5_T100"),
            level_sort_key("E3_allocation", "N100_T5"),
        )
        self.assertLess(
            level_sort_key("E5_alpha", "alpha0.4"),
            level_sort_key("E5_alpha", "alpha0.9"),
        )

    def test_write_booktabs_escapes_underscores(self):
        rows = [
            {
                "level": "N5_T100",
                "val_accuracy_mean": 0.9,
                "val_accuracy_sd": 0.01,
                "val_accuracy_median": 0.9,
                "val_accuracy_ci_low": 0.89,
                "val_accuracy_ci_high": 0.91,
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "table.tex"
            write_booktabs(path, "E3_allocation", rows)
            text = path.read_text(encoding="utf-8")
        self.assertIn(r"N5\_T100", text)
        self.assertNotIn("N5_T100", text)

    def test_dunn_test_returns_pair(self):
        a = np.array([0.90, 0.91, 0.92, 0.89])
        b = np.array([0.80, 0.81, 0.82, 0.79])
        pairs, kw_p = dunn_test([a, b], ["high", "low"])
        self.assertEqual(len(pairs), 1)
        self.assertGreaterEqual(pairs[0]["p_holm"], 0.0)
        self.assertLessEqual(pairs[0]["p_holm"], 1.0)
        self.assertLess(kw_p, 0.1)

    def test_final_test_summary(self):
        rows = [
            {
                "test_accuracy": 0.9,
                "test_precision": 0.8,
                "test_recall": 0.7,
                "test_f1": 0.75,
                "test_tp": "10",
                "test_tn": "20",
                "test_fp": "1",
                "test_fn": "2",
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            write_final_test_summary({("E_final", "best"): rows}, Path(tmp))
            csv_text = (Path(tmp) / "final_test_summary.csv").read_text(encoding="utf-8")
            tex_text = (Path(tmp) / "final_test_summary.tex").read_text(encoding="utf-8")
        self.assertIn("10,20,1,2", csv_text)
        self.assertIn("10/20/1/2", tex_text)


if __name__ == "__main__":
    unittest.main()
