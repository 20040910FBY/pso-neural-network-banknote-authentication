import unittest

from src.select_final import select


def row(level: str, seed: int, acc: float, mse: float) -> dict:
    return {
        "exp_id": "E_test",
        "level": level,
        "seed": seed,
        "val_accuracy": acc,
        "train_mse": mse,
    }


class TestSelectFinal(unittest.TestCase):
    def test_ranks_by_mean_validation_accuracy(self):
        rows = [
            row("a", 0, 0.90, 0.10),
            row("a", 1, 0.92, 0.10),
            row("b", 0, 0.95, 0.20),
            row("b", 1, 0.91, 0.20),
        ]
        ranked = select(rows, min_runs=2)
        self.assertEqual(ranked[0]["level"], "b")
        self.assertAlmostEqual(ranked[0]["val_accuracy_mean"], 0.93)
        self.assertEqual(ranked[0]["n"], 2)

    def test_ties_broken_by_lower_mse(self):
        rows = [
            row("a", 0, 0.95, 0.10),
            row("a", 1, 0.95, 0.10),
            row("b", 0, 0.95, 0.20),
            row("b", 1, 0.95, 0.20),
        ]
        ranked = select(rows, min_runs=2)
        self.assertEqual(ranked[0]["level"], "a")

    def test_incomplete_groups_are_excluded(self):
        rows = [row("a", 0, 0.90, 0.10), row("b", 0, 0.99, 0.10)]
        ranked = select(rows, min_runs=2)
        self.assertEqual(ranked, [])


if __name__ == "__main__":
    unittest.main()
