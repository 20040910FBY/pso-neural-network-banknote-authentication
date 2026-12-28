import unittest

import numpy as np

from src.config import DATA_PATH
from src.data import load_datasets, load_raw


class TestData(unittest.TestCase):
    def test_raw_shape_and_balance(self):
        X, y = load_raw(DATA_PATH)
        self.assertEqual(X.shape, (1372, 4))
        self.assertEqual(y.shape, (1372,))
        values, counts = np.unique(y, return_counts=True)
        self.assertEqual(dict(zip(values.tolist(), counts.tolist())), {0: 762, 1: 610})

    def test_split_sizes_and_stratification(self):
        ds = load_datasets(standardise=False)
        self.assertEqual(ds.y_fit.size, 672)
        self.assertEqual(ds.y_val.size, 288)
        self.assertEqual(ds.y_test.size, 412)
        # Class 0 / 1 in each split, from a stratified 70/30 then 70/30 split.
        self.assertEqual(np.bincount(ds.y_fit, minlength=2).tolist(), [373, 299])
        self.assertEqual(np.bincount(ds.y_val, minlength=2).tolist(), [160, 128])
        self.assertEqual(np.bincount(ds.y_test, minlength=2).tolist(), [229, 183])

    def test_standardisation_is_fitted_on_fit_only(self):
        ds = load_datasets(standardise=True)
        # Fit rows have zero mean and unit variance by construction.
        np.testing.assert_allclose(ds.X_fit.mean(axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(ds.X_fit.std(axis=0), 1.0, atol=1e-12)
        # The scaler must NOT equal statistics of the full 1,372-row dataset.
        X_raw, _ = load_raw(DATA_PATH)
        self.assertFalse(np.allclose(ds.scaler_mean, X_raw.mean(axis=0)))
        # Validation and test are transformed, not re-fitted.
        self.assertFalse(np.allclose(ds.X_test.mean(axis=0), 0.0))

    def test_no_missing_values(self):
        X, y = load_raw(DATA_PATH)
        self.assertTrue(np.all(np.isfinite(X)))
        self.assertTrue(np.all(np.isfinite(y)))


if __name__ == "__main__":
    unittest.main()
