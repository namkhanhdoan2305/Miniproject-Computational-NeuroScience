from __future__ import annotations

import unittest

import numpy as np

from src.data import build_input, erp_bins
from tests.synthetic import make_dataset


class DataTests(unittest.TestCase):
    def test_feature_subsets_select_by_suffix(self):
        ds = make_dataset()
        self.assertEqual(build_input(ds, "features").shape[1], 8)
        self.assertEqual(build_input(ds, "features_p300").shape[1], 3)        # 2 p300 + Midline
        self.assertEqual(build_input(ds, "features_p300_power").shape[1], 5)  # + 2 power

    def test_erp_bins_are_50ms_channel_major_means(self):
        ds = make_dataset()
        out = erp_bins(ds.epochs, ds.times, 50.0)
        self.assertEqual(out.shape, (len(ds.y), 4 * 20))
        np.testing.assert_allclose(out[0, 0], ds.epochs[0, 0, (ds.times >= 0) & (ds.times < 0.05)].mean(), rtol=1e-5)
        np.testing.assert_allclose(out[0, 20], ds.epochs[0, 1, (ds.times >= 0) & (ds.times < 0.05)].mean(), rtol=1e-5)

    def test_epochs_input_is_float32_and_unknown_kind_rejected(self):
        ds = make_dataset()
        self.assertEqual(build_input(ds, "epochs").dtype, np.float32)
        with self.assertRaises(ValueError):
            build_input(ds, "wavelets_only")


if __name__ == "__main__":
    unittest.main()
