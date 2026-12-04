import unittest

import numpy as np
from sklearn.metrics import roc_auc_score

from src.common import load_config
from src.data import build_input
from src.models.registry import MODEL_SPECS, get_spec
from tests.synthetic import make_dataset


class EstimatorTests(unittest.TestCase):
    def test_every_ml_model_fits_and_scores_synthetic_inputs(self):
        ds = make_dataset()
        config = load_config()
        config["training"]["rf_estimators"] = 20
        for key in ("lda", "svm", "random_forest", "logistic_regression", "xdawn_riemann"):
            spec = get_spec(key)
            x = build_input(ds, spec.default_input if key != "xdawn_riemann" else "epochs")
            est = spec.build(config, "cpu").fit(x, ds.y)
            s = est.score(x)
            self.assertEqual(s.shape, (len(ds.y),))
            self.assertTrue(np.isfinite(s).all())
            self.assertEqual(s.dtype, np.float64)
            self.assertGreater(roc_auc_score(ds.y, s), 0.6, key)

    def test_default_threshold_matches_score_type(self):
        ds = make_dataset()
        config = load_config()
        config["training"]["rf_estimators"] = 20
        x = build_input(ds, "features")
        self.assertEqual(get_spec("lda").build(config, "cpu").fit(x, ds.y).default_threshold, 0.0)
        self.assertEqual(get_spec("random_forest").build(config, "cpu").fit(x, ds.y).default_threshold, 0.5)

    def test_get_spec_unknown_key_lists_valid_keys(self):
        with self.assertRaises(KeyError) as cm:
            get_spec("nope")
        self.assertIn("lda", str(cm.exception))
        self.assertEqual(MODEL_SPECS["xdawn_riemann"].accepts, ("epochs",))


if __name__ == "__main__":
    unittest.main()
