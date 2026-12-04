import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.common import load_config
from src.cv import RunSpec, run_cv
from src.explain import explain_run
from src.explain_ml import activation_pattern
from src.xai_metrics import alignment_metrics
from tests.synthetic import make_dataset, write_artifacts


class ExplainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        cls.config = load_config()
        cls.config["tuning"]["enabled"] = False
        cls.config["seeds"]["n"] = 1
        cls.config["paths"]["artifacts"] = str(cls.root)
        cls.config["training"]["cv_folds"] = 3
        cls.config["deep_learning"]["max_epochs"] = 2
        cls.ds = make_dataset()
        write_artifacts(cls.ds, cls.root)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_haufe_pattern_recovers_planted_direction(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(500, 5))
        s = x[:, 2] * 3 + rng.normal(size=500) * 0.1
        self.assertEqual(int(np.argmax(np.abs(activation_pattern(x, s)))), 2)

    def test_alignment_metrics_perfect_for_identical_maps(self):
        ref = np.abs(np.random.default_rng(1).normal(size=(4, 251)))
        m = alignment_metrics(ref, ref, np.arange(251) / 250)
        self.assertAlmostEqual(m["spearman_r"], 1.0)
        self.assertAlmostEqual(m["cosine"], 1.0)
        self.assertEqual(set(m), {"spearman_r", "pearson_r", "cosine", "p300_enrichment"})

    def test_alignment_p300_enrichment_is_ratio_of_window_mean_to_overall_mean(self):
        times = np.arange(251) / 250
        attr = np.zeros((2, 251))
        attr[:, (times >= 0.3) & (times <= 0.6)] = -1.0  # sign is ignored
        m = alignment_metrics(attr, np.abs(attr), times)
        in_window = ((times >= 0.3) & (times <= 0.6)).mean()
        self.assertAlmostEqual(m["p300_enrichment"], 1.0 / in_window)

    def test_explain_erp_lda_run_peaks_on_pz(self):
        run_cv(self.config, self.ds, RunSpec("lda", "erp_bins"), device="cpu")
        summary = explain_run(self.config, "lda__erp_bins", device="cpu")
        self.assertEqual(summary["top_channels"][0], "Pz")
        self.assertEqual(len(summary["top_channels"]), 4)  # synthetic has only 4 channels
        self.assertIn("spearman_r", summary["alignment"])
        xai = self.root / "runs" / "lda__erp_bins" / "xai"
        self.assertEqual(json.loads((xai / "xai_summary.json").read_text())["top_channels"][0], "Pz")
        self.assertTrue(list(xai.glob("*.png")))

    def test_explain_eegnet_run_writes_summary(self):
        run_cv(self.config, self.ds, RunSpec("eegnet"), device="cpu")
        summary = explain_run(self.config, "eegnet", device="cpu")
        self.assertIn("integrated_gradients", summary)
        self.assertIn("faithfulness", summary)
        self.assertIn("occlusion", summary)
        self.assertIn("cosine", summary["alignment"])
        self.assertEqual(len(summary["top_channels"]), 4)
        xai = self.root / "runs" / "eegnet" / "xai"
        self.assertTrue((xai / "xai_summary.json").is_file())
        self.assertTrue((xai / "xai_attribution_map.png").is_file())
        self.assertTrue((xai / "xai_occlusion.png").is_file())

    def test_integrated_gradients_completeness_for_linear_model(self):
        import torch

        from src.dl.explain import integrated_gradients

        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(2 * 5, 1), torch.nn.Flatten(0))
        x = np.random.default_rng(0).normal(size=(3, 2, 5)).astype(np.float32)
        attr = integrated_gradients(model, x, steps=8)
        self.assertEqual(attr.shape, x.shape)
        with torch.no_grad():
            delta = model(torch.from_numpy(x)) - model(torch.zeros_like(torch.from_numpy(x)))
        np.testing.assert_allclose(attr.reshape(3, -1).sum(axis=1), delta.numpy(), rtol=1e-4, atol=1e-5)

    def test_features_run_is_rejected_and_missing_run_raises(self):
        run_cv(self.config, self.ds, RunSpec("lda"), device="cpu")
        with self.assertRaises(ValueError):
            explain_run(self.config, "lda", device="cpu")
        with self.assertRaises(FileNotFoundError):
            explain_run(self.config, "no_such_run", device="cpu")


if __name__ == "__main__":
    unittest.main()
