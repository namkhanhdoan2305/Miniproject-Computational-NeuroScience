import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.common import load_config
from src.compare import run as compare_run
from src.cv import RunSpec, run_cv
from src.data import build_input, load_dataset
from src.dl.estimator import TorchEstimator
from src.dl.models.eegnet_attention import EEGNetAttention
from src.models.registry import get_spec
from src.osl_analysis import rosner_gesd
from src.osl_analysis import run as osl_run
from src.run_figures import plot_tradeoffs_and_calibration
from tests.synthetic import make_dataset, write_artifacts


class OSLAndUpgradesTests(unittest.TestCase):
    def test_rosner_gesd_detects_extreme_outliers_only(self):
        rng = np.random.default_rng(7)
        x = rng.normal(0.0, 1.0, size=100)
        self.assertEqual(int(rosner_gesd(x, alpha=0.01, p_out=0.1).sum()), 0)
        x[10] = 25.0
        x[42] = -22.0
        flags = rosner_gesd(x, alpha=0.05, p_out=0.1, outlier_side=0)
        self.assertTrue(flags[10] and flags[42])
        self.assertLessEqual(int(flags.sum()), 4)

    def test_eegnet_attention_is_latency_sensitive_and_roundtrips(self):
        torch.manual_seed(0)
        net = EEGNetAttention(n_channels=4, n_samples=251, f1=8, d=2, f2=16, kern_length=64, dropout=0.0)
        net.eval()
        early = torch.zeros(1, 4, 251)
        late = torch.zeros(1, 4, 251)
        early[:, 2, 20:45] = 5.0
        late[:, 2, 100:125] = 5.0
        with torch.no_grad():
            out_early = float(net(early).item())
            out_late = float(net(late).item())
        self.assertNotAlmostEqual(out_early, out_late, places=4)
        self.assertIsNotNone(net.last_attention_weights)
        self.assertEqual(net.last_attention_weights.shape[0], 1)

        cfg = load_config()
        cfg["tuning"]["enabled"] = False
        cfg["seeds"]["n"] = 1
        cfg["deep_learning"].update(max_epochs=2, patience=2, batch_size=32)
        ds = make_dataset()
        x = build_input(ds, "epochs")
        tr = np.isin(ds.groups, np.unique(ds.groups)[:4])
        est = get_spec("eegnet_attention").build(cfg, "cpu").fit(x[tr], ds.y[tr], x[~tr], ds.y[~tr])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "attn.pt"
            est.save(p)
            loaded = TorchEstimator.load(p, cfg, "cpu")
        np.testing.assert_allclose(est.score(x[~tr]), loaded.score(x[~tr]), rtol=1e-5)

    def test_osl_analysis_and_inductive_tradeoffs_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = make_dataset(n_subjects=6, trials_per_subject=20)
            write_artifacts(ds, root)
            cfg = load_config()
            cfg["paths"]["artifacts"] = str(root)
            cfg["tuning"]["enabled"] = False
            cfg["seeds"]["n"] = 1
            cfg["training"]["cv_folds"] = 3
            cfg["deep_learning"]["max_epochs"] = 2

            summary = osl_run(cfg, n_states=3, n_epochs=2)
            self.assertEqual(summary["n_states"], 3)
            for fname in ("osl_gesd_qc.csv", "osl_gesd_qc.png", "osl_state_summary.csv",
                          "osl_state_topographies.png", "osl_evoked_state_dynamics.png", "osl_summary.json"):
                self.assertTrue((root / "osl" / fname).exists(), fname)

            ds_disk = load_dataset(cfg)
            for spec in (RunSpec("lda"), RunSpec("eegnet"), RunSpec("eegnet", align="ea")):
                run_cv(cfg, ds_disk, spec, device="cpu")
            compare_run(cfg)
            self.assertTrue((root / "comparison" / "wilcoxon_inductive.csv").exists())
            self.assertTrue((root / "comparison" / "tradeoffs.csv").exists())
            w_ind = pd.read_csv(root / "comparison" / "wilcoxon_inductive.csv")
            self.assertEqual(len(w_ind), 4)
            self.assertEqual(w_ind["run_b"].iloc[0], "eegnet")
            fig_path = plot_tradeoffs_and_calibration(root, root / "comparison" / "tradeoffs_and_calibration.png")
            self.assertIsNotNone(fig_path)
            self.assertTrue(fig_path.exists())


if __name__ == "__main__":
    unittest.main()
