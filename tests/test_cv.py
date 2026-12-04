import dataclasses
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import load_config
from src.cv import THRESHOLD_METRICS, RunSpec, load_or_create_splits, run_cv
from tests.synthetic import make_dataset


class CVTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.config = load_config()
        self.config["tuning"]["enabled"] = False
        self.config["paths"]["artifacts"] = str(self.root)
        self.config["training"]["cv_folds"] = 3
        self.config["training"]["rf_estimators"] = 20
        self.config["deep_learning"]["max_epochs"] = 2
        self.ds = make_dataset()

    def test_outputs_have_fixed_schema_and_every_trial_scored_once(self):
        summary = run_cv(self.config, self.ds, RunSpec("lda"), device="cpu")
        run = self.root / "runs" / "lda"
        oof = pd.read_csv(run / "oof_predictions.csv")
        self.assertEqual(sorted(oof.trial_index), list(range(len(self.ds.y))))
        self.assertListEqual(list(oof.columns), ["trial_index", "subject", "fold", "y_true", "score", "y_pred", "y_pred_tuned"])
        for m in THRESHOLD_METRICS:
            self.assertIn(f"{m}_tuned_mean", summary.columns)
        for c in ("inner_val_ap_mean", "inner_train_f1_tuned_mean", "threshold_tuned_mean", "roc_auc_mean"):
            self.assertIn(c, summary.columns)

    def test_tuned_threshold_does_not_depend_on_outer_test_labels(self):
        run_cv(self.config, self.ds, RunSpec("lda"), device="cpu", overwrite=True)
        folds_a = pd.read_csv(self.root / "runs/lda/metrics_per_fold.csv")
        _, test = load_or_create_splits(self.config, self.ds)[0]
        y = self.ds.y.copy()
        y[test] = 1 - y[test]
        run_cv(self.config, dataclasses.replace(self.ds, y=y), RunSpec("lda"), device="cpu", overwrite=True)
        folds_b = pd.read_csv(self.root / "runs/lda/metrics_per_fold.csv")
        self.assertAlmostEqual(folds_a.threshold_tuned[0], folds_b.threshold_tuned[0])

    def test_resume_skips_matching_run_and_reruns_when_config_changes(self):
        run_cv(self.config, self.ds, RunSpec("lda"), device="cpu")
        stamp = (self.root / "runs/lda/done.json").stat().st_mtime_ns
        run_cv(self.config, self.ds, RunSpec("lda"), device="cpu")
        self.assertEqual(stamp, (self.root / "runs/lda/done.json").stat().st_mtime_ns)
        self.config["training"]["lda_priors"] = [0.4, 0.6]
        run_cv(self.config, self.ds, RunSpec("lda"), device="cpu")
        self.assertNotEqual(stamp, (self.root / "runs/lda/done.json").stat().st_mtime_ns)

    def test_resume_reruns_when_val_fraction_changes_for_ml(self):
        run_cv(self.config, self.ds, RunSpec("lda"), device="cpu")
        stamp = (self.root / "runs/lda/done.json").stat().st_mtime_ns
        self.config["deep_learning"]["val_fraction"] = 0.4
        run_cv(self.config, self.ds, RunSpec("lda"), device="cpu")
        self.assertNotEqual(stamp, (self.root / "runs/lda/done.json").stat().st_mtime_ns)

    def test_resume_reruns_when_preprocessing_changes_but_not_runtime_keys(self):
        run_cv(self.config, self.ds, RunSpec("lda"), device="cpu")
        stamp = (self.root / "runs/lda/done.json").stat().st_mtime_ns
        self.config["training"]["n_jobs"] = 7
        self.config["training"]["save_fold_models"] = not self.config["training"].get("save_fold_models", True)
        run_cv(self.config, self.ds, RunSpec("lda"), device="cpu")
        self.assertEqual(stamp, (self.root / "runs/lda/done.json").stat().st_mtime_ns)
        self.config["preprocessing"]["l_freq"] = 1.0
        run_cv(self.config, self.ds, RunSpec("lda"), device="cpu")
        self.assertNotEqual(stamp, (self.root / "runs/lda/done.json").stat().st_mtime_ns)

    def test_resume_reruns_when_dataset_changes(self):
        run_cv(self.config, self.ds, RunSpec("lda"), device="cpu")
        stamp = (self.root / "runs/lda/done.json").stat().st_mtime_ns
        y = self.ds.y.copy()
        y[0] = 1 - y[0]
        run_cv(self.config, dataclasses.replace(self.ds, y=y), RunSpec("lda"), device="cpu")
        self.assertNotEqual(stamp, (self.root / "runs/lda/done.json").stat().st_mtime_ns)

    def test_dl_run_saves_fold_models_and_history(self):
        run_cv(self.config, self.ds, RunSpec("eegnet", align="ea"), device="cpu")
        run = self.root / "runs" / "eegnet__ea"
        self.assertEqual(len(list((run / "models").glob("fold*.pt"))), 3)
        self.assertTrue((run / "history.csv").exists())

    def _tuned_config(self, grid):
        self.config["tuning"]["enabled"] = True
        self.config["tuning"]["grids"]["logistic_regression"] = grid
        return self.config

    def test_tuning_picks_candidate_with_best_inner_val_ap_in_every_fold(self):
        cands = [{"training": {"logistic_c": 1e-6}}, {"training": {"logistic_c": 1.0}}]
        aps = []
        for cand in cands:  # inner-val AP of each candidate run on its own (single-candidate grid)
            run_cv(self._tuned_config([cand]), self.ds, RunSpec("logistic_regression"), device="cpu", overwrite=True)
            aps.append(pd.read_csv(self.root / "runs/logistic_regression/metrics_per_fold.csv").inner_val_ap.to_numpy())
        self.assertTrue((aps[0] != aps[1]).all())
        run_cv(self._tuned_config(cands), self.ds, RunSpec("logistic_regression"), device="cpu")
        folds = pd.read_csv(self.root / "runs/logistic_regression/metrics_per_fold.csv")
        self.assertTrue((folds.n_candidates == 2).all())
        expected = [json.dumps(cands[int(aps[1][i] > aps[0][i])], sort_keys=True) for i in range(len(folds))]
        self.assertListEqual(list(folds.params), expected)
        self.assertTrue(np.allclose(folds.inner_val_ap, np.maximum(aps[0], aps[1])))

    def test_tuning_disabled_gives_single_base_candidate(self):
        run_cv(self.config, self.ds, RunSpec("logistic_regression"), device="cpu")
        folds = pd.read_csv(self.root / "runs/logistic_regression/metrics_per_fold.csv")
        self.assertTrue((folds.n_candidates == 1).all())
        self.assertTrue((folds.params == "{}").all())

    def test_grid_change_reruns_only_that_model(self):
        grid = [{"training": {"logistic_c": 0.1}}, {"training": {"logistic_c": 1.0}}]
        run_cv(self._tuned_config(grid), self.ds, RunSpec("logistic_regression"), device="cpu")
        run_cv(self.config, self.ds, RunSpec("lda"), device="cpu")
        lr, lda = (self.root / f"runs/{m}/done.json" for m in ("logistic_regression", "lda"))
        stamps = lr.stat().st_mtime_ns, lda.stat().st_mtime_ns
        self.config["tuning"]["grids"]["svm"] = [{"training": {"svm_c": 5.0}}]  # unrelated model
        self.config["tuning"]["grids"]["lda"] = [{}]
        run_cv(self.config, self.ds, RunSpec("logistic_regression"), device="cpu")
        self.assertEqual(stamps[0], lr.stat().st_mtime_ns)
        self.config["tuning"]["grids"]["logistic_regression"] = grid[:1]
        run_cv(self.config, self.ds, RunSpec("logistic_regression"), device="cpu")
        self.assertNotEqual(stamps[0], lr.stat().st_mtime_ns)

    def test_yaml_grid_anchors_and_deep_merge_do_not_alias(self):
        from src.common import deep_merge, model_grid
        cfg = load_config()
        a, b = model_grid(cfg, "mlp"), model_grid(cfg, "eegnet")
        self.assertEqual(len(a), 4)
        a[0]["deep_learning"]["dropout"] = 99
        self.assertNotEqual(b[0]["deep_learning"]["dropout"], 99)
        self.assertNotEqual(model_grid(cfg, "mlp")[0]["deep_learning"]["dropout"], 99)
        merged = deep_merge(cfg, b[1])
        self.assertEqual(merged["deep_learning"]["dropout"], 0.5)
        self.assertEqual(cfg["deep_learning"]["dropout"], 0.25)
        self.assertEqual(model_grid(cfg, "lda"), [{}])

    def test_saved_splits_mismatch_is_rejected(self):
        load_or_create_splits(self.config, self.ds)
        path = self.root / "cv_splits.json"
        data = json.loads(path.read_text())
        data[0]["test_subjects"], data[1]["test_subjects"] = data[1]["test_subjects"], data[0]["test_subjects"]
        path.write_text(json.dumps(data))
        with self.assertRaises(RuntimeError):
            load_or_create_splits(self.config, self.ds)

    def test_run_id_and_validation(self):
        self.assertEqual(RunSpec("lda", "erp_bins", "ea").run_id, "lda__erp_bins__ea")
        self.assertEqual(RunSpec("lda", "features").run_id, "lda")
        with self.assertRaises(ValueError):
            RunSpec("eegnet", "features").validate()
        with self.assertRaises(ValueError):
            RunSpec("svm", "features", "ea").validate()


if __name__ == "__main__":
    unittest.main()
