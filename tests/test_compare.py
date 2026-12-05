import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import load_config
from src.compare import (EXPERIMENT_TABLES, WILCOXON_COLUMNS, bootstrap_ci, collect_runs, holm, paired_wilcoxon,
                         planned_contrasts, select_best)
from src.compare import run as compare_run
from src.cv import RunSpec, run_cv
from src.data import load_dataset
from tests.synthetic import make_dataset, write_artifacts


class CompareTests(unittest.TestCase):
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
        write_artifacts(make_dataset(), cls.root)
        ds = load_dataset(cls.config)  # collect_runs hashes against the on-disk dataset
        for spec in (RunSpec("lda"), RunSpec("mlp")):
            run_cv(cls.config, ds, spec, device="cpu")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_bootstrap_ci_brackets_the_subject_mean(self):
        rows = bootstrap_ci(self.root, "lda", n_boot=500)
        self.assertEqual({r["metric"] for r in rows} >= {"f1_tuned", "f1_subjnorm", "roc_auc"}, True)
        for r in rows:
            self.assertLessEqual(r["ci_low"], r["subject_mean"])
            self.assertGreaterEqual(r["ci_high"], r["subject_mean"])
        self.assertEqual(rows, bootstrap_ci(self.root, "lda", n_boot=500))  # seeded

    def test_planned_contrasts_skip_unfinished_pairs_and_holm_over_family(self):
        from unittest.mock import patch
        contrasts = (("lda", "mlp", "q1"), ("lda", "svm", "q2"))  # svm never ran
        with patch("src.compare.CONTRASTS", contrasts):
            table = planned_contrasts(self.root, {"lda", "mlp"})
        self.assertEqual(set(zip(table["run_a"], table["run_b"])), {("lda", "mlp")})
        self.assertEqual(len(table), 4)
        self.assertTrue((table["p_holm"].dropna() >= table["p_value"].dropna()).all())
        self.assertTrue(planned_contrasts(self.root, set()).empty)

    def test_collect_runs_only_finished_sorted_and_normalised(self):
        (self.root / "runs" / "unfinished").mkdir()
        self.addCleanup((self.root / "runs" / "unfinished").rmdir)
        s = collect_runs(self.root, self.config)
        self.assertEqual(list(s.run_id), ["lda", "mlp"])
        self.assertTrue(all(a == "" for a in s["align"]))

    def test_best_is_selected_by_inner_validation_not_test(self):
        s = collect_runs(self.root, self.config)
        s.loc[s.run_id == "lda", "f1_tuned_mean"] = 0.0
        s.loc[s.run_id == "lda", "inner_val_ap_mean"] = 1.0
        self.assertEqual(select_best(s, "ML"), "lda")

    def test_selection_score_preferred_with_fallback(self):
        s = collect_runs(self.root, self.config)
        s.loc[s.run_id == "lda", "inner_val_ap_mean"] = 0.1
        s["inner_val_ap_select_mean"] = float("nan")
        s.loc[s.run_id == "lda", "inner_val_ap_select_mean"] = 0.9
        self.assertEqual(select_best(s, "ML"), "lda")
        s2 = s.drop(columns="inner_val_ap_select_mean")  # older runs: falls back to inner_val_ap_mean
        self.assertEqual(select_best(s2, "ML"), "lda")
        extra = s[s.run_id == "lda"].assign(run_id="alt", inner_val_ap_mean=0.5, inner_val_ap_select_mean=0.2)
        both = pd.concat([s, extra], ignore_index=True)
        self.assertEqual(select_best(both, "ML"), "lda")  # select score 0.9 beats 0.2 (mean says alt)

    def test_stale_run_is_flagged_excluded_and_warned(self):
        done = self.root / "runs" / "mlp" / "done.json"
        original = done.read_text()
        self.addCleanup(done.write_text, original)
        info = json.loads(original)
        info["config_hash"] = "tampered"
        done.write_text(json.dumps(info))
        s = collect_runs(self.root, self.config)
        self.assertEqual(dict(zip(s.run_id, s.stale)), {"lda": False, "mlp": True})
        self.assertTrue(s.in_catalogue.all())
        s.loc[s.run_id == "mlp", "inner_val_ap_mean"] = 2.0
        with self.assertRaises(ValueError):
            select_best(s, "DL")
        with self.assertLogs("src.compare", level="WARNING") as logs:
            compare_run(self.config)
        self.assertTrue(any("mlp" in m for m in logs.output))
        out = self.root / "comparison"
        self.assertEqual(len(pd.read_csv(out / "summary.csv")), 2)
        self.assertFalse((out / "E4a.csv").exists() and "mlp" in set(pd.read_csv(out / "E4a.csv").run_id))
        self.assertEqual(len(pd.read_csv(out / "wilcoxon.csv")), 0)

    def test_wilcoxon_uses_paired_subjects(self):
        r = paired_wilcoxon(self.root, "lda", "mlp", "f1_tuned")
        self.assertEqual(r["n_subjects"], 6)
        self.assertLessEqual(r["wins_a"] + r["wins_b"], 6)
        self.assertEqual(set(r), {"run_a", "run_b", "metric", "mean_a", "mean_b", "mean_diff",
                                  "wins_b", "wins_a", "n_subjects", "p_value", "median_diff", "effect_size_rb"})

    def test_run_writes_all_tables(self):
        compare_run(self.config)
        out = self.root / "comparison"
        for name in ("summary.csv", "wilcoxon.csv", "E1.csv", "E2.csv", "E4a.csv", "f1_tuned_by_experiment.png"):
            self.assertTrue((out / name).exists(), name)
        self.assertFalse((out / "E4b.csv").exists())
        self.assertEqual(list(pd.read_csv(out / "E1.csv").run_id), ["lda"])
        self.assertEqual(list(pd.read_csv(out / "E4a.csv").run_id), ["mlp", "lda"])
        w = pd.read_csv(out / "wilcoxon.csv")
        self.assertEqual(list(w.metric), ["f1_tuned", "balanced_accuracy_tuned", "roc_auc", "average_precision"])
        for col in ("median_diff", "effect_size_rb", "p_holm"):
            self.assertIn(col, w.columns)
        self.assertTrue((w["p_holm"].dropna() >= w["p_value"].dropna()).all())

    def test_single_family_gives_empty_wilcoxon(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {**self.config, "paths": {**self.config["paths"], "artifacts": tmp}}
            write_artifacts(make_dataset(), Path(tmp))
            run_cv(cfg, load_dataset(cfg), RunSpec("lda"), device="cpu")
            with self.assertLogs("src.compare", level="WARNING"):
                compare_run(cfg)
            w = pd.read_csv(Path(tmp) / "comparison" / "wilcoxon.csv")
            self.assertEqual(len(w), 0)
            self.assertEqual(list(w.columns), WILCOXON_COLUMNS)

    def test_holm_known_vector(self):
        out = holm([0.01, 0.04, 0.03, float("nan")])
        np.testing.assert_allclose(out[:3], [0.03, 0.06, 0.06])
        self.assertTrue(np.isnan(out[3]))
        self.assertEqual(holm([0.9, 0.8]), [1.0, 1.0])

    def test_rank_biserial_extremes(self):
        with tempfile.TemporaryDirectory() as tmp:
            subj = list(range(6))
            for rid, vals in (("a", [0.1] * 6), ("up", [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]), ("down", [0.0, -0.1, -0.2, -0.3, -0.4, -0.5])):
                d = Path(tmp) / "runs" / rid
                d.mkdir(parents=True)
                pd.DataFrame({"subject": subj, "f1_tuned": vals}).to_csv(d / "metrics_per_subject.csv", index=False)
            self.assertEqual(paired_wilcoxon(Path(tmp), "a", "up", "f1_tuned")["effect_size_rb"], 1.0)
            self.assertEqual(paired_wilcoxon(Path(tmp), "a", "down", "f1_tuned")["effect_size_rb"], -1.0)
            self.assertAlmostEqual(paired_wilcoxon(Path(tmp), "a", "up", "f1_tuned")["median_diff"], 0.35)

    def test_experiment_tables_reference_runs(self):
        self.assertIn("lda", EXPERIMENT_TABLES["E2"])
        self.assertIn("lda__erp_bins", EXPERIMENT_TABLES["E3"])
        self.assertEqual(EXPERIMENT_TABLES["E4a"][0], "mlp")


if __name__ == "__main__":
    unittest.main()
