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
        self.config["seeds"]["n"] = 1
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
        self.assertListEqual(list(oof.columns), ["trial_index", "subject", "fold", "seed", "y_true", "score", "y_pred",
                                                 "y_pred_tuned", "y_pred_subjnorm"])
        for m in THRESHOLD_METRICS:
            self.assertIn(f"{m}_tuned_mean", summary.columns)
            self.assertIn(f"{m}_subjnorm_mean", summary.columns)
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
        self.config["training"]["device"] = "cpu"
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

    def test_dl_multi_seed_tuned_run_outputs(self):
        self.config["seeds"]["n"] = 2
        self.config["tuning"]["enabled"] = True
        self.config["tuning"]["grids"]["eegnet"] = [{"deep_learning": {"max_epochs": 1}},
                                                    {"deep_learning": {"max_epochs": 2}}]
        self.config["deep_learning"].update(max_epochs=2, patience=2)
        summary = run_cv(self.config, self.ds, RunSpec("eegnet"), device="cpu")
        run = self.root / "runs" / "eegnet"
        self.assertEqual(sorted(p.name for p in (run / "models").glob("*.pt")), ["fold1.pt", "fold2.pt", "fold3.pt"])
        self.assertEqual(set(pd.read_csv(run / "history.csv").seed), {0, 1})
        folds = pd.read_csv(run / "metrics_per_fold.csv")
        self.assertEqual(len(folds), 6)
        self.assertTrue((folds[folds.seed == 0].n_candidates == 2).all())
        self.assertTrue((folds[folds.seed == 1].n_candidates == 1).all())
        seed0 = folds[folds.seed == 0]
        self.assertAlmostEqual(float(summary.inner_val_ap_select_mean[0]), seed0.inner_val_ap.mean())
        self.assertAlmostEqual(float(summary.fit_seconds_mean[0]), folds.fit_seconds.sum() / 3)

    def test_toggling_tuning_does_not_rerun_lda(self):
        run_cv(self.config, self.ds, RunSpec("lda"), device="cpu")
        done = self.root / "runs/lda/done.json"
        stamp = done.stat().st_mtime_ns
        self.config["tuning"]["enabled"] = True
        run_cv(self.config, self.ds, RunSpec("lda"), device="cpu")
        self.assertEqual(stamp, done.stat().st_mtime_ns)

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


class SeedTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.config = load_config()
        self.config["tuning"]["enabled"] = False
        self.config["seeds"]["n"] = 2
        self.config["paths"]["artifacts"] = str(self.root)
        self.config["training"]["cv_folds"] = 3
        self.config["training"]["rf_estimators"] = 20
        self.ds = make_dataset()

    def test_stochastic_model_repeats_over_seeds(self):
        summary = run_cv(self.config, self.ds, RunSpec("random_forest"), device="cpu")
        run = self.root / "runs/random_forest"
        folds = pd.read_csv(run / "metrics_per_fold.csv")
        self.assertEqual(len(folds), 6)
        self.assertEqual(set(folds.seed), {0, 1})
        self.assertEqual(int(summary.n_seeds[0]), 2)
        self.assertTrue(np.isfinite(summary.f1_tuned_seed_std[0]))
        self.assertNotIn("seed_mean", summary.columns)
        subjects = pd.read_csv(run / "metrics_per_subject.csv")
        self.assertEqual(len(subjects), len(np.unique(self.ds.groups)))
        self.assertListEqual(list(subjects.columns[:4]), ["subject", "fold", "n_trials", "n_target"])
        oof = pd.read_csv(run / "oof_predictions.csv")
        self.assertEqual(set(oof.seed), {0, 1})
        self.assertEqual(len(oof), 2 * len(self.ds.y))

    def test_deterministic_model_ignores_seeds(self):
        summary = run_cv(self.config, self.ds, RunSpec("lda"), device="cpu")
        self.assertEqual(int(summary.n_seeds[0]), 1)
        self.assertTrue(np.isnan(summary.f1_tuned_seed_std[0]))
        self.assertEqual(len(pd.read_csv(self.root / "runs/lda/metrics_per_fold.csv")), 3)

    def test_changing_seeds_reruns_only_stochastic_models(self):
        run_cv(self.config, self.ds, RunSpec("random_forest"), device="cpu")
        run_cv(self.config, self.ds, RunSpec("lda"), device="cpu")
        stamps = [(self.root / f"runs/{m}/done.json").stat().st_mtime_ns for m in ("random_forest", "lda")]
        self.config["seeds"]["n"] = 3
        run_cv(self.config, self.ds, RunSpec("random_forest"), device="cpu")
        run_cv(self.config, self.ds, RunSpec("lda"), device="cpu")
        new = [(self.root / f"runs/{m}/done.json").stat().st_mtime_ns for m in ("random_forest", "lda")]
        self.assertNotEqual(stamps[0], new[0])
        self.assertEqual(stamps[1], new[1])

    def test_seeds_reuse_choice_and_keep_inner_split(self):
        from unittest import mock
        from src import cv
        from src.models.registry import get_spec
        self.config["tuning"]["enabled"] = True
        self.config["tuning"]["grids"]["random_forest"] = [{"training": {"rf_min_samples_leaf": 1}},
                                                           {"training": {"rf_min_samples_leaf": 10}}]
        splits_seen, offsets = [], []
        real_split = cv.split_inner_subjects
        real_fit = cv._fit_candidate

        def spy_split(*a, **kw):
            out = real_split(*a, **kw)
            splits_seen.append((a[-1], out[0].tolist(), out[1].tolist()))
            return out

        def spy_fit(*a, **kw):
            offsets.append(a[-1] if len(a) > 9 else kw.get("seed_offset"))
            return real_fit(*a, **kw)

        with mock.patch.object(cv, "split_inner_subjects", spy_split), mock.patch.object(cv, "_fit_candidate", spy_fit):
            run_cv(self.config, self.ds, RunSpec("random_forest"), device="cpu")
        folds = pd.read_csv(self.root / "runs/random_forest/metrics_per_fold.csv")
        for _, g in folds.groupby("fold"):
            self.assertEqual(g.params.nunique(), 1)
            self.assertListEqual(list(g.n_candidates), [2, 1])
        self.assertEqual(len(splits_seen), 6)
        for k in range(3):  # per fold, both seeds see the same inner split (base seed + k)
            self.assertEqual(splits_seen[2 * k], splits_seen[2 * k + 1])
        self.assertEqual(sorted(set(offsets)), [0, 1000])
        self.assertEqual(offsets.count(0), 6)  # 2 candidates x 3 folds
        self.assertEqual(offsets.count(1000), 3)


class FoldResumeTests(unittest.TestCase):
    """Per-(fold, seed) checkpoints: an interrupted run resumes at the next unfinished fold."""

    setUp = CVTests.setUp

    def test_interrupted_run_resumes_from_partial_results(self):
        import src.cv as cv
        real = cv._run_fold
        calls = []

        def flaky(*args, **kwargs):
            calls.append(args[5])  # fold index k
            if args[5] == 3 and len(calls) == 3:
                raise KeyboardInterrupt("simulated Colab disconnect")
            return real(*args, **kwargs)

        cv._run_fold = flaky
        self.addCleanup(setattr, cv, "_run_fold", real)
        with self.assertRaises(KeyboardInterrupt):
            run_cv(self.config, self.ds, RunSpec("lda"), device="cpu")
        partial = self.root / "runs/lda/partial"
        self.assertEqual(sorted(p.name for p in partial.glob("*.pkl")), ["fold1_seed0.pkl", "fold2_seed0.pkl"])
        calls.clear()
        resumed = run_cv(self.config, self.ds, RunSpec("lda"), device="cpu")
        self.assertEqual(calls, [3])  # folds 1-2 come from partial/, only fold 3 is fitted
        self.assertFalse(partial.exists())
        cv._run_fold = real
        fresh = run_cv(self.config, self.ds, RunSpec("lda"), device="cpu", overwrite=True)
        timing = [c for c in fresh.columns if c.startswith("fit_seconds")]
        pd.testing.assert_frame_equal(resumed.drop(columns=timing), fresh.drop(columns=timing))

    def test_partial_results_are_discarded_when_config_changes(self):
        import src.cv as cv
        real = cv._run_fold

        def stop_at_fold2(*args, **kwargs):
            if args[5] == 2:
                raise KeyboardInterrupt
            return real(*args, **kwargs)

        cv._run_fold = stop_at_fold2
        self.addCleanup(setattr, cv, "_run_fold", real)
        with self.assertRaises(KeyboardInterrupt):
            run_cv(self.config, self.ds, RunSpec("lda"), device="cpu")
        cv._run_fold = real
        self.config["training"]["lda_priors"] = [0.4, 0.6]
        calls = []
        cv._run_fold = lambda *a, **kw: (calls.append(a[5]), real(*a, **kw))[1]
        run_cv(self.config, self.ds, RunSpec("lda"), device="cpu")
        self.assertEqual(calls, [1, 2, 3])


class SvmBackendTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()

    def test_cpu_forces_sklearn_and_gpu_requires_cuml(self):
        from unittest import mock

        from sklearn.svm import SVC

        import src.models.svm as svm
        self.config["training"]["device"] = "cpu"
        self.assertEqual(svm.resolve_backend(self.config), "sklearn")
        self.assertIsInstance(svm.build(self.config), SVC)
        with mock.patch.object(svm, "cuml_available", return_value=False):
            self.config["training"]["device"] = "auto"
            self.assertEqual(svm.resolve_backend(self.config), "sklearn")
            self.config["training"]["device"] = "gpu"
            with self.assertRaises(RuntimeError):
                svm.resolve_backend(self.config)
        with mock.patch.object(svm, "cuml_available", return_value=True):
            self.config["training"]["device"] = "auto"
            self.assertEqual(svm.resolve_backend(self.config), "cuml")

    def test_cuml_backend_changes_svm_hash_but_sklearn_keeps_it(self):
        from unittest import mock

        import src.models.svm as svm
        from src.cv import config_hash
        ds = make_dataset()
        with tempfile.TemporaryDirectory() as tmp:
            self.config["paths"]["artifacts"] = tmp
            self.config["training"]["device"] = "auto"
            with mock.patch.object(svm, "cuml_available", return_value=False):
                sk_auto = config_hash(self.config, RunSpec("svm"), ds)
                lda_a = config_hash(self.config, RunSpec("lda"), ds)
            self.config["training"]["device"] = "cpu"
            self.assertEqual(sk_auto, config_hash(self.config, RunSpec("svm"), ds))  # device is runtime-only
            self.config["training"]["device"] = "auto"
            with mock.patch.object(svm, "cuml_available", return_value=True):
                self.assertNotEqual(sk_auto, config_hash(self.config, RunSpec("svm"), ds))
                self.assertEqual(lda_a, config_hash(self.config, RunSpec("lda"), ds))


class SubjectNormalizeTests(unittest.TestCase):
    def test_removes_subject_offset_and_scale_without_labels(self):
        from src.cv import subject_normalize
        rng = np.random.default_rng(0)
        base = rng.normal(size=200)
        groups = np.repeat(["a", "b"], 100)
        shifted = np.where(groups == "a", base, 5 + 3 * base)  # subject b: same ranking, other offset/scale
        z = subject_normalize(shifted, groups)
        za = subject_normalize(base[:100], groups[:100])
        zb = subject_normalize(base[100:], groups[100:])
        np.testing.assert_allclose(z, np.concatenate([za, zb]))
        for g in ("a", "b"):
            self.assertAlmostEqual(float(np.median(z[groups == g])), 0.0, places=12)

