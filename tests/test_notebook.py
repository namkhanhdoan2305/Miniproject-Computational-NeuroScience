import ast
import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import os

import pandas as pd

from src.notebook import (explain_run_ids, run_module, setup_environment, show_dataset_summary,
                          show_experiment, show_feature_summary, show_preprocessing, show_run)
from tests.synthetic import make_dataset, write_artifacts

NB = Path(__file__).resolve().parents[1] / "notebooks" / "main.ipynb"
VIET = "[àáảãạăắằẳẵặâấầẩẫậđèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵ]"


class NotebookTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def test_main_notebook_is_english_parses_and_has_required_sections(self):
        nb = json.loads(NB.read_text())
        heads = [c["source"][0] for c in nb["cells"] if c["cell_type"] == "markdown" and c["source"]]
        for tag in ("Data", "Preprocessing", "Feature", "Evaluation protocol", "Classical machine learning",
                    "Deep learning", "Comparison", "Explainability", "cluster"):
            self.assertTrue(any(tag in h for h in heads), tag)
        for c in nb["cells"]:
            if c["cell_type"] == "code":
                self.assertEqual(c["outputs"], [])
                self.assertIsNone(c["execution_count"])
                ast.parse("".join(l for l in c["source"] if not l.lstrip().startswith(("!", "%"))))
        text = json.dumps(nb, ensure_ascii=False)
        self.assertIsNone(re.search(VIET, text, re.I))
        self.assertNotIn('git", "-C', json.dumps(nb))

    def test_every_algorithm_has_its_own_train_and_results_cell(self):
        from src.run_figures import ALGORITHMS
        nb = json.loads(NB.read_text())
        sources = ["".join(c["source"]) for c in nb["cells"]]
        for algorithm in ALGORITHMS:
            cell = [s for s in sources if f'train_algorithm(ARTIFACTS, "{algorithm}")' in s]
            self.assertEqual(len(cell), 1, algorithm)
            self.assertIn(f'show_algorithm(ARTIFACTS, "{algorithm}")', cell[0])
            i = sources.index(cell[0])
            self.assertEqual(nb["cells"][i - 1]["cell_type"], "markdown", algorithm)  # described right above

    def test_every_step_runs_before_its_outputs_are_read(self):
        nb = json.loads(NB.read_text())
        code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]

        def first(text):
            return next(i for i, s in enumerate(code) if text in s)
        self.assertLessEqual(first("src.preprocess"), first("show_dataset_summary("))
        self.assertLessEqual(first("src.preprocess"), first("show_preprocessing("))
        self.assertLessEqual(first("src.features"), first("show_feature_summary("))
        self.assertLess(first("src.features"), first("train_algorithm("))
        self.assertLessEqual(first('"src.compare"'), first("show_experiment("))

    def test_markdown_is_about_methods_not_infrastructure(self):
        nb = json.loads(NB.read_text())
        text = " ".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown").lower()
        for word in ("gpu", "cuml", "kaggle", "colab", "parallel", "checkpoint"):
            self.assertNotIn(word, text)

    def test_train_algorithm_runs_every_catalogue_variant(self):
        from src.notebook import train_algorithm
        with patch("src.notebook.run_module") as run:
            train_algorithm(self.root, "lda")
        args = [c.args for c in run.call_args_list]
        self.assertEqual(len(args), 5)
        self.assertIn(("src.run", "--model", "lda", "--input", "erp_bins", "--align", "ea", "--device", "auto"), args)
        with self.assertRaises(KeyError):
            train_algorithm(self.root, "nope")

    def test_show_preprocessing_shows_before_after_figures_in_order(self):
        from src.notebook import show_preprocessing
        write_artifacts(make_dataset(), self.root)
        qc = self.root / "qc" / "sub-01" / "run1"
        qc.mkdir(parents=True)
        for name in ("psd_before_after.png", "raw_filtered_ica_traces.png", "notes.png"):
            (qc / name).write_bytes(b"x")
        with patch("IPython.display.display"), patch("IPython.display.Image") as img:
            show_preprocessing(self.root)
        shown = [Path(c.kwargs["filename"]).name for c in img.call_args_list]
        self.assertEqual(shown[:2], ["raw_filtered_ica_traces.png", "psd_before_after.png"])
        self.assertNotIn("notes.png", shown)

    def test_pack_results_keeps_results_and_skips_arrays(self):
        import zipfile

        from src.notebook import pack_results
        art = self.root / "artifacts"
        (art / "runs" / "r" / "partial").mkdir(parents=True)
        (art / "runs" / "r" / "metrics.csv").write_text("a\n1\n")
        (art / "runs" / "r" / "partial" / "fold1_seed0.pkl").write_bytes(b"x")
        (art / "epochs.npy").write_bytes(b"x" * 100)
        with patch("builtins.print"):
            target = pack_results(art)
        names = zipfile.ZipFile(target).namelist()
        self.assertEqual(names, ["artifacts/runs/r/metrics.csv"])

    def test_show_experiment_reads_comparison_table(self):
        (self.root / "comparison").mkdir()
        pd.DataFrame({"run_id": ["a"], "f1_mean": [.5], "f1_tuned_mean": [.6], "extra": [1]}).to_csv(
            self.root / "comparison" / "E1.csv", index=False)
        with patch("IPython.display.display") as d:
            show_experiment(self.root, "E1")
        d.assert_called()
        shown = [a.args[0] for a in d.call_args_list if isinstance(a.args[0], pd.DataFrame)]
        self.assertEqual(list(shown[0].columns), ["run_id", "f1_mean", "f1_tuned_mean"])

    def test_show_experiment_includes_seed_columns_next_to_metrics(self):
        (self.root / "comparison").mkdir()
        pd.DataFrame({"run_id": ["a"], "n_seeds": [3], "f1_mean": [.5], "f1_seed_std": [.01],
                      "f1_tuned_mean": [.6], "f1_tuned_seed_std": [.02], "extra": [1]}).to_csv(
            self.root / "comparison" / "E1.csv", index=False)
        with patch("IPython.display.display") as d:
            show_experiment(self.root, "E1")
        shown = [a.args[0] for a in d.call_args_list if isinstance(a.args[0], pd.DataFrame)]
        self.assertEqual(list(shown[0].columns), ["run_id", "n_seeds", "f1_mean", "f1_seed_std",
                                                  "f1_tuned_mean", "f1_tuned_seed_std"])

    def test_show_run_shows_tables_and_figures(self):
        run = self.root / "runs" / "r1"
        (run / "xai").mkdir(parents=True)
        pd.DataFrame({"f1_mean": [.5], "f1_tuned_mean": [.6]}).to_csv(run / "metrics.csv", index=False)
        pd.DataFrame({"fold": [0], "f1": [.5], "f1_tuned": [.6]}).to_csv(run / "metrics_per_fold.csv", index=False)
        (run / "roc.png").write_bytes(b"x")
        (run / "xai" / "ig.png").write_bytes(b"x")
        with patch("IPython.display.display") as d, patch("IPython.display.Image") as img:
            show_run(self.root, "r1")
        self.assertGreaterEqual(d.call_count, 4)
        self.assertEqual(img.call_count, 2)

    def test_run_module_streams_and_raises(self):
        with self.assertRaises(subprocess.CalledProcessError):
            run_module("src.does_not_exist", artifacts=self.root)

    def test_setup_environment_local(self):
        cwd = os.getcwd()
        self.addCleanup(os.chdir, cwd)
        os.chdir(self.root)
        with patch("src.notebook._in_kaggle", return_value=False):
            repo, art, raw = setup_environment("https://example.invalid/x.git")
        self.assertEqual(art, repo / "artifacts")
        self.assertEqual(raw, repo / "temp_raw")

    def test_setup_cell_bootstraps_before_importing_src(self):
        nb = json.loads(NB.read_text())
        cell = next("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code" and "setup_environment" in "".join(c["source"]))
        self.assertIn("git", cell)
        self.assertNotIn("pull", cell)
        self.assertLess(cell.index("os.chdir"), cell.index("from src.notebook import setup_environment"))
        self.assertLess(cell.index('"clone"'), cell.index("from src.notebook import setup_environment"))

    def test_summary_helpers_run_and_are_english(self):
        import contextlib
        import io
        write_artifacts(make_dataset(), self.root)
        buf = io.StringIO()
        with patch("IPython.display.display"), contextlib.redirect_stdout(buf):
            show_dataset_summary(self.root)
            show_preprocessing(self.root)
            show_feature_summary(self.root)
        out = buf.getvalue()
        self.assertIn("Subjects: 6", out)
        self.assertIn("No QC figures", out)
        self.assertIsNone(re.search(VIET, out, re.I))

    def test_explain_run_ids_picks_best_e4b_run_never_mlp(self):
        for r in ("lda__erp_bins", "eegnet", "mlp", "svm"):
            (self.root / "runs" / r).mkdir(parents=True)
            (self.root / "runs" / r / "done.json").write_text("{}")
        (self.root / "comparison").mkdir()
        pd.DataFrame({"run_id": ["svm", "eegnet", "mlp"], "family": ["ML", "DL", "DL"],
                      "inner_val_ap_mean": [.9, .5, .7]}).to_csv(self.root / "comparison" / "summary.csv", index=False)
        self.assertEqual(explain_run_ids(self.root), ["lda__erp_bins", "eegnet"])
        (self.root / "runs" / "eegnet" / "done.json").unlink()
        self.assertEqual(explain_run_ids(self.root), ["lda__erp_bins"])


if __name__ == "__main__":
    unittest.main()


class FeatureSeparabilityTests(unittest.TestCase):
    def test_auc_matches_sklearn_and_groups_are_named(self):
        import numpy as np
        from sklearn.metrics import roc_auc_score

        from src.notebook import feature_group, feature_separability
        rng = np.random.default_rng(0)
        x = rng.normal(size=(400, 3))
        y = (rng.random(400) < 0.2).astype(int)
        x[:, 1] += y
        names = ["a__p300_mean_uv", "b__log10_power_theta", "c__kurtosis"]
        table = feature_separability(x, y, names).set_index("feature")
        for j, n in enumerate(names):
            self.assertAlmostEqual(table.loc[n, "auc"], roc_auc_score(y, x[:, j]), places=10)
        self.assertEqual(feature_separability(x, y, names).feature[0], "b__log10_power_theta")
        self.assertEqual([feature_group(n) for n in names], ["P300 window", "band power", "statistical"])
