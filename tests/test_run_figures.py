import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.common import load_config
from src.cv import RunSpec, run_cv
from src.notebook import show_algorithm, show_algorithms_overview
from src.run_figures import algorithm_runs, best_run_per_algorithm, make_run_figures, run
from tests.synthetic import make_dataset, write_artifacts


class RunFigureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        config = load_config()
        config["tuning"]["enabled"] = False
        config["seeds"]["n"] = 2
        config["paths"]["artifacts"] = str(cls.root)
        config["training"]["cv_folds"] = 3
        config["training"]["rf_estimators"] = 10
        config["deep_learning"]["max_epochs"] = 2
        ds = make_dataset()
        write_artifacts(ds, cls.root)
        for spec in (RunSpec("lda"), RunSpec("lda", "erp_bins"), RunSpec("random_forest"), RunSpec("eegnet")):
            run_cv(config, ds, spec, device="cpu")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_ml_run_gets_performance_and_subject_figures(self):
        paths = make_run_figures(self.root / "runs" / "random_forest", overwrite=True)
        self.assertEqual([p.name for p in paths], ["performance.png", "per_subject.png"])
        self.assertTrue(all(p.stat().st_size > 10_000 for p in paths))

    def test_dl_run_also_gets_learning_curves(self):
        paths = make_run_figures(self.root / "runs" / "eegnet", overwrite=True)
        self.assertIn("learning_curves.png", [p.name for p in paths])
        self.assertTrue(all(p.exists() for p in paths))

    def test_algorithm_runs_and_best_run_use_finished_runs_only(self):
        self.assertEqual(algorithm_runs(self.root, "lda"), ["lda", "lda__erp_bins"])
        self.assertEqual(algorithm_runs(self.root, "svm"), [])
        best = best_run_per_algorithm(self.root)
        self.assertEqual(set(best), {"lda", "random_forest", "eegnet"})
        self.assertIn(best["lda"], ("lda", "lda__erp_bins"))

    def test_cli_run_writes_overview(self):
        run(self.root)
        self.assertTrue((self.root / "comparison" / "algorithms_overview.png").exists())
        self.assertTrue((self.root / "runs" / "lda__erp_bins" / "figures" / "per_subject.png").exists())

    def test_comparison_figures_from_saved_outputs(self):
        import pandas as pd

        from src.run_figures import make_comparison_figures
        (self.root / "comparison").mkdir(exist_ok=True)
        pd.DataFrame({"run_a": ["lda"] * 2, "run_b": ["eegnet"] * 2, "metric": ["f1_tuned", "roc_auc"],
                      "p_holm": [0.01, 0.02]}).to_csv(self.root / "comparison" / "wilcoxon.csv", index=False)
        made = make_comparison_figures(self.root)
        self.assertEqual(set(made), {"roc_pr", "confusion", "scatter", "training", "spatial_filters"})
        self.assertTrue(all(p.stat().st_size > 10_000 for p in made.values()))

    def test_notebook_helpers_display_tables_and_figures(self):
        with patch("IPython.display.display") as d, patch("IPython.display.Image") as img:
            show_algorithm(self.root, "lda")
            show_algorithm(self.root, "svm")  # nothing finished: prints, does not raise
            show_algorithms_overview(self.root)
        self.assertEqual(img.call_count, 2 * 2 + 1)
        self.assertGreater(d.call_count, 5)


if __name__ == "__main__":
    unittest.main()
