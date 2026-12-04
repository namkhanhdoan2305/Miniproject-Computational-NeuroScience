import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.common import load_config
from src.cv import RunSpec
from src.experiments import ALL_RUNS, EXPERIMENTS
from src.run import run
from tests.synthetic import make_dataset, write_artifacts

ROOT = Path(__file__).resolve().parents[1]


class RunTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.config = load_config()
        self.config["tuning"]["enabled"] = False
        self.config["seeds"]["n"] = 1
        self.config["paths"]["artifacts"] = str(self.root)

    def test_experiment_catalogue_matches_spec(self):
        ids = [s.run_id for s in ALL_RUNS]
        self.assertEqual(len(ids), 20)
        self.assertEqual(len(set(ids)), 20)
        self.assertEqual([s.run_id for s in EXPERIMENTS["E1"]], ["lda", "svm", "random_forest", "logistic_regression"])
        self.assertEqual([s.run_id for s in EXPERIMENTS["E2"]], [
            "lda__features_p300", "lda__features_p300_power", "lda__erp_bins",
            "svm__features_p300", "svm__features_p300_power", "svm__erp_bins"])
        self.assertEqual([s.run_id for s in EXPERIMENTS["E3"]], ["lda__erp_bins__ea", "xdawn_riemann", "xdawn_riemann__ea"])
        self.assertEqual([s.run_id for s in EXPERIMENTS["E4a"]], ["mlp"])
        self.assertEqual([s.run_id for s in EXPERIMENTS["E4b"]], [
            "eegnet", "eegnet__ea", "shallow_convnet", "shallow_convnet__ea", "eegnet_attention", "eegnet_attention__ea"])
        for s in ALL_RUNS:
            s.validate()

    def test_invalid_combination_fails_before_any_training(self):
        with patch("src.run.run_cv") as fake:
            with self.assertRaises(ValueError):
                run(self.config, [RunSpec("lda"), RunSpec("svm", "features", "ea")])
            fake.assert_not_called()

    def test_cli_runs_one_model_on_synthetic_artifacts(self):
        write_artifacts(make_dataset(), self.root)
        subprocess.run([sys.executable, "-m", "src.run", "--model", "lda", "--input", "erp_bins",
                        "--artifacts", str(self.root), "--device", "cpu"], check=True, cwd=ROOT)
        self.assertTrue((self.root / "runs/lda__erp_bins/done.json").exists())


if __name__ == "__main__":
    unittest.main()
