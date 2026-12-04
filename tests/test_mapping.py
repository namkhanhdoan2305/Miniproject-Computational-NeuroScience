import tempfile
import unittest
from pathlib import Path

from src.common import load_config
from src.mapping import cluster_test
from src.mapping import run as mapping_run
from tests.synthetic import make_dataset, write_artifacts


class MappingTests(unittest.TestCase):
    def test_cluster_test_finds_planted_pz_effect_around_400ms(self):
        ds = make_dataset(n_subjects=10)
        df = cluster_test(ds.epochs * 1e-6, ds.y, ds.groups, ds.channels, ds.sfreq, ds.times, n_permutations=200)
        sig = df[df.p_value < 0.05]
        self.assertFalse(sig.empty)
        self.assertIn("Pz", sig.iloc[0].channels)
        self.assertLess(sig.iloc[0].t_start_ms, 400)
        self.assertGreater(sig.iloc[0].t_end_ms, 400)

    def test_run_writes_mapping_and_descriptive_figures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_artifacts(make_dataset(), root)
            config = load_config()
            config["paths"]["artifacts"] = str(root)
            config["mapping"]["cluster_permutations"] = 20
            config["visualization"] = {"channels": ["Fz"], "distribution_features": ["p300_mean_uv", "spectral_entropy"]}
            mapping_run(config)
            for name in ("dataset_overview.png", "processed_trial_examples.png", "grand_average_erp.png",
                         "feature_distributions.png", "mapping/group_topography.png", "mapping/cluster_test.png"):
                self.assertTrue((root / name).exists(), name)


if __name__ == "__main__":
    unittest.main()
