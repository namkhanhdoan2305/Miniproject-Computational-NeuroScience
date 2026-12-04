import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.common import load_config
from src.data import build_input
from src.dl.estimator import TorchEstimator, seed_everything
from src.models.registry import get_spec
from tests.synthetic import make_dataset


class TorchEstimatorTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.config["tuning"]["enabled"] = False
        self.config["seeds"]["n"] = 1
        self.config["deep_learning"].update(max_epochs=3, patience=2, batch_size=32)
        self.ds = make_dataset()
        tr = np.isin(self.ds.groups, np.unique(self.ds.groups)[:4])
        self.tr, self.va = tr, ~tr
        seed_everything(0)

    def test_eegnet_fits_scores_and_records_history(self):
        x = build_input(self.ds, "epochs")
        est = get_spec("eegnet").build(self.config, "cpu").fit(
            x[self.tr], self.ds.y[self.tr], x[self.va], self.ds.y[self.va])
        s = est.score(x[self.va])
        self.assertTrue(((s >= 0) & (s <= 1)).all())
        self.assertLessEqual(len(est.history), 3)
        self.assertGreater(est.n_params, 0)
        self.assertEqual(list(est.history.columns), ["epoch", "train_loss", "val_loss", "val_ap", "lr"])
        self.assertEqual(est.default_threshold, 0.5)

    def test_save_load_roundtrip_gives_identical_scores(self):
        x = build_input(self.ds, "features")
        est = get_spec("mlp").build(self.config, "cpu").fit(
            x[self.tr], self.ds.y[self.tr], x[self.va], self.ds.y[self.va])
        with tempfile.TemporaryDirectory() as d:
            est.save(Path(d) / "m.pt")
            again = TorchEstimator.load(Path(d) / "m.pt", self.config, "cpu")
            import torch
            ckpt = torch.load(Path(d) / "m.pt", map_location="cpu", weights_only=False)
        self.assertEqual(set(ckpt), {"key", "state_dict", "arch_kwargs", "input_shape",
                                     "norm_mean", "norm_std", "best_epoch", "n_params"})
        np.testing.assert_allclose(est.score(x), again.score(x), rtol=1e-5)

    def test_load_uses_checkpoint_architecture_not_current_config(self):
        import copy
        self.config["deep_learning"]["eegnet"]["kern_length"] = 64
        x = build_input(self.ds, "epochs")
        est = get_spec("eegnet").build(self.config, "cpu").fit(
            x[self.tr], self.ds.y[self.tr], x[self.va], self.ds.y[self.va])
        other = copy.deepcopy(self.config)
        other["deep_learning"]["eegnet"]["kern_length"] = 125
        with tempfile.TemporaryDirectory() as d:
            est.save(Path(d) / "m.pt")
            again = TorchEstimator.load(Path(d) / "m.pt", other, "cpu")
        self.assertEqual(again.arch_kwargs["kern_length"], 64)
        np.testing.assert_allclose(est.score(x), again.score(x), rtol=1e-5)

    def test_fit_without_validation_is_rejected(self):
        x = build_input(self.ds, "features")
        with self.assertRaises(ValueError):
            get_spec("mlp").build(self.config, "cpu").fit(x, self.ds.y, None, None)

    def test_registry_has_dl_specs(self):
        for key, inputs in [("mlp", "features"), ("eegnet", "epochs"),
                            ("eegnet_attention", "epochs"), ("shallow_convnet", "epochs")]:
            spec = get_spec(key)
            self.assertEqual(spec.family, "DL")
            self.assertEqual(spec.default_input, inputs)


if __name__ == "__main__":
    unittest.main()
