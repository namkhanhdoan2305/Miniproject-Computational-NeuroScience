"""Tests for fair thresholding, xDAWN+Riemannian, group mapping, DL modules, unified comparison, and notebook."""
from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.common import DEFAULT_CONFIG, load_config, write_json
from src.compare_all import run as compare_all_run
from src.features import run as features_run
from src.mapping import run as mapping_run
from src.models.xdawn_riemann import XdawnRiemannClassifier
from src.thresholding import slice_feature_window, split_inner_subjects, tune_threshold
from src.train_xdawn_riemann import train_xdawn_riemann
from src.training import train_one

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _make_synthetic_cohort(root: Path, n_subjects: int = 6, trials_per_sub: int = 24):
    """Create a synthetic multi-subject EEG cohort matching the real artifacts/ schema."""
    rng = np.random.default_rng(123)
    channels = np.array(["Fp1", "Fz", "Cz", "Pz", "C3", "C4", "O1", "O2"], dtype="<U8")
    sfreq = 250.0
    times = np.linspace(-0.2, 1.0, 301)
    p300_mask = (times >= 0.3) & (times <= 0.6)
    xs, ys, gs = [], [], []
    for s in range(1, n_subjects + 1):
        sub_id = f"sub-{s:02d}"
        y_sub = np.zeros(trials_per_sub, dtype=np.int8)
        y_sub[: max(4, trials_per_sub // 4)] = 1
        rng.shuffle(y_sub)
        x_sub = rng.normal(0.0, 5e-6, size=(trials_per_sub, len(channels), len(times))).astype(np.float32)
        # Inject realistic parietal P300 positivity on Target trials
        x_sub[np.ix_(y_sub == 1, [3], p300_mask)] += 8e-6
        x_sub[np.ix_(y_sub == 1, [2], p300_mask)] += 5e-6
        xs.append(x_sub)
        ys.append(y_sub)
        gs.append(np.full(trials_per_sub, sub_id, dtype="<U8"))
    X = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    groups = np.concatenate(gs, axis=0)
    np.save(root / "X.npy", X)
    np.save(root / "y.npy", y)
    np.save(root / "groups.npy", groups)
    np.save(root / "ch_names.npy", channels)
    np.save(root / "times.npy", times)
    write_json(root / "metadata.json", {
        "dataset_id": "synthetic-test-cohort-v1",
        "preprocessing_signature": "synthetic-preproc-v1",
        "shape": list(X.shape),
        "sfreq": sfreq,
        "units": "V",
        "subjects": [f"sub-{s:02d}" for s in range(1, n_subjects + 1)],
    })


class UpgradeWorkflowTests(unittest.TestCase):
    def test_fair_window_and_inner_subject_isolation(self):
        times = np.linspace(-0.2, 1.0, 301)
        x = np.zeros((20, 4, 301), dtype=np.float32)
        xw, tw = slice_feature_window(x, times, 250.0, [0.0, 1.0])
        self.assertEqual(xw.shape, (20, 4, 251))
        self.assertAlmostEqual(float(tw[0]), 0.0, places=6)
        self.assertAlmostEqual(float(tw[-1]), 1.0, places=6)

        groups = np.repeat([f"sub-{i:02d}" for i in range(1, 7)], 10)
        y = np.tile([0, 0, 0, 0, 1], 12)
        tr, val, val_subs = split_inner_subjects(groups, y, val_fraction=0.2, seed=42)
        self.assertEqual(set(groups[tr]) & set(groups[val]), set())
        self.assertEqual(set(np.unique(y[tr])), {0, 1})
        self.assertEqual(set(np.unique(y[val])), {0, 1})
        self.assertTrue(len(val_subs) >= 1)

        scores = np.where(y == 1, 0.85, 0.25)
        t, best_f1 = tune_threshold(y, scores, metric="f1")
        self.assertGreater(best_f1, 0.99)
        self.assertGreater(t, 0.25)

    def test_xdawn_mapping_and_unified_compare(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_synthetic_cohort(root, n_subjects=6, trials_per_sub=24)
            cfg = load_config(DEFAULT_CONFIG)
            cfg["paths"]["artifacts"] = str(root)
            cfg["training"]["cv_folds"] = 3
            cfg["training"]["diagnostics"]["enabled"] = False
            cfg["features"]["roi_channels"] = ["Fz", "Cz", "Pz"]
            cfg["xdawn"]["n_components"] = 2

            features_run(cfg)
            # Train 1 classic ML baseline + xDAWN+Riemannian
            train_one(cfg, "lda", device="cpu", overwrite=True)
            df_xdawn = train_xdawn_riemann(cfg, overwrite=True)
            self.assertGreater(float(df_xdawn["roc_auc_mean"].iloc[0]), 0.7)
            # Resume works without retraining
            df_xdawn_resumed = train_xdawn_riemann(cfg, resume=True)
            self.assertEqual(float(df_xdawn["f1_mean"].iloc[0]), float(df_xdawn_resumed["f1_mean"].iloc[0]))

            # Group brain activity mapping
            map_dir = mapping_run(cfg)
            self.assertTrue((map_dir / "group_topography.png").is_file())
            self.assertTrue((map_dir / "erp_channel_time_map.png").is_file())
            self.assertTrue((map_dir / "group_erp_diff.npy").is_file())

            # Unified compare_all works on ML-only too
            summary, report = compare_all_run(cfg, require_both=False)
            self.assertEqual(len(summary), 2)
            self.assertTrue((root / "comparison" / "ml_vs_dl_benchmark.csv").is_file())
            self.assertTrue((root / "comparison" / "ml_vs_dl_comparison.png").is_file())

            # If PyTorch is available, also verify DL models + compare_dl + explain_dl + full ML vs DL comparison
            if HAS_TORCH:
                from src.compare_dl import run as compare_dl_run
                from src.dl.explain import explain_dl_model
                from src.dl.training import train_dl_one

                cfg["deep_learning"]["max_epochs"] = 3
                cfg["deep_learning"]["patience"] = 2
                cfg["deep_learning"]["batch_size"] = 16
                for key in ("mlp", "eegnet", "eegnet_attention", "shallow_convnet"):
                    train_dl_one(cfg, key, device="cpu", overwrite=True)
                dl_sum = compare_dl_run(cfg)
                self.assertEqual(len(dl_sum), 4)
                xai = explain_dl_model(cfg, key="eegnet", device="cpu")
                self.assertIn("neurophysiological_alignment", xai)
                full_sum, full_rep = compare_all_run(cfg, require_both=True)
                self.assertEqual(len(full_sum), 6)
                self.assertTrue((root / "comparison" / "ml_vs_dl_wilcoxon.csv").is_file())
                self.assertTrue((root / "comparison" / "ml_vs_dl_subject_scatter.png").is_file())

    def test_all_dl_files_and_unified_notebook_parse_cleanly(self):
        repo = Path(__file__).resolve().parents[1]
        for rel in [
            "src/dl/__init__.py",
            "src/dl/training.py",
            "src/dl/explain.py",
            "src/dl/models/__init__.py",
            "src/dl/models/mlp.py",
            "src/dl/models/eegnet.py",
            "src/dl/models/eegnet_attention.py",
            "src/dl/models/shallow_convnet.py",
            "src/train_mlp.py",
            "src/train_eegnet.py",
            "src/train_eegnet_attention.py",
            "src/train_shallow_convnet.py",
            "src/train_dl.py",
            "src/compare_dl.py",
            "src/compare_all.py",
            "src/mapping.py",
            "src/explain_dl.py",
            "src/train_xdawn_riemann.py",
        ]:
            ast.parse((repo / rel).read_text(encoding="utf-8"), filename=rel)

        nb = json.loads((repo / "notebooks" / "unified_ml_dl_workflow.ipynb").read_text(encoding="utf-8"))
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 12)
        for idx, cell in enumerate(code_cells):
            ast.parse("".join(cell["source"]), filename=f"unified_ml_dl_workflow_cell_{idx}")


if __name__ == "__main__":
    unittest.main()
