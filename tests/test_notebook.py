import ast
import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.notebook import run_module, setup_environment, show_experiment, show_run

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
        for tag in ("E0/E1", "E2", "E3", "E4", "E5", "E6", "cluster"):
            self.assertTrue(any(tag in h for h in heads), tag)
        for c in nb["cells"]:
            if c["cell_type"] == "code":
                self.assertEqual(c["outputs"], [])
                self.assertIsNone(c["execution_count"])
                ast.parse("".join(l for l in c["source"] if not l.lstrip().startswith(("!", "%"))))
        text = json.dumps(nb, ensure_ascii=False)
        self.assertIsNone(re.search(VIET, text, re.I))
        self.assertNotIn('git", "-C', json.dumps(nb))

    def test_sections_have_one_markdown_and_at_most_two_code_cells(self):
        nb = json.loads(NB.read_text())
        sections, cur = [], None
        for c in nb["cells"]:
            if c["cell_type"] == "markdown" and re.match(r"## \d", c["source"][0]):
                cur = {"md": 1, "code": 0}
                sections.append(cur)
            elif cur is not None:
                self.assertEqual(c["cell_type"], "code")
                cur["code"] += 1
        self.assertEqual(len(sections), 10)
        self.assertTrue(all(s["code"] <= 2 for s in sections))

    def test_show_experiment_reads_comparison_table(self):
        (self.root / "comparison").mkdir()
        pd.DataFrame({"run_id": ["a"], "f1_mean": [.5], "f1_tuned_mean": [.6], "extra": [1]}).to_csv(
            self.root / "comparison" / "E1.csv", index=False)
        with patch("src.notebook.display") as d:
            show_experiment(self.root, "E1")
        d.assert_called()
        shown = [a.args[0] for a in d.call_args_list if isinstance(a.args[0], pd.DataFrame)]
        self.assertEqual(list(shown[0].columns), ["run_id", "f1_mean", "f1_tuned_mean"])

    def test_show_run_shows_tables_and_figures(self):
        run = self.root / "runs" / "r1"
        (run / "xai").mkdir(parents=True)
        pd.DataFrame({"f1_mean": [.5], "f1_tuned_mean": [.6]}).to_csv(run / "metrics.csv", index=False)
        pd.DataFrame({"fold": [0], "f1": [.5], "f1_tuned": [.6]}).to_csv(run / "metrics_per_fold.csv", index=False)
        (run / "roc.png").write_bytes(b"x")
        (run / "xai" / "ig.png").write_bytes(b"x")
        with patch("src.notebook.display") as d, patch("src.notebook.Image") as img:
            show_run(self.root, "r1")
        self.assertGreaterEqual(d.call_count, 4)
        self.assertEqual(img.call_count, 2)

    def test_run_module_streams_and_raises(self):
        with self.assertRaises(subprocess.CalledProcessError):
            run_module("src.does_not_exist", artifacts=self.root)

    def test_setup_environment_local(self):
        repo, art, raw = setup_environment("https://example.invalid/x.git")
        self.assertEqual(art, repo / "artifacts")
        self.assertEqual(raw, repo / "temp_raw")


if __name__ == "__main__":
    unittest.main()
