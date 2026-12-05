import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from src.cv import RunSpec
from src.experiments import ALL_RUNS
from src.parallel import Slot, child_command, plan, run_parallel


class FakeProc:
    """Popen stand-in that finishes after a fixed number of polls."""

    def __init__(self, cmd, env, polls, code=0):
        self.cmd, self.env, self._left, self._code = cmd, env, polls, code
        self.stdout = io.StringIO("log line\n")

    def poll(self):
        self._left -= 1
        return self._code if self._left <= 0 else None


class ParallelTests(unittest.TestCase):
    def test_plan_sends_dl_and_cuml_svm_to_gpu_longest_first(self):
        gpu, cpu = plan(ALL_RUNS, cuml_ok=True)
        self.assertEqual({s.model for s in gpu}, {"svm", "mlp", "eegnet", "eegnet_attention", "shallow_convnet"})
        self.assertEqual(gpu[0].model, "eegnet_attention")
        self.assertNotIn("svm", {s.model for s in cpu})
        self.assertEqual(cpu[0].model, "random_forest")
        _, cpu_no_cuml = plan(ALL_RUNS, cuml_ok=False)
        self.assertIn("svm", {s.model for s in cpu_no_cuml})
        self.assertEqual(len(gpu) + len(cpu), len(ALL_RUNS))

    def test_child_command_pins_gpu_or_hides_it(self):
        spec = RunSpec("eegnet", align="ea")
        cmd, env = child_command(spec, Slot("gpu1", 1), Path("c.yaml"), Path("/a"), 3, False)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "1")
        self.assertEqual(cmd[cmd.index("--device") + 1], "cuda")
        self.assertEqual(cmd[cmd.index("--align") + 1], "ea")
        cmd, env = child_command(RunSpec("lda", "erp_bins"), Slot("cpu", None), Path("c.yaml"), None, 3, True)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(cmd[cmd.index("--n-jobs") + 1], "3")
        self.assertEqual(cmd[cmd.index("--input") + 1], "erp_bins")
        self.assertIn("--overwrite", cmd)

    def test_scheduler_runs_everything_once_and_uses_both_gpus(self):
        launched = []

        def launch(cmd, env, **_):
            launched.append((cmd[cmd.index("--model") + 1], env["CUDA_VISIBLE_DEVICES"]))
            return FakeProc(cmd, env, polls=2)

        with redirect_stdout(io.StringIO()):
            codes = run_parallel(ALL_RUNS, Path("c.yaml"), n_gpus=2, cuml_ok=True, launch=launch, poll_seconds=0)
        self.assertEqual(sorted(codes), sorted(s.run_id for s in ALL_RUNS))
        self.assertTrue(all(c == 0 for c in codes.values()))
        self.assertEqual({gpu for _, gpu in launched}, {"0", "1", ""})
        for model, gpu in launched:
            if model in ("eegnet", "eegnet_attention", "shallow_convnet", "mlp"):
                self.assertIn(gpu, {"0", "1"})

    def test_failed_run_is_reported(self):
        def launch(cmd, env, **_):
            return FakeProc(cmd, env, polls=1, code=1 if "svm" in cmd else 0)

        with redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError) as ctx:
            run_parallel([RunSpec("lda"), RunSpec("svm")], Path("c.yaml"), n_gpus=1, cuml_ok=True,
                         launch=launch, poll_seconds=0)
        self.assertIn("svm", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
