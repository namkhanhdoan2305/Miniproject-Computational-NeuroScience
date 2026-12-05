"""Run many CV runs at once on a multi-GPU machine (e.g. Kaggle 2x T4).

Each run is a separate `python -m src.run --model ...` process. GPU runs (every DL model, and SVM when
cuML is available) get one GPU each through CUDA_VISIBLE_DEVICES; CPU-only runs (LDA, logistic
regression, random forest, xDAWN, and SVM without cuML) share one CPU slot that gets the CPU cores the
GPU processes do not need. Longest runs start first. Results are identical to sequential runs: every
process uses the same config, splits and seeds, and each run writes only its own runs/<run_id>/.
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from .cv import RunSpec
from .models.registry import get_spec

# Rough relative cost, used only to start long runs first (a better packing of the slots).
RUN_COST = {"eegnet_attention": 10, "eegnet": 8, "shallow_convnet": 8, "random_forest": 6, "svm": 5,
            "mlp": 3, "xdawn_riemann": 3, "logistic_regression": 1, "lda": 1}


@dataclass(frozen=True)
class Slot:
    name: str
    gpu: int | None  # None = CPU slot


def gpu_count() -> int:
    """Visible CUDA devices (0 without PyTorch or CUDA)."""
    try:
        import torch
        return int(torch.cuda.device_count())
    except Exception:
        return 0


def needs_gpu(spec: RunSpec, cuml_ok: bool) -> bool:
    model = get_spec(spec.model)
    return model.family == "DL" or (spec.model == "svm" and cuml_ok)


def plan(specs: list[RunSpec], cuml_ok: bool) -> tuple[list[RunSpec], list[RunSpec]]:
    """Split runs into (gpu_queue, cpu_queue), each ordered longest first (stable for ties)."""
    by_cost = sorted(specs, key=lambda s: -RUN_COST.get(s.model, 1))
    gpu = [s for s in by_cost if needs_gpu(s, cuml_ok)]
    cpu = [s for s in by_cost if not needs_gpu(s, cuml_ok)]
    return gpu, cpu


def slots(n_gpus: int, per_gpu: int) -> list[Slot]:
    out = [Slot(f"gpu{g}" + (f".{j}" if per_gpu > 1 else ""), g) for g in range(n_gpus) for j in range(per_gpu)]
    return out + [Slot("cpu", None)]


def child_command(spec: RunSpec, slot: Slot, config_path: Path, artifacts: Path | None,
                  cpu_jobs: int, overwrite: bool) -> tuple[list[str], dict]:
    """Command line and environment of one run in one slot."""
    cmd = [sys.executable, "-m", "src.run", "--config", str(config_path), "--model", spec.model]
    if spec.input:
        cmd += ["--input", spec.input]
    if spec.align:
        cmd += ["--align", spec.align]
    env = dict(os.environ)
    if slot.gpu is None:
        cmd += ["--device", "cpu", "--n-jobs", str(cpu_jobs)]
        env["CUDA_VISIBLE_DEVICES"] = ""  # keeps CPU runs off the GPUs (and cuML off for SVM)
    else:
        cmd += ["--device", "cuda", "--n-jobs", "1"]
        env["CUDA_VISIBLE_DEVICES"] = str(slot.gpu)
    if artifacts:
        cmd += ["--artifacts", str(artifacts)]
    if overwrite:
        cmd.append("--overwrite")
    return cmd, env


def _pump(stream, prefix: str) -> None:
    for line in stream:
        print(f"[{prefix}] {line}", end="", flush=True)


def run_parallel(specs: list[RunSpec], config_path: Path, artifacts: Path | None = None,
                 n_gpus: int | None = None, per_gpu: int = 1, overwrite: bool = False,
                 cuml_ok: bool | None = None, launch=subprocess.Popen, poll_seconds: float = 2.0) -> dict[str, int]:
    """Run `specs` concurrently; returns {run_id: exit code}. Raises if any run failed."""
    if n_gpus is None:
        n_gpus = gpu_count()
    if cuml_ok is None:
        from .models.svm import cuml_available
        cuml_ok = n_gpus > 0 and cuml_available()
    gpu_queue, cpu_queue = plan(specs, cuml_ok)
    if n_gpus == 0:  # no GPU: everything goes through the single CPU slot
        cpu_queue, gpu_queue = gpu_queue + cpu_queue, []
    all_slots = slots(n_gpus, per_gpu)
    gpu_procs = sum(s.gpu is not None for s in all_slots)
    cpu_jobs = max(1, (os.cpu_count() or 2) - gpu_procs)
    print(f"Parallel runner: {n_gpus} GPU(s) x {per_gpu}, 1 CPU slot ({cpu_jobs} cores), "
          f"cuML SVM={'on' if cuml_ok else 'off'}; {len(gpu_queue)} GPU runs, {len(cpu_queue)} CPU runs.", flush=True)

    running: dict[Slot, tuple[RunSpec, object, threading.Thread, float]] = {}
    codes: dict[str, int] = {}
    while gpu_queue or cpu_queue or running:
        for slot in all_slots:
            if slot in running:
                continue
            # GPU slots prefer GPU runs; once those are gone they help with the CPU queue.
            queue = (gpu_queue or cpu_queue) if slot.gpu is not None else cpu_queue
            if not queue:
                continue
            spec = queue.pop(0)
            on_gpu = slot.gpu is not None and needs_gpu(spec, cuml_ok)
            cmd, env = child_command(spec, slot if on_gpu else Slot(slot.name, None), config_path, artifacts,
                                     cpu_jobs if slot.gpu is None else 1, overwrite)
            proc = launch(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
            pump = threading.Thread(target=_pump, args=(proc.stdout, f"{slot.name} {spec.run_id}"), daemon=True)
            pump.start()
            running[slot] = (spec, proc, pump, time.time())
            print(f">>> {slot.name}: start {spec.run_id}", flush=True)
        for slot, (spec, proc, pump, started) in list(running.items()):
            code = proc.poll()
            if code is None:
                continue
            pump.join(timeout=5)
            codes[spec.run_id] = code
            del running[slot]
            status = "done" if code == 0 else f"FAILED (exit {code})"
            print(f"<<< {slot.name}: {spec.run_id} {status} after {(time.time() - started) / 60:.1f} min", flush=True)
        if running:
            time.sleep(poll_seconds)
    failed = sorted(r for r, c in codes.items() if c != 0)
    if failed:
        raise RuntimeError(f"Parallel runs failed: {failed}. Re-run to resume them at the next unfinished fold.")
    return codes
